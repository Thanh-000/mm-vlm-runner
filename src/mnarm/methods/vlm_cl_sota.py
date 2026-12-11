"""2025 VLM-CL and Analytic MMCIL SOTA baselines (MG-CLIP ICCV'25, PAL-RLS arXiv:2501.09352)."""

from __future__ import annotations

import copy
import inspect
import math
import random
from collections import defaultdict
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from mnarm.core.determinism import apply_scaled_update, hw_bf16_supported
from mnarm.data.tensor_store import PreprocessedTensorStore, optimizer_batches
from mnarm.methods.iterative_merging import _gpu_svd_allowed
from mnarm.models.vlm import MultimodalVLM, _fork_seeded_rng, l2_normalize


class PALRLSClassifier:
    """Dual-encoder PAL-RLS adaptation (arXiv:2501.09352 Sec. 3.4.2 Eq. 8-12): random ReLU expansion + RLS."""

    def __init__(self, embed_dim: int, num_classes: int, lam: float = 1.0, expand_dim: int | None = None, seed: int = 11, auto_lam: bool = False) -> None:
        self.embed_dim, self.num_classes, self.lam, self.auto_lam = int(embed_dim), int(num_classes), float(lam), bool(auto_lam)
        self.expand_dim = int(expand_dim) if expand_dim is not None else min(max(6 * self.embed_dim, 64), 4096)
        gen = torch.Generator().manual_seed(int(seed))
        self.w_up = torch.randn(2 * self.embed_dim, self.expand_dim, dtype=torch.float64, generator=gen) / math.sqrt(float(2 * self.embed_dim))
        self.gram = torch.zeros((self.expand_dim, self.expand_dim), dtype=torch.float64)
        self.rhs = torch.zeros((self.expand_dim, num_classes), dtype=torch.float64)
        self.mod_sum = {"text": torch.zeros(self.embed_dim, dtype=torch.float64), "image": torch.zeros(self.embed_dim, dtype=torch.float64)}
        self.mod_count, self.y_fro2, self.n_samples, self.weights, self._dirty = {"text": 0, "image": 0}, 0.0, 0, None, False

    def _fill_pair(self, u_t: torch.Tensor | None, u_i: torch.Tensor | None, mask: tuple[str, ...]) -> torch.Tensor:
        """Build train/test-consistent paired vector using zero-imputation for absent towers (avoids 0 -> late_mean shift)."""
        n = int(u_t.shape[0]) if u_t is not None else int(u_i.shape[0])  # type: ignore[union-attr]
        xt = F.normalize(u_t.float().cpu(), dim=-1) if ("text" in mask and u_t is not None) else torch.zeros((n, self.embed_dim), dtype=torch.float32)
        xi = F.normalize(u_i.float().cpu(), dim=-1) if ("image" in mask and u_i is not None) else torch.zeros((n, self.embed_dim), dtype=torch.float32)
        return torch.cat([xt, xi], dim=-1).to(torch.float64)

    def _expand(self, x_pair: torch.Tensor) -> torch.Tensor:
        return F.relu(x_pair.to(torch.float64) @ self.w_up)

    def update(self, u_t: torch.Tensor | None, u_i: torch.Tensor | None, labels: torch.Tensor, mask: tuple[str, ...]) -> None:
        for tw, u_m in (("text", u_t), ("image", u_i)):
            if tw in mask and u_m is not None and u_m.shape[0] > 0:
                u_n = F.normalize(u_m.float().cpu(), dim=-1).to(torch.float64)
                self.mod_sum[tw] += u_n.sum(dim=0); self.mod_count[tw] += int(u_n.shape[0])
        if (u_t is None or u_t.shape[0] == 0) and (u_i is None or u_i.shape[0] == 0):
            return
        h = self._expand(self._fill_pair(u_t, u_i, tuple(mask)))
        y_oh = F.one_hot(labels.detach().cpu().long(), num_classes=self.num_classes).to(torch.float64)
        self.gram += h.T @ h; self.rhs += h.T @ y_oh
        self.y_fro2 += float((y_oh * y_oh).sum().item()); self.n_samples += int(h.shape[0]); self._dirty = True

    def _ensure_solved(self) -> None:
        if self._dirty:
            if self.auto_lam and self.n_samples >= 4:
                dev = torch.device("cuda") if _gpu_svd_allowed() else torch.device("cpu")
                eigvals, eigvecs = torch.linalg.eigh(self.gram.to(dev))
                eigvals, eigvecs = eigvals.clamp_min(0.0).cpu(), eigvecs.cpu()
                proj = eigvecs.T @ self.rhs
                b2 = (proj * proj).sum(dim=-1)
                best_lam, best_gcv = self.lam, float("inf")
                for lv in (0.05, 0.2, 1.0, 5.0, 20.0, 100.0):
                    rss = max(0.0, self.y_fro2 - float((b2 * (eigvals + 2.0 * lv) / (eigvals + lv).square().clamp_min(1e-24)).sum().item()))
                    df = float((eigvals / (eigvals + lv).clamp_min(1e-24)).sum().item())
                    gcv = rss / (max(1.0 - df / float(max(self.n_samples, 1)), 1e-3) ** 2)
                    if gcv < best_gcv:
                        best_gcv, best_lam = gcv, lv
                self.lam = float(best_lam)
                self.weights = (eigvecs @ (proj / (eigvals + best_lam).unsqueeze(-1))).float()
            else:
                eye = torch.eye(self.expand_dim, dtype=torch.float64)
                self.weights = torch.linalg.solve(self.gram + self.lam * eye, self.rhs).float()
            self._dirty = False

    def predict_batch(self, u_t: torch.Tensor | None, u_i: torch.Tensor | None, mask: tuple[str, ...], seen_classes: list[int]) -> torch.Tensor:
        self._ensure_solved()
        if self.weights is None:
            n = int(u_t.shape[0]) if u_t is not None else int(u_i.shape[0])  # type: ignore[union-attr]
            return torch.zeros((n, len(seen_classes)), dtype=torch.float32)
        w_seen = self.weights[:, [int(c) for c in seen_classes]]
        return self._expand(self._fill_pair(u_t, u_i, tuple(mask))).float() @ w_seen

    def predict_views(self, u_t: torch.Tensor, u_i: torch.Tensor, seen_classes: list[int]) -> dict[str, torch.Tensor]:
        self._ensure_solved()
        if self.weights is None:
            z = torch.zeros((int(u_t.shape[0]), len(seen_classes)), dtype=torch.float32)
            return {"text": z, "image": z, "paired": z}
        return {"text": self.predict_batch(u_t, None, ("text",), seen_classes), "image": self.predict_batch(None, u_i, ("image",), seen_classes), "paired": self.predict_batch(u_t, u_i, ("text", "image"), seen_classes)}


class IntraModalCosineClassifier(nn.Module):
    """Verbatim MG-CLIP VisionClassifier: unscaled normalized linear cosine similarity."""

    def __init__(self, embed_dim: int, num_classes: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(num_classes, embed_dim, dtype=torch.float32))
        self.initialized = torch.zeros(num_classes, dtype=torch.bool)
        self.mgp_trace: dict[int, Any] = {}

    def forward(self, u: torch.Tensor, classes: list[int]) -> torch.Tensor:
        return F.linear(F.normalize(u.float(), p=2, dim=-1), F.normalize(self.weight[classes], p=2, dim=-1))


def _intra_cls_loss(logits: torch.Tensor, targets_local: torch.Tensor, old_count: int) -> torch.Tensor:
    if old_count <= 0 or old_count >= logits.shape[1]:
        return F.cross_entropy(logits, targets_local)
    new_mask = targets_local >= old_count
    if not bool(new_mask.any()):
        return F.cross_entropy(logits, targets_local)
    return F.cross_entropy(logits[new_mask, old_count:], targets_local[new_mask] - old_count)


def _mean_proto_logits(feats_by_mod: dict[str, torch.Tensor], p_ord: torch.Tensor, scale: float) -> torch.Tensor:
    normed = [l2_normalize(v.float()) for v in feats_by_mod.values()]
    return float(scale) * (torch.stack(normed, dim=0).mean(dim=0) @ p_ord.to(normed[0].device).T)


@torch.inference_mode()
def _measure_mean_neg_by_mask(
    vlm: MultimodalVLM, specs: list[tuple[tuple[str, ...], list[dict[str, Any]]]], tensor_store: PreprocessedTensorStore,
    p_ord: torch.Tensor, cls_lut: torch.Tensor | dict[int, int], n_cls: int, amp_dtype: torch.dtype, amp_on: bool,
    feats_out: dict[str, Any] | None = None,
) -> dict[tuple[str, ...], float]:
    vlm.clip.eval()
    if isinstance(cls_lut, dict):
        lut = torch.zeros(max((int(k) for k in cls_lut), default=0) + 1, dtype=torch.long, device=vlm.device)
        for c_k, c_v in cls_lut.items():
            lut[int(c_k)] = int(c_v)
    else:
        lut = cls_lut
    neg_sums: dict[tuple[str, ...], torch.Tensor] = {}
    neg_cnts: dict[tuple[str, ...], int] = defaultdict(int)
    tx_p, ty_p, ix_p, iy_p, pt_p, pi_p = [], [], [], [], [], []
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
        for views, chunk in specs:
            batch = tensor_store.collate_chunk(views, chunk)
            dev_inp = {k: v.to(vlm.device, non_blocking=True) for k, v in batch.items() if k not in ("label", "sample_id")}
            feats = {m: (vlm.encode_text(dev_inp) if m == "text" else vlm.encode_image(dev_inp)) for m in views}
            z = _mean_proto_logits(feats, p_ord, vlm.logit_scale)
            y_loc = lut.index_select(0, batch["label"].to(vlm.device, non_blocking=True))
            neg_mask = 1.0 - F.one_hot(y_loc, num_classes=n_cls).float()
            s_val = ((z * neg_mask).sum(dim=1) / neg_mask.sum(dim=1).clamp_min(1.0)).sum().detach()
            neg_sums[views] = s_val if views not in neg_sums else (neg_sums[views] + s_val)
            neg_cnts[views] += int(len(chunk))
            if feats_out is not None:
                lbl_c = batch["label"].clone()
                ut = l2_normalize(feats["text"]).cpu() if "text" in views else None
                ui = l2_normalize(feats["image"]).cpu() if "image" in views else None
                if ut is not None:
                    tx_p.append(ut); ty_p.append(lbl_c)
                if ui is not None:
                    ix_p.append(ui); iy_p.append(lbl_c)
                if ut is not None and ui is not None:
                    pt_p.append(ut); pi_p.append(ui)
    if feats_out is not None:
        feats_out.clear()
        feats_out.update({
            "text_x": torch.cat(tx_p, 0) if tx_p else None, "text_y": torch.cat(ty_p, 0) if ty_p else None,
            "image_x": torch.cat(ix_p, 0) if ix_p else None, "image_y": torch.cat(iy_p, 0) if iy_p else None,
            "paired_t": torch.cat(pt_p, 0) if pt_p else None, "paired_i": torch.cat(pi_p, 0) if pi_p else None,
        })
    return {vw: float(neg_sums[vw].cpu().item() / max(neg_cnts[vw], 1)) for vw in neg_sums}


def _make_adam(params: list[torch.Tensor], lr: float, weight_decay: float, use_fused: bool) -> torch.optim.Adam:
    if use_fused and params and all(p.is_cuda for p in params):
        try:
            return torch.optim.Adam(params, lr=float(lr), weight_decay=float(weight_decay), fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.Adam(params, lr=float(lr), weight_decay=float(weight_decay))


def train_mg_clip_stage(
    *,
    vlm: MultimodalVLM, prev_state: dict[str, torch.Tensor] | None, mg_heads: dict[str, IntraModalCosineClassifier],
    records: list[dict[str, Any]], protos_full: torch.Tensor, old_classes: list[int], new_classes: list[int],
    stage_idx: int, epochs: int, effective_batch_size: int, micro_batch_size: int, lr: float, weight_decay: float,
    seed: int, use_amp: bool, tensor_store: PreprocessedTensorStore,
    gap_alpha: float = 0.10, mgc_epochs: int = 3, mgc_lr: float = 5e-4, mgc_bs: int = 64,
    eval_batch_size: int | None = None, orig_prompts: list[str] | None = None,
    out_train_feats: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, IntraModalCosineClassifier]]:
    """Train MG-CLIP (linlany/MindtheGap): dynamic prompt LoRA co-adaptation + MGC cosine heads."""
    vlm.restore_base_weights()
    mg_seed = int(seed) + int(stage_idx) * 2029 + 31
    with _fork_seeded_rng(mg_seed):
        if stage_idx == 1 or prev_state is None:
            if "seed" in inspect.signature(vlm.reset_lora).parameters:
                vlm.reset_lora(seed=mg_seed)
            else:
                vlm.reset_lora()
        else:
            vlm.load_lora_state(prev_state)
    if not mg_heads:
        c_num = int(protos_full.shape[0])
        mg_heads["text"] = IntraModalCosineClassifier(vlm.embed_dim, c_num).to(vlm.device)
        mg_heads["image"] = IntraModalCosineClassifier(vlm.embed_dim, c_num).to(vlm.device)

    old_ord, new_ord = [int(c) for c in old_classes], [int(c) for c in new_classes]
    cls_ord = old_ord + new_ord
    cls_map = {c: i for i, c in enumerate(cls_ord)}
    cls_lut = torch.zeros(int(protos_full.shape[0]), dtype=torch.long, device=vlm.device)
    for c_k, c_v in cls_map.items():
        cls_lut[c_k] = c_v
    p_ord = l2_normalize(protos_full[cls_ord].float())
    tok_p_dev = {k: v.to(vlm.device) for k, v in vlm.tokenize_texts([orig_prompts[c] for c in cls_ord]).items()} if orig_prompts is not None else None
    eff_bs = max(1, int(effective_batch_size))
    micro_bs = min(eff_bs, max(1, int(micro_batch_size)))
    ev_bs = max(micro_bs, int(eval_batch_size or micro_bs))
    eval_specs = tensor_store.make_batch_specs(records, ev_bs, shuffle=False)
    amp_on = bool(use_amp and vlm.device == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_on and amp_dtype == torch.float16))
    can_fuse = bool(vlm.device == "cuda")

    with torch.no_grad():
        p_start = l2_normalize(vlm.encode_prompts_current([orig_prompts[c] for c in cls_ord])) if orig_prompts is not None else p_ord
    neg0 = _measure_mean_neg_by_mask(vlm, eval_specs, tensor_store, p_start, cls_lut, len(cls_ord), amp_dtype, amp_on)
    opt = _make_adam(vlm.lora_parameters(), lr=float(lr), weight_decay=float(weight_decay), use_fused=can_fuse)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.01)
    rng = random.Random(int(seed) + stage_idx * 23)
    best_lora: dict[str, torch.Tensor] | None = None
    best_feats: dict[str, Any] = {}
    stopped_ep, best_drift, amp_retries, opt_steps = int(epochs), 0.0, 0, 0
    for ep_i in range(int(epochs)):
        vlm.clip.train()
        for group in optimizer_batches(records, eff_bs, micro_bs, rng, tensor_store):
            group_n = float(max(sum(len(c) for _, c in group), 1))

            def backward() -> None:
                for views, chunk in group:
                    batch = tensor_store.collate_chunk(views, chunk)
                    dev_inp = {k: v.to(vlm.device, non_blocking=True) for k, v in batch.items() if k not in ("label", "sample_id")}
                    y_loc = cls_lut.index_select(0, batch["label"].to(vlm.device, non_blocking=True))
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                        p_cur = l2_normalize(vlm.encode_text(tok_p_dev)) if tok_p_dev is not None else p_ord
                        feats = {m: (vlm.encode_text(dev_inp) if m == "text" else vlm.encode_image(dev_inp)) for m in views}
                        z = _mean_proto_logits(feats, p_cur, vlm.logit_scale)
                        loss_c = F.cross_entropy(z, y_loc) if (stage_idx == 1 or not old_ord) else _intra_cls_loss(z, y_loc, len(old_ord))
                        loss = loss_c * (float(len(chunk)) / group_n)
                    scaler.scale(loss).backward()

            amp_retries += apply_scaled_update(opt, scaler, backward, clip_params=vlm.lora_parameters(), max_grad_norm=1.0)
            opt_steps += 1
        sched.step()
        with torch.no_grad():
            p_ep = l2_normalize(vlm.encode_prompts_current([orig_prompts[c] for c in cls_ord])) if orig_prompts is not None else p_ord
        ep_feats: dict[str, Any] = {}
        neg_ep = _measure_mean_neg_by_mask(vlm, eval_specs, tensor_store, p_ep, cls_lut, len(cls_ord), amp_dtype, amp_on, feats_out=ep_feats)
        neg_floor = max(0.05 * float(vlm.logit_scale), 1e-6)
        rel_drift = max((abs(neg_ep[vw] - neg0[vw]) / max(abs(neg0[vw]), neg_floor) for vw in neg_ep), default=0.0)
        if ep_i >= 1 and rel_drift > float(gap_alpha) and best_lora is not None:
            vlm.load_lora_state(best_lora); stopped_ep = ep_i; break
        best_lora, best_feats, stopped_ep, best_drift = vlm.lora_state(), ep_feats, ep_i + 1, rel_drift
    mg_heads["text"].mgp_trace[int(stage_idx)] = {"optimizer_steps": opt_steps, "amp_overflow_retries": amp_retries, "neg0": {"+".join(vw): round(val, 4) for vw, val in neg0.items()}, "rel_drift": round(float(best_drift), 5), "stopped_epoch": int(stopped_ep)}

    vlm.clip.eval()
    trained_state = vlm.lora_state()
    if not best_feats:
        _measure_mean_neg_by_mask(vlm, eval_specs, tensor_store, p_start, cls_lut, len(cls_ord), amp_dtype, amp_on, feats_out=best_feats)
    if out_train_feats is not None:
        out_train_feats.clear(); out_train_feats.update(best_feats)
    feat_bank: dict[str, dict[int, list[torch.Tensor]]] = {"text": defaultdict(list), "image": defaultdict(list)}
    for tw in ("text", "image"):
        u_all, y_all_t = best_feats.get(f"{tw}_x"), best_feats.get(f"{tw}_y")
        if u_all is not None and y_all_t is not None:
            for row_i, yv in enumerate(y_all_t.tolist()):
                feat_bank[tw][int(yv)].append(u_all[row_i])

    for tw in ("text", "image"):
        clf, obs_tw = mg_heads[tw], sorted(c for c in new_ord if feat_bank[tw][c])
        if not obs_tw:
            continue
        with torch.no_grad():
            for c in obs_tw:
                clf.weight.data[c].copy_(torch.stack(feat_bank[tw][c]).mean(dim=0).to(clf.weight.device)); clf.initialized[c] = True
        x_all = torch.stack([v for c in obs_tw for v in feat_bank[tw][c]], dim=0).to(vlm.device)
        y_all = torch.tensor([cls_map[c] for c in obs_tw for _ in feat_bank[tw][c]], dtype=torch.long, device=vlm.device)
        bs_c = max(1, min(int(mgc_bs), int(x_all.shape[0])))
        n_batches = max(1, math.ceil(int(x_all.shape[0]) / bs_c))
        opt_c = _make_adam([clf.weight], lr=float(mgc_lr), weight_decay=0.0, use_fused=(vlm.device == "cuda"))
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(1, int(mgc_epochs) * n_batches), eta_min=float(mgc_lr) * 0.01)
        g_c = torch.Generator(device="cpu").manual_seed(int(seed) + stage_idx * 31)
        for _ in range(int(mgc_epochs)):
            perm = torch.randperm(int(x_all.shape[0]), generator=g_c).to(vlm.device)
            for start in range(0, int(x_all.shape[0]), bs_c):
                idx = perm[start : start + bs_c]
                opt_c.zero_grad(set_to_none=True)
                _intra_cls_loss(clf(x_all[idx], cls_ord), y_all[idx], old_count=len(old_ord)).backward()
                if old_ord and clf.weight.grad is not None:
                    clf.weight.grad[old_ord] = 0.0
                opt_c.step(); sched_c.step()
    return trained_state, copy.deepcopy(mg_heads)


@torch.inference_mode()
def mg_clip_eval_logits(
    u_text: torch.Tensor | None, u_image: torch.Tensor | None, cross_scores: dict[str, torch.Tensor],
    mg_heads: dict[str, IntraModalCosineClassifier], seen_classes: list[int], logit_scale: float,
    a_weight: float = 1.0, b_weight: float = 4.0,
) -> dict[str, torch.Tensor]:
    """Verbatim MG-CLIP inference: (a * softmax(cross) + b * softmax(unscaled MGC)) / (a + b)."""
    del logit_scale
    seen = [int(c) for c in seen_classes]
    active_intra: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for tw, feat in (("text", u_text), ("image", u_image)):
        if feat is None or feat.shape[0] == 0:
            continue
        clf = mg_heads[tw]
        part = clf(feat.to(clf.weight.device), seen).cpu().float()
        init_mask = clf.initialized[seen].cpu().bool()
        active_intra[tw] = (part, init_mask)

    def _cond_intra_prob(part: torch.Tensor, init_mask: torch.Tensor, p_cross: torch.Tensor) -> torch.Tensor:
        if bool(init_mask.all()):
            return F.softmax(part, dim=-1)
        if not bool(init_mask.any()):
            return p_cross
        # Condition MGC intra-modal distribution on observed classes without stealing mass from zero-support classes.
        p_out = p_cross.clone()
        mass_init = p_cross[:, init_mask].sum(dim=-1, keepdim=True)
        p_out[:, init_mask] = mass_init * F.softmax(part[:, init_mask], dim=-1)
        return p_out

    denom = float(a_weight) + float(b_weight)
    out: dict[str, torch.Tensor] = {}
    for vw in ("text", "image"):
        if vw in cross_scores and vw in active_intra and cross_scores[vw].shape[0] == active_intra[vw][0].shape[0]:
            p_c = F.softmax(cross_scores[vw].float(), dim=-1)
            p_i = _cond_intra_prob(active_intra[vw][0], active_intra[vw][1], p_c)
            out[vw] = torch.log(((float(a_weight) * p_c + float(b_weight) * p_i) / denom).clamp_min(1e-12))
    if "paired" in cross_scores:
        n_p = int(cross_scores["paired"].shape[0])
        p_cp = F.softmax(cross_scores["paired"].float(), dim=-1)
        intra_p = [_cond_intra_prob(active_intra[tw][0], active_intra[tw][1], p_cp) for tw in ("text", "image") if tw in active_intra and int(active_intra[tw][0].shape[0]) == n_p]
        if intra_p:
            p_ip = torch.stack(intra_p, dim=0).mean(dim=0)
            out["paired"] = torch.log(((float(a_weight) * p_cp + float(b_weight) * p_ip) / denom).clamp_min(1e-12))
    return out
