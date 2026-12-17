"""Verbatim author MG-CLIP (linlany/MindtheGap@21fb1da0) without custom multimodal heuristics."""

from __future__ import annotations

import contextlib
import copy
import math
import random
from collections import defaultdict
from typing import Any, Iterator

import torch
from torch import nn
from torch.nn import functional as F

from mnarm.core.determinism import apply_scaled_update, hw_bf16_supported
from mnarm.data.tensor_store import PreprocessedTensorStore, optimizer_batches
from mnarm.methods.vlm_cl_sota import (
    IntraModalCosineClassifier,
    _intra_cls_loss,
    _mean_proto_logits,
    _measure_mean_neg_by_mask,
)
from mnarm.models.vlm import LoRALinear, MultimodalVLM, _fork_seeded_rng, l2_normalize

_TEXT_SUFFIXES = (".q_proj", ".k_proj", ".v_proj", ".out_proj", ".fc1", ".fc2")
_VISION_KV_SUFFIXES = (".k_proj", ".v_proj")


def _is_mgclip_target(name: str) -> bool:
    if name.startswith("vision_model.") and name.endswith(_VISION_KV_SUFFIXES):
        return True
    if name.startswith("text_model.") and name.endswith(_TEXT_SUFFIXES):
        return True
    return name in ("text_projection", "text_model.head")


def _set_submodule(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    if "." in dotted:
        parent_name, attr = dotted.rsplit(".", 1)
        setattr(root.get_submodule(parent_name), attr, mod)
    else:
        setattr(root, dotted, mod)


@contextlib.contextmanager
def mgclip_author_lora_scope(
    vlm: MultimodalVLM,
    *,
    rank: int = 8,
    alpha: int = 1,
    state: dict[str, torch.Tensor] | None = None,
    init_seed: int = 11,
) -> Iterator[dict[str, LoRALinear]]:
    """Temporarily attach MindtheGap vision-KV + text-full LoRA (alpha=1) and restore vlm cleanly."""
    vlm.restore_base_weights()
    saved_qv_state = vlm.lora_state()
    vlm.zero_lora()
    saved_mods: dict[str, nn.Module] = {}
    wrapped: dict[str, LoRALinear] = {}
    root = vlm.clip
    candidates: list[tuple[str, nn.Module, nn.Linear]] = []
    for name, mod in list(root.named_modules()):
        if not _is_mgclip_target(name):
            continue
        if isinstance(mod, LoRALinear):
            candidates.append((name, mod, mod.base))
        elif isinstance(mod, nn.Linear) and not name.endswith(".base"):
            candidates.append((name, mod, mod))
    try:
        with _fork_seeded_rng(int(init_seed)):
            for idx, (name, orig_mod, base_lin) in enumerate(candidates):
                saved_mods[name] = orig_mod
                lora_mod = LoRALinear(base_lin, rank=int(rank), alpha=int(alpha), init_seed=int(init_seed) + idx)
                lora_mod.to(device=base_lin.weight.device, dtype=base_lin.weight.dtype)
                _set_submodule(root, name, lora_mod)
                wrapped[name] = lora_mod
        if state:
            with torch.no_grad():
                for name, mod in wrapped.items():
                    if f"{name}.lora_a" in state and f"{name}.lora_b" in state:
                        mod.lora_a.data.copy_(state[f"{name}.lora_a"].to(mod.lora_a.device, dtype=mod.lora_a.dtype))
                        mod.lora_b.data.copy_(state[f"{name}.lora_b"].to(mod.lora_b.device, dtype=mod.lora_b.dtype))
        yield wrapped
    finally:
        for name, orig_mod in saved_mods.items():
            _set_submodule(root, name, orig_mod)
        vlm.restore_base_weights()
        vlm.load_lora_state(saved_qv_state)


def _dump_lora(wrapped: dict[str, LoRALinear]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, mod in wrapped.items():
        out[f"{name}.lora_a"] = mod.lora_a.detach().cpu().clone()
        out[f"{name}.lora_b"] = mod.lora_b.detach().cpu().clone()
    return out


def _load_lora(wrapped: dict[str, LoRALinear], state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, mod in wrapped.items():
            mod.lora_a.data.copy_(state[f"{name}.lora_a"].to(mod.lora_a.device, dtype=mod.lora_a.dtype))
            mod.lora_b.data.copy_(state[f"{name}.lora_b"].to(mod.lora_b.device, dtype=mod.lora_b.dtype))


def train_mg_clip_verbatim_stage(
    *,
    vlm: MultimodalVLM,
    prev_state: dict[str, torch.Tensor] | None,
    mg_heads: dict[str, IntraModalCosineClassifier],
    records: list[dict[str, Any]],
    protos_full: torch.Tensor,
    old_classes: list[int],
    new_classes: list[int],
    stage_idx: int,
    max_epochs: int = 1,
    effective_batch_size: int = 64,
    micro_batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 11,
    use_amp: bool = True,
    tensor_store: PreprocessedTensorStore,
    rank: int = 8,
    lora_alpha: int = 1,
    gap_alpha: float = 0.10,
    mgc_epochs: int = 5,
    mgc_lr: float = 1e-3,
    mgc_bs: int = 64,
    eval_batch_size: int | None = None,
    orig_prompts: list[str] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, IntraModalCosineClassifier]]:
    """Verbatim MindtheGap@21fb1da0 stage update: alpha=1 K,V+text LoRA, Adam(wd=0), ep>=0 MGP, 5ep MGC."""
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
    mg_seed = int(seed) + int(stage_idx) * 2053 + 41

    with mgclip_author_lora_scope(vlm, rank=rank, alpha=lora_alpha, state=prev_state, init_seed=mg_seed) as wrapped:
        params = [p for m in wrapped.values() for p in (m.lora_a, m.lora_b)]
        with torch.no_grad():
            p_start = l2_normalize(vlm.encode_prompts_current([orig_prompts[c] for c in cls_ord])) if orig_prompts is not None else p_ord
        start_feats: dict[str, Any] = {}
        neg0 = _measure_mean_neg_by_mask(vlm, eval_specs, tensor_store, p_start, cls_lut, len(cls_ord), amp_dtype, amp_on, feats_out=start_feats)
        best_lora, best_feats = _dump_lora(wrapped), start_feats
        amp_retries = 0
        stopped_ep, best_drift, opt_steps = 0, 0.0, 0

        if params and int(max_epochs) > 0:
            opt = torch.optim.Adam(params, lr=float(lr), weight_decay=0.0)
            rng = random.Random(int(seed) + stage_idx * 29)
            for ep_i in range(int(max_epochs)):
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
                    amp_retries += apply_scaled_update(opt, scaler, backward)
                    opt_steps += 1
                with torch.no_grad():
                    p_ep = l2_normalize(vlm.encode_prompts_current([orig_prompts[c] for c in cls_ord])) if orig_prompts is not None else p_ord
                ep_feats: dict[str, Any] = {}
                neg_ep = _measure_mean_neg_by_mask(vlm, eval_specs, tensor_store, p_ep, cls_lut, len(cls_ord), amp_dtype, amp_on, feats_out=ep_feats)
                neg_floor = max(0.05 * float(vlm.logit_scale), 1e-6)
                rel_drift = max((abs(neg_ep[vw] - neg0[vw]) / max(abs(neg0[vw]), neg_floor) for vw in neg_ep), default=0.0)
                if rel_drift > float(gap_alpha):
                    _load_lora(wrapped, best_lora)
                    stopped_ep = ep_i
                    break
                best_lora, best_feats, stopped_ep, best_drift = _dump_lora(wrapped), ep_feats, ep_i + 1, rel_drift

        mg_heads["text"].mgp_trace[int(stage_idx)] = {
            "optimizer_steps": opt_steps, "amp_overflow_retries": amp_retries,
            "rel_drift": round(float(best_drift), 5),
            "stopped_epoch": int(stopped_ep),
            "lora_modules": len(wrapped),
            "lora_scale": float(lora_alpha) / float(rank),
        }
        trained_state = _dump_lora(wrapped)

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
                clf.weight.data[c].copy_(torch.stack(feat_bank[tw][c]).mean(dim=0).to(clf.weight.device))
                clf.initialized[c] = True
        x_all = torch.stack([v for c in obs_tw for v in feat_bank[tw][c]], dim=0).to(vlm.device)
        y_all = torch.tensor([cls_map[c] for c in obs_tw for _ in feat_bank[tw][c]], dtype=torch.long, device=vlm.device)
        bs_c = max(1, min(int(mgc_bs), int(x_all.shape[0])))
        opt_c = torch.optim.Adam([clf.weight], lr=float(mgc_lr), weight_decay=0.0)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=max(1, int(mgc_epochs)), eta_min=0.0)
        g_c = torch.Generator(device="cpu").manual_seed(int(seed) + stage_idx * 37)
        for _ in range(int(mgc_epochs)):
            perm = torch.randperm(int(x_all.shape[0]), generator=g_c).to(vlm.device)
            for start in range(0, int(x_all.shape[0]), bs_c):
                idx = perm[start : start + bs_c]
                opt_c.zero_grad(set_to_none=True)
                _intra_cls_loss(clf(x_all[idx], cls_ord), y_all[idx], old_count=len(old_ord)).backward()
                if old_ord and clf.weight.grad is not None:
                    clf.weight.grad[old_ord] = 0.0
                opt_c.step()
            sched_c.step()
    return trained_state, copy.deepcopy(mg_heads)


@torch.inference_mode()
def mg_clip_verbatim_eval_logits(
    u_text: torch.Tensor | None,
    u_image: torch.Tensor | None,
    cross_scores: dict[str, torch.Tensor],
    mg_heads: dict[str, IntraModalCosineClassifier],
    seen_classes: list[int],
    a_weight: float = 1.0,
    b_weight: float = 4.0,
) -> dict[str, torch.Tensor]:
    """Verbatim MindtheGap unconditioned probability blend: (a * softmax(cross) + b * softmax(intra)) / (a + b)."""
    seen = [int(c) for c in seen_classes]
    denom = float(a_weight) + float(b_weight)
    intra_probs: dict[str, torch.Tensor] = {}
    for tw, feat in (("text", u_text), ("image", u_image)):
        if feat is None or feat.shape[0] == 0:
            continue
        clf = mg_heads[tw]
        intra_probs[tw] = F.softmax(clf(feat.to(clf.weight.device), seen).cpu().float(), dim=-1)

    out: dict[str, torch.Tensor] = {}
    for vw in ("text", "image"):
        if vw in cross_scores and vw in intra_probs and cross_scores[vw].shape[0] == intra_probs[vw].shape[0]:
            p_c = F.softmax(cross_scores[vw].float(), dim=-1)
            out[vw] = torch.log(((float(a_weight) * p_c + float(b_weight) * intra_probs[vw]) / denom).clamp_min(1e-12))
    if "paired" in cross_scores:
        n_p = int(cross_scores["paired"].shape[0])
        p_cp = F.softmax(cross_scores["paired"].float(), dim=-1)
        parts = [intra_probs[tw] for tw in ("text", "image") if tw in intra_probs and int(intra_probs[tw].shape[0]) == n_p]
        if parts:
            p_ip = torch.stack(parts, dim=0).mean(dim=0)
            out["paired"] = torch.log(((float(a_weight) * p_cp + float(b_weight) * p_ip) / denom).clamp_min(1e-12))
    return out


@torch.inference_mode()
def extract_mgclip_verbatim_features(
    *,
    vlm: MultimodalVLM,
    state: dict[str, torch.Tensor],
    records: list[dict[str, Any]],
    store: PreprocessedTensorStore,
    orig_prompts: list[str],
    batch_size: int,
    use_amp: bool,
    rank: int = 8,
    lora_alpha: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode eval records and prompts under temporary verbatim MG-CLIP LoRA without mutating vlm."""
    amp_on = bool(use_amp and vlm.device == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
    with mgclip_author_lora_scope(vlm, rank=rank, alpha=lora_alpha, state=state):
        vlm.clip.eval()
        protos_m = l2_normalize(vlm.encode_prompts_current(list(orig_prompts))).float().cpu()
        specs = store.make_batch_specs(records, batch_size=batch_size, shuffle=False)
        labels = torch.tensor([int(r["label"]) for _, recs in specs for r in recs], dtype=torch.long)
        t_chunks, i_chunks = [], []
        for views, chunk in specs:
            raw_b = store.collate_chunk(views, chunk)
            dev_inp = {k: v.to(vlm.device, non_blocking=True) for k, v in raw_b.items() if k not in ("label", "sample_id")}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                if "text" in views:
                    t_chunks.append(vlm.encode_text(dev_inp).float().cpu())
                if "image" in views:
                    i_chunks.append(vlm.encode_image(dev_inp).float().cpu())
        ut = torch.cat(t_chunks, dim=0) if t_chunks else torch.empty((0, vlm.embed_dim))
        ui = torch.cat(i_chunks, dim=0) if i_chunks else torch.empty((0, vlm.embed_dim))
    return ut, ui, labels, protos_m
