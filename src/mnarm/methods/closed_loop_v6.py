"""V6 Closed-Loop Second-Order Continual Multimodal Learning (CS2-CL): E->M Adaptation & Gram-Fisher Consolidation."""

from __future__ import annotations

import inspect
import math
import random
from typing import Any

import torch
from torch.nn import functional as F

from mnarm.core.determinism import apply_scaled_update, hw_bf16_supported
from mnarm.data.tensor_store import PreprocessedTensorStore, optimizer_batches
from mnarm.methods.bayes_transport import SelfNormalizedBayesTransportHead
from mnarm.methods.l_mnar import analyze_co_observation_graph
from mnarm.methods.streaming_bank import StreamingClassBank
from mnarm.models.vlm import MultimodalVLM, _fork_seeded_rng, l2_normalize
from mnarm.runners.stage_ops import _make_adamw


def clone_streaming_bank(src: StreamingClassBank) -> StreamingClassBank:
    """Deep-clone O(|Y|d + d^2) streaming sufficient statistics with zero stored exemplars."""
    dst = StreamingClassBank()
    for tw in ("text", "image"):
        dst.class_counts[tw] = dict(src.class_counts[tw])
        dst.class_centroids[tw] = {int(c): v.clone() for c, v in src.class_centroids[tw].items()}
        sc = src.within_scatter[tw]
        dst.within_scatter[tw] = sc.clone() if sc is not None else None
        dst.scatter_dof[tw], dst.total_samples[tw] = int(src.scatter_dof[tw]), int(src.total_samples[tw])
    dst.paired_count = int(src.paired_count)
    dst.paired_sum_t = src.paired_sum_t.clone() if src.paired_sum_t is not None else None
    dst.paired_sum_i = src.paired_sum_i.clone() if src.paired_sum_i is not None else None
    dst.paired_cross_ti = src.paired_cross_ti.clone() if src.paired_cross_ti is not None else None
    return dst


def build_stage_posterior_targets(
    *, prev_bank: StreamingClassBank, tf_b0_mod: dict[str, Any], tf_b0_pair: dict[str, Any],
    records: list[dict[str, Any]], protos_full: torch.Tensor, seen_so_far: list[int],
    fallback_scale: float, shrinkage: float | None = None, beta_old: float = 0.25,
) -> dict[str, Any]:
    """E-step: build native-cone Mahalanobis posterior discriminants & Q_disc bases for stage t."""
    seen = [int(c) for c in seen_so_far]
    graph_info = analyze_co_observation_graph(records, seen)
    tmp_bank = clone_streaming_bank(prev_bank)
    tmp_bank.update_stage(
        u_expert_t=tf_b0_mod.get("text_x"), u_base_t=tf_b0_mod.get("text_x"), y_t=tf_b0_mod.get("text_y"),
        u_expert_i=tf_b0_mod.get("image_x"), u_base_i=tf_b0_mod.get("image_x"), y_i=tf_b0_mod.get("image_y"),
        paired_base_t=tf_b0_pair.get("paired_t"), paired_base_i=tf_b0_pair.get("paired_i"), reanchor_loo_guard=True,
    )
    canon = tmp_bank.canonical_stats(seen)
    e_head = SelfNormalizedBayesTransportHead(
        bridge_mode="conjugate_bayes_v6", partial_cov_mode="marginal_epistemic", shrinkage=shrinkage, scale_by_n=True,
    )
    e_head.fit_from_sufficient_stats(
        canon["towers"], None, None, protos_full, seen, fallback_scale=fallback_scale, paired_moments=canon["paired_moments"],
    )
    seen_pos = {c: i for i, c in enumerate(seen)}
    targets: dict[str, Any] = {"graph_info": graph_info, "towers": {}}
    for tw in ("text", "image"):
        supp_tw = sorted(set(graph_info["tower_supports"][tw]) & set(seen))
        u0_tw = tf_b0_mod.get(f"{tw}_x")
        if len(supp_tw) < 2 or tw not in e_head.weights or u0_tw is None or u0_tw.shape[0] == 0:
            targets["towers"][tw] = {"active": False, "supp": supp_tw}
            continue
        old_tw = sorted(c for c in seen if c not in set(supp_tw) and c in prev_bank.class_centroids[tw])
        cols_cls = supp_tw + old_tw
        col_idx = torch.tensor([seen_pos[c] for c in cols_cls], dtype=torch.long)
        w_sub = e_head.weights[tw].detach().cpu().double().index_select(0, col_idx)
        b_sub = e_head.biases[tw].detach().cpu().double().index_select(0, col_idx)
        z0 = l2_normalize(u0_tw).double() @ w_sub.T + b_sub.unsqueeze(0)
        spread_0 = float((z0.max(dim=-1).values - z0.median(dim=-1).values).mean().clamp_min(1e-4).item())
        tau_tr = min(max(float(e_head.taus[tw]), 2.0 / spread_0), 4.5 / spread_0)
        supp_set = set(supp_tw)
        log_off = torch.tensor(
            [math.log(max(float(graph_info["tower_propensities"][tw].get(c, 1.0)), 1e-6)) if c in supp_set else math.log(max(float(beta_old), 1e-6)) for c in cols_cls],
            dtype=torch.float64,
        )
        w_cent = w_sub - w_sub.mean(dim=0, keepdim=True)
        q_raw, r_mat = torch.linalg.qr(w_cent.T, mode="reduced")
        keep = r_mat.diagonal().abs() > 1e-7
        q_disc = q_raw[:, keep].float() if bool(keep.any()) else torch.empty((int(w_sub.shape[-1]), 0), dtype=torch.float32)
        targets["towers"][tw] = {
            "active": True, "supp": supp_tw, "old": old_tw, "cols_cls": cols_cls,
            "w_eff": (tau_tr * w_sub).float(), "b_eff": (tau_tr * b_sub + log_off).float(),
            "q_disc": q_disc, "tau_tr": float(tau_tr),
        }
    return targets


def train_closed_loop_v6_stage(
    *, vlm: MultimodalVLM, records: list[dict[str, Any]], posterior_targets: dict[str, Any],
    base0_cache: dict[str, dict[str, torch.Tensor]], stage_idx: int, epochs: int,
    effective_batch_size: int, micro_batch_size: int, lr: float, weight_decay: float,
    seed: int, use_amp: bool, tensor_store: PreprocessedTensorStore,
    lam_par: float = 0.04, lam_perp: float = 0.60, lam_bridge: float = 0.20,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """M-step: train active towers against E-step Mahalanobis posterior + orthogonal subspace preservation."""
    stage_seed = int(seed) + int(stage_idx) * 1009 + 17
    vlm.restore_base_weights()
    tw_targets = posterior_targets["towers"]
    active_tws = {tw for tw in ("text", "image") if tw_targets[tw].get("active", False)}
    with _fork_seeded_rng(stage_seed):
        if "seed" in inspect.signature(vlm.reset_lora).parameters:
            vlm.reset_lora(seed=stage_seed)
        else:
            vlm.reset_lora()
        active_params: list[torch.nn.Parameter] = []
        for name, mod in vlm.qv_modules.items():
            is_act = ("text" if name.startswith("text_model.") else "image") in active_tws
            mod.lora_a.requires_grad_(is_act); mod.lora_b.requires_grad_(is_act)
            if is_act:
                active_params.extend([mod.lora_a, mod.lora_b])
        eff_bs, micro_bs = max(1, int(effective_batch_size)), min(max(1, int(effective_batch_size)), max(1, int(micro_batch_size)))
        if eff_bs % micro_bs != 0:
            raise ValueError(f"effective_batch_size ({eff_bs}) must be divisible by micro_batch_size ({micro_bs})")
        if not active_params or not records:
            for p in vlm.lora_parameters():
                p.requires_grad_(True)
            return vlm.lora_state(), {
                "arm": "cs2_cl_stage", "stage": int(stage_idx), "objective": "cs2_cl_v6",
                "active_towers": sorted(active_tws), "optimizer_steps": 0, "microbatches_processed": 0,
                "amp_overflow_retries": 0, "n_records": len(records),
            }

        dev = vlm.device
        amp_on = bool(use_amp and dev == "cuda")
        amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
        dev_tw: dict[str, dict[str, Any]] = {}
        for tw in active_tws:
            tinfo, cols = tw_targets[tw], tw_targets[tw]["cols_cls"]
            max_c = max(cols)
            lut = torch.full((max_c + 2,), -1, dtype=torch.long, device=dev)
            for idx_c, cls_id in enumerate(cols):
                lut[int(cls_id)] = idx_c
            dev_tw[tw] = {"w_eff": tinfo["w_eff"].to(dev), "b_eff": tinfo["b_eff"].to(dev), "q_disc": tinfo["q_disc"].to(dev), "lut": lut, "max_c": max_c}

        opt = _make_adamw(active_params, lr=float(lr), weight_decay=float(weight_decay), use_fused=(dev == "cuda"))
        total_steps = max(1, int(epochs) * max(1, math.ceil(len(records) / eff_bs)))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=float(lr) * 0.05)
        rng = random.Random(int(seed) + int(stage_idx) * 101)
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_on and amp_dtype == torch.float16))
        vlm.clip.train()
        optimizer_steps = microbatches_processed = amp_retries = 0
        try:
            for _ in range(int(epochs)):
                for group in optimizer_batches(records, eff_bs, micro_bs, rng, tensor_store):
                    group_n = float(max(sum(len(c) for _, c in group), 1))

                    def backward() -> None:
                        for views, chunk in group:
                            act_v = [tw for tw in ("text", "image") if tw in views and tw in active_tws]
                            if not act_v:
                                continue
                            batch = tensor_store.collate_chunk(views, chunk)
                            dev_inp = {k: v.to(dev, non_blocking=True) for k, v in batch.items() if k not in ("label", "sample_id")}
                            y_g, sids = batch["label"].to(dev, non_blocking=True).long(), [str(s) for s in batch["sample_id"]]
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                                feats: dict[str, torch.Tensor] = {}
                                if "text" in act_v:
                                    feats["text"] = vlm.encode_text(dev_inp)
                                if "image" in act_v:
                                    feats["image"] = vlm.encode_image(dev_inp)
                            u_cur, u_ref, losses = {}, {}, []
                            for tw in ("text", "image"):
                                if tw in views and base0_cache.get(tw):
                                    refs = [base0_cache[tw].get(sid) for sid in sids]
                                    if all(r is not None for r in refs):
                                        u_ref[tw] = F.normalize(torch.stack(refs, dim=0).to(dev, dtype=torch.float32), dim=-1)  # type: ignore[arg-type]
                            for tw in act_v:
                                dt, u = dev_tw[tw], F.normalize(feats[tw].float(), dim=-1)
                                u_cur[tw] = u
                                y_loc = dt["lut"].index_select(0, torch.where((y_g >= 0) & (y_g <= dt["max_c"]), y_g, dt["max_c"] + 1))
                                valid = y_loc >= 0
                                l_tw = (F.cross_entropy(u @ dt["w_eff"].T + dt["b_eff"].unsqueeze(0), y_loc.clamp_min(0), reduction="none") * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
                                if tw in u_ref:
                                    delta = u - u_ref[tw]
                                    tot_sq = delta.square().sum(dim=-1)
                                    proj_sq = (delta @ dt["q_disc"]).square().sum(dim=-1) if dt["q_disc"].shape[1] > 0 else torch.zeros_like(tot_sq)
                                    l_tw = l_tw + 0.5 * (float(lam_par) * proj_sq + float(lam_perp) * (tot_sq - proj_sq).clamp_min(0.0)).mean()
                                losses.append(l_tw)
                            loss = torch.stack(losses).mean()
                            if float(lam_bridge) > 0.0 and "text" in views and "image" in views and len(chunk) >= 2 and "text" in u_ref and "image" in u_ref:
                                loss = loss + float(lam_bridge) * F.mse_loss(u_cur.get("text", u_ref["text"]) @ u_cur.get("image", u_ref["image"]).T, u_ref["text"] @ u_ref["image"].T)
                            scaler.scale(loss * (float(len(chunk)) / group_n)).backward()

                    retries = apply_scaled_update(opt, scaler, backward, clip_params=active_params, max_grad_norm=1.0)
                    amp_retries += retries; microbatches_processed += len(group) * (1 + retries); sched.step(); optimizer_steps += 1
        finally:
            vlm.clip.eval()
            for p in vlm.lora_parameters():
                p.requires_grad_(True)
        return vlm.lora_state(), {
            "arm": "cs2_cl_stage", "stage": int(stage_idx), "objective": "cs2_cl_v6", "active_towers": sorted(active_tws),
            "optimizer_steps": optimizer_steps, "microbatches_processed": microbatches_processed, "amp_overflow_retries": amp_retries, "n_records": len(records),
        }


class GramFisherConsolidator:
    """Support-aware activation-Gram Fisher continual consolidator in O(L * d_in^2) memory (0 exemplars)."""

    def __init__(self, vlm: MultimodalVLM) -> None:
        self.blocks: dict[str, tuple[str, str, str]] = {}
        for name in sorted(vlm.qv_modules):
            if name.endswith(".q_proj"):
                blk = name.rsplit(".", 1)[0]
                v_name = f"{blk}.v_proj"
                if v_name in vlm.qv_modules:
                    self.blocks[blk] = ("text" if blk.startswith("text_model.") else "image", name, v_name)
        self.prior_gram_sum: dict[str, torch.Tensor] = {}
        self.prior_weight_sum: dict[str, float] = {"text": 0.0, "image": 0.0}
        self.stages_info: list[dict[str, Any]] = []

    @torch.inference_mode()
    def _capture_records_grams(
        self, vlm: MultimodalVLM, store: PreprocessedTensorStore, records: list[dict[str, Any]], batch_size: int, use_amp: bool,
    ) -> dict[str, torch.Tensor]:
        if not records:
            return {}
        vlm.restore_base_weights(); vlm.zero_lora(); vlm.clip.eval()
        dev, amp_on = vlm.device, bool(use_amp and vlm.device == "cuda")
        amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
        gram_acc: dict[str, torch.Tensor] = {}
        tok_cnt: dict[str, int] = {}
        cur_mask: dict[str, torch.Tensor | None] = {"text": None}
        handles = []

        def _make_hook(blk_k: str, tw_k: str):
            def _hook(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0]
                m = cur_mask["text"] if tw_k == "text" else None
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    xf = x[m.bool()].float() if (m is not None and x.ndim == 3 and m.shape == x.shape[:2] and bool(m.any())) else x.reshape(-1, int(x.shape[-1])).float()
                    g = (xf.T @ xf).double()
                gram_acc[blk_k] = g if blk_k not in gram_acc else (gram_acc[blk_k] + g)
                tok_cnt[blk_k] = tok_cnt.get(blk_k, 0) + int(xf.shape[0])
            return _hook

        for blk, (tw, q_name, _) in self.blocks.items():
            handles.append(vlm.qv_modules[q_name].register_forward_pre_hook(_make_hook(blk, tw)))
        try:
            for views, batch in store.iter_batches(records, batch_size=batch_size, shuffle=False):
                dev_inp = {k: v.to(dev, non_blocking=True) for k, v in batch.items() if k not in ("label", "sample_id")}
                cur_mask["text"] = dev_inp.get("attention_mask")
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                    if "text" in views:
                        vlm.encode_text(dev_inp)
                    if "image" in views:
                        vlm.encode_image(dev_inp)
        finally:
            for h in handles:
                h.remove()
        return {blk: (gram_acc[blk].double().cpu() / float(max(tok_cnt.get(blk, 1), 1))) for blk in gram_acc}

    def record_stage(
        self, *, vlm: MultimodalVLM, store: PreprocessedTensorStore, fit_records: list[dict[str, Any]],
        mod_records: list[dict[str, Any]], seen_so_far: list[int], new_classes: list[int],
        stage_idx: int, is_completion: bool, batch_size: int, use_amp: bool,
    ) -> None:
        """Capture frozen theta_0 activation Grams for Stage t (and prior manifold G_0)."""
        fit_g = self._capture_records_grams(vlm, store, fit_records, batch_size, use_amp)
        mod_g = fit_g if (mod_records is fit_records) else self._capture_records_grams(vlm, store, mod_records, batch_size, use_amp)
        g_fit = analyze_co_observation_graph(fit_records, seen_so_far)
        g_mod = analyze_co_observation_graph(mod_records, seen_so_far)
        gamma = {tw: (float(len(g_fit["tower_supports"][tw])) if len(g_fit["tower_supports"][tw]) >= 2 else 0.0) for tw in ("text", "image")}
        for tw in ("text", "image"):
            w_mod = float(len(g_mod["tower_supports"][tw]))
            if w_mod > 0.0:
                self.prior_weight_sum[tw] += w_mod
                for blk, (btw, _, _) in self.blocks.items():
                    if btw == tw and blk in mod_g:
                        self.prior_gram_sum[blk] = (w_mod * mod_g[blk]) if blk not in self.prior_gram_sum else (self.prior_gram_sum[blk] + w_mod * mod_g[blk])
        self.stages_info.append({
            "stage": int(stage_idx), "is_completion": bool(is_completion or (int(stage_idx) >= 2 and not new_classes)),
            "gamma": gamma, "fit_grams": fit_g,
        })

    def consolidate(
        self, deltas: list[dict[str, torch.Tensor]], prior_alpha: float = 0.25, ridge_frac: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """Solve closed-form support-aware Gram-Fisher consolidation across stages via Cholesky."""
        if not deltas:
            return {}
        out: dict[str, torch.Tensor] = {}
        active_by_tw: dict[str, list[tuple[int, dict[str, Any]]]] = {"text": [], "image": []}
        tw_keys = {tw: [pk for _, (btw, qn, vn) in self.blocks.items() if btw == tw for pk in (qn, vn)] for tw in ("text", "image")}
        for idx, ent in enumerate(self.stages_info):
            if idx >= len(deltas):
                break
            for tw in ("text", "image"):
                max_norm = max((float(deltas[idx][k].float().norm().item()) for k in tw_keys[tw] if k in deltas[idx]), default=0.0)
                if ent["gamma"][tw] <= 0.0 or max_norm <= 1e-10:
                    continue
                if ent["is_completion"] and active_by_tw[tw]:
                    active_by_tw[tw][-1] = (idx, ent)
                else:
                    active_by_tw[tw].append((idx, ent))

        for blk, (tw, q_name, v_name) in self.blocks.items():
            acts = [(i, e) for i, e in active_by_tw[tw] if blk in e["fit_grams"]]
            if not acts:
                out[q_name] = torch.zeros_like(deltas[0][q_name].float().cpu())
                out[v_name] = torch.zeros_like(deltas[0][v_name].float().cpu())
                continue
            g_sum = sum(e["gamma"][tw] * e["fit_grams"][blk] for _, e in acts)
            sum_gam = sum(e["gamma"][tw] for _, e in acts)
            mean_gam = sum_gam / float(len(acts))
            g0 = (self.prior_gram_sum[blk] / max(self.prior_weight_sum[tw], 1.0)) if (blk in self.prior_gram_sum and self.prior_weight_sum[tw] > 0.0) else (g_sum / max(sum_gam, 1.0))
            g_tot = g_sum + float(prior_alpha) * mean_gam * g0
            g_tot = 0.5 * (g_tot + g_tot.T)
            d_in = int(g_tot.shape[0])
            mean_eig = max(float(torch.trace(g_tot).item()) / float(max(d_in, 1)), 1e-6)
            chol = torch.linalg.cholesky(g_tot + (float(ridge_frac) * mean_eig) * torch.eye(d_in, dtype=torch.float64))
            for pk in (q_name, v_name):
                rhs = sum(e["gamma"][tw] * (deltas[i][pk].double().cpu() @ e["fit_grams"][blk]) for i, e in acts)
                out[pk] = torch.cholesky_solve(rhs.T, chol).T.float().cpu()
        return out
