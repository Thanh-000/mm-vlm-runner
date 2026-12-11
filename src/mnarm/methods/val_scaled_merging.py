"""Author validation-alpha scaling (DC-Merge vision_lora_merge/eval.py) and strict DC-Merge operator."""

from __future__ import annotations

from typing import Any

import torch

from mnarm.core.determinism import hw_bf16_supported
from mnarm.data.tensor_store import PreprocessedTensorStore
from mnarm.eval.metrics import eval_classification_metrics
from mnarm.methods.iterative_merging import _fast_svd, _prep_active
from mnarm.methods.subspace_merging import _svd_dev
from mnarm.models.vlm import MultimodalVLM, proto_logits


def dc_lora_matrix_author_strict(mats: list[torch.Tensor], rank_per_task: int = 8) -> torch.Tensor:
    """Verbatim DC-Merge LoRA (vision_lora_merge/merging_functions.py:140-192) with exact max(1, int(1e-3*numel))."""
    active, fallback = _prep_active(mats)
    if fallback is not None:
        return fallback
    dev, n, min_dim = _svd_dev(), len(active), min(active[0].shape)
    lr = max(1, min(int(rank_per_task), min_dim // n)) if n * int(rank_per_task) > min_dim else int(rank_per_task)
    with torch.no_grad():
        stk_in = torch.stack([m.to(dev) for m in active], dim=0)
        u_all, s_all, vh_all = _fast_svd(stk_in, rank_hint=lr)
        u_list = [u_all[i, :, :lr] for i in range(n)]
        v_list = [vh_all[i, :lr, :] for i in range(n)]
        s_mean = s_all[:, :lr].mean(dim=1, keepdim=True)
        smoothed_vecs = [(u_all[i, :, :lr] * s_mean[i : i + 1]) @ vh_all[i, :lr, :] for i in range(n)]
        u_u, _, vh_u = torch.linalg.svd(torch.cat(u_list, dim=1), full_matrices=False)
        u_v, _, vh_v = torch.linalg.svd(torch.cat(v_list, dim=0), full_matrices=False)
        cover_u, cover_vt = u_u @ vh_u, u_v @ vh_v
        ms = [cover_u.T @ sv @ cover_vt.T for sv in smoothed_vecs]

        filtered = []
        for t in ms:
            flat_abs = t.abs().view(-1)
            k_keep = max(1, int(1e-3 * int(flat_abs.numel())))
            thresh = torch.topk(flat_abs, k_keep).values.min()
            filtered.append(t * (t.abs() >= thresh))
        stk = torch.stack(filtered, dim=0)
        summed = stk.sum(dim=0)
        mask = torch.sign(stk) == torch.sign(summed).unsqueeze(0)
        agg = torch.where(summed == 0, torch.zeros_like(summed), (stk * mask).sum(dim=0) / mask.sum(dim=0).clamp_min(1))

        mask_m = torch.zeros_like(agg)
        for i in range(n):
            mask_m[i * lr : (i + 1) * lr, i * lr : (i + 1) * lr] = 1.0
        return (cover_u @ (agg * mask_m) @ cover_vt).float().cpu()


def merge_dc_lora_strict(deltas: list[dict[str, torch.Tensor]], rank_per_task: int = 8) -> dict[str, torch.Tensor]:
    """Merge chronological stage deltas with strict author DC-Merge top-0.1% pruning (no rank floor)."""
    if not deltas:
        raise ValueError("Cannot merge an empty list of task deltas")
    keys = sorted(deltas[0])
    if len(deltas) == 1:
        return {k: deltas[0][k].float().cpu().clone() for k in keys}
    return {k: dc_lora_matrix_author_strict([d[k] for d in deltas], rank_per_task=rank_per_task) for k in keys}


def precollate_cal_batches(
    cal_recs: list[dict[str, Any]],
    store: PreprocessedTensorStore,
    batch_size: int,
    device: str | torch.device,
) -> list[tuple[tuple[str, ...], dict[str, torch.Tensor], torch.Tensor]]:
    """Pre-collate calibration_latest_views once for reuse across alpha sweeps and mergers."""
    if not cal_recs:
        return []
    specs = store.make_batch_specs(cal_recs, batch_size=batch_size, shuffle=False)
    dev_str = str(device)
    keep_on_dev = dev_str.startswith("cuda") and len(cal_recs) <= 4096
    out: list[tuple[tuple[str, ...], dict[str, torch.Tensor], torch.Tensor]] = []
    for views, chunk in specs:
        raw_b = store.collate_chunk(views, chunk)
        inp = {
            k: (v.to(device, non_blocking=True) if keep_on_dev else v.contiguous())
            for k, v in raw_b.items()
            if k not in ("label", "sample_id")
        }
        lbl = torch.tensor([int(r["label"]) for r in chunk], dtype=torch.long)
        out.append((tuple(views), inp, lbl))
    return out


@torch.inference_mode()
def select_val_scaling_alpha(
    *,
    vlm: MultimodalVLM,
    delta_m: dict[str, torch.Tensor],
    cal_recs: list[dict[str, Any]],
    store: PreprocessedTensorStore,
    protos_full: torch.Tensor,
    seen_classes: list[int],
    batch_size: int,
    use_amp: bool,
    alphas: list[float] | tuple[float, ...] | None = None,
    precollated_cal: list[tuple[tuple[str, ...], dict[str, torch.Tensor], torch.Tensor]] | None = None,
) -> tuple[float, dict[str, torch.Tensor], dict[str, Any]]:
    """Sweep post-merge scaling alpha in [0.1..3.0] strictly on calibration_latest_views (DC-Merge eval.py)."""
    if not cal_recs:
        return 1.0, {k: v.clone() for k, v in delta_m.items()}, {"best_alpha": 1.0, "val_macro_f1": None, "n_cal": 0}

    grid = [float(a) for a in (alphas if alphas is not None else [round(0.1 * i, 2) for i in range(1, 31)])]
    batches = precollated_cal if precollated_cal is not None else precollate_cal_batches(cal_recs, store, batch_size, vlm.device)
    amp_on = bool(use_amp and vlm.device == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16

    best_alpha = 1.0
    best_key = (-1.0, -1.0, -1e9)
    curve: list[dict[str, float]] = []
    try:
        for a in grid:
            scaled = {k: float(a) * v for k, v in delta_m.items()}
            vlm.apply_dense_delta(scaled)
            vlm.clip.eval()
            score_chunks: list[torch.Tensor] = []
            lbl_chunks: list[torch.Tensor] = []
            for views, inp, lbl in batches:
                dev_inp = {
                    k: (v if str(v.device) == str(vlm.device) else v.to(vlm.device, non_blocking=True))
                    for k, v in inp.items()
                }
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                    ut = vlm.encode_text(dev_inp).float().cpu() if "text" in views else None
                    ui = vlm.encode_image(dev_inp).float().cpu() if "image" in views else None
                zt = proto_logits(ut, protos_full, seen_classes, vlm.logit_scale) if ut is not None else None
                zi = proto_logits(ui, protos_full, seen_classes, vlm.logit_scale) if ui is not None else None
                zp = 0.5 * (zt + zi) if (zt is not None and zi is not None) else (zt if zt is not None else zi)
                if zp is not None:
                    score_chunks.append(zp)
                    lbl_chunks.append(lbl)
            if not score_chunks:
                continue
            z_all, y_all = torch.cat(score_chunks, dim=0), torch.cat(lbl_chunks, dim=0)
            m = eval_classification_metrics(z_all, y_all, seen_classes)
            mf1, acc = float(m["macro_f1"]), float(m["accuracy"])
            curve.append({"alpha": float(a), "macro_f1": round(mf1, 6), "accuracy": round(acc, 6)})
            cand_key = (round(mf1, 9), round(acc, 9), -abs(float(a) - 1.0))
            if cand_key > best_key:
                best_key, best_alpha = cand_key, float(a)
    finally:
        vlm.restore_base_weights()
        vlm.zero_lora()

    best_delta = {k: float(best_alpha) * v.float().cpu().clone() for k, v in delta_m.items()}
    return best_alpha, best_delta, {"best_alpha": float(best_alpha), "val_macro_f1": best_key[0], "n_cal": len(cal_recs), "grid_size": len(grid), "curve": curve}
