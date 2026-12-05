"""ICCV classification, calibration (ECE/NLL/Brier), cone geometry, and paired bootstrap metrics."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.nn import functional as F

from mnarm.models.vlm import l2_normalize


def compute_gini(counts: torch.Tensor) -> float:
    """Compute Gini concentration coefficient across class counts (Sato et al., arXiv:2609.01103 Eq. 11.2)."""
    c = int(counts.numel())
    tot = float(counts.sum().item())
    if c <= 1 or tot <= 0.0:
        return 0.0
    ms = counts.detach().cpu().double().sort().values
    ranks = torch.arange(1, c + 1, dtype=torch.float64)
    return float(((2.0 * (ranks * ms).sum()) / (float(c) * tot) - float(c + 1) / float(c)).item())


def compute_ece(probs: torch.Tensor, y_local: torch.Tensor, n_bins: int = 15) -> float:
    """Compute top-1 Expected Calibration Error with equal-width confidence bins."""
    if probs.shape[0] == 0:
        return 0.0
    conf, pred = probs.max(dim=-1)
    correct = (pred == y_local).float()
    ece = 0.0
    n = float(probs.shape[0])
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    for b_idx in range(n_bins):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        in_bin = (conf >= lo) & (conf <= hi) if b_idx == 0 else (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum().item())
        if cnt > 0:
            ece += (float(cnt) / n) * abs(float(correct[in_bin].mean().item()) - float(conf[in_bin].mean().item()))
    return float(ece)


def compute_balanced_ece(probs: torch.Tensor, y_local: torch.Tensor, num_classes: int, n_bins: int = 15) -> float:
    """Compute inverse-frequency class-balanced Expected Calibration Error (bECE)."""
    if probs.shape[0] == 0:
        return 0.0
    conf, pred = probs.max(dim=-1)
    correct = (pred == y_local).double()
    counts = torch.bincount(y_local, minlength=int(num_classes)).double()
    k_present = max(int((counts > 0).sum().item()), 1)
    sw = 1.0 / (float(k_present) * counts[y_local].clamp_min(1.0))
    sw = sw / sw.sum().clamp_min(1e-12)
    bece = 0.0
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    for b_idx in range(n_bins):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        in_bin = (conf >= lo) & (conf <= hi) if b_idx == 0 else (conf > lo) & (conf <= hi)
        w_bin = float(sw[in_bin].sum().item())
        if w_bin > 0.0:
            acc_b = float((sw[in_bin] * correct[in_bin]).sum().item()) / w_bin
            conf_b = float((sw[in_bin] * conf[in_bin].double()).sum().item()) / w_bin
            bece += w_bin * abs(acc_b - conf_b)
    return float(bece)


def _macro_f1_from_cm(cm: torch.Tensor, class_indices: list[int]) -> float:
    denom = (cm.sum(dim=0) + cm.sum(dim=1)).double()
    tp = cm.diag().double()
    f1_per_cls = torch.where(denom > 0, 2.0 * tp / denom.clamp_min(1.0), torch.zeros_like(tp))
    return float(f1_per_cls[class_indices].mean().item())


def eval_classification_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    classes: list[int],
    early_classes: list[int] | None = None,
    late_classes: list[int] | None = None,
    missing_mod_classes: list[int] | None = None,
    sensitivity_excluded_class: int | None = None,
) -> dict[str, Any]:
    """Compute Macro-F1 (all & 7-cls), Accuracy, Early/Late/Missing-Mod Recall, ECE, NLL, and Brier."""
    cls_list = [int(c) for c in classes]
    z = logits.detach().cpu().float()
    y = labels.detach().cpu().long()
    if z.shape != (len(y), len(cls_list)) or not torch.isfinite(z).all():
        raise ValueError(f"Invalid logits shape/finiteness: {tuple(z.shape)} vs n={len(y)}, k={len(cls_list)}")

    cls_map = {c: i for i, c in enumerate(cls_list)}
    y_local = torch.tensor([cls_map[int(v)] for v in y.tolist()], dtype=torch.long)
    probs = F.softmax(z, dim=-1)
    nll = float(F.cross_entropy(z, y_local).item())
    y_oh = F.one_hot(y_local, num_classes=len(cls_list)).float()
    brier = float((probs - y_oh).square().sum(dim=-1).mean().item())
    ece = compute_ece(probs, y_local, n_bins=15)
    bal_ece = compute_balanced_ece(probs, y_local, len(cls_list), n_bins=15)

    pred_local = z.argmax(dim=-1)
    k = len(cls_list)
    cm = torch.bincount(k * y_local + pred_local, minlength=k * k).reshape(k, k)
    denom = (cm.sum(dim=0) + cm.sum(dim=1)).double()
    tp = cm.diag().double()
    supp_i, tp_i = cm.sum(dim=1), cm.diag()
    fp_i, fn_i = cm.sum(dim=0) - tp_i, supp_i - tp_i
    per_cls_f1 = [float(2.0 * tp[i] / denom[i]) if denom[i] > 0 else 0.0 for i in range(k)]
    macro_f1 = sum(per_cls_f1) / max(k, 1)
    worst_class_f1 = min(per_cls_f1) if per_cls_f1 else 0.0
    acc = float((cm.diag().sum() / max(int(cm.sum().item()), 1)).item())

    recalls = {cls_list[i]: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else None) for i in range(k)}
    early_vals = [recalls[c] for c in (early_classes or []) if recalls.get(c) is not None]
    late_vals = [recalls[c] for c in (late_classes or []) if recalls.get(c) is not None]
    mm_cls = list(missing_mod_classes) if missing_mod_classes is not None else []
    mm_rec_vals = [recalls[c] for c in mm_cls if recalls.get(c) is not None]
    mm_f1_vals = [per_cls_f1[cls_map[c]] for c in mm_cls if c in cls_map]
    early_rec = sum(early_vals) / len(early_vals) if early_vals else None
    late_rec = sum(late_vals) / len(late_vals) if late_vals else None
    missing_mod_rec = sum(mm_rec_vals) / len(mm_rec_vals) if mm_rec_vals else None
    missing_mod_f1 = sum(mm_f1_vals) / len(mm_f1_vals) if mm_f1_vals else None

    cls_7 = [i for i, c in enumerate(cls_list) if c != sensitivity_excluded_class]
    macro_f1_7cls = (sum(per_cls_f1[i] for i in cls_7) / len(cls_7)) if (len(cls_list) == 8 and sensitivity_excluded_class in cls_map and cls_7) else None
    pred_gini = compute_gini(cm.sum(dim=0))
    label_gini = compute_gini(cm.sum(dim=1))
    excess_gini = float(pred_gini - label_gini)

    return {
        "n": int(len(y)),
        "macro_f1": float(macro_f1),
        "macro_f1_7cls": float(macro_f1_7cls) if macro_f1_7cls is not None else None,
        "accuracy": float(acc),
        "early_recall": float(early_rec) if early_rec is not None else None,
        "late_recall": float(late_rec) if late_rec is not None else None,
        "missing_mod_recall": float(missing_mod_rec) if missing_mod_rec is not None else None,
        "missing_mod_f1": float(missing_mod_f1) if missing_mod_f1 is not None else None,
        "per_class_recall": {str(c): (round(v, 6) if v is not None else None) for c, v in recalls.items()},
        "per_class_f1": {str(cls_list[i]): round(per_cls_f1[i], 6) for i in range(k)},
        "per_class_support": {str(cls_list[i]): int(supp_i[i].item()) for i in range(k)},
        "per_class_tp": {str(cls_list[i]): int(tp_i[i].item()) for i in range(k)},
        "per_class_fp": {str(cls_list[i]): int(fp_i[i].item()) for i in range(k)},
        "per_class_fn": {str(cls_list[i]): int(fn_i[i].item()) for i in range(k)},
        "worst_class_f1": float(worst_class_f1),
        "pred_gini": float(pred_gini),
        "excess_gini": float(excess_gini),
        "ece": float(ece),
        "balanced_ece": float(bal_ece),
        "nll": float(nll),
        "brier": float(brier),
    }


def eval_view_suite(
    logits_by_view: dict[str, torch.Tensor],
    labels: torch.Tensor,
    classes: list[int],
    early_classes: list[int] | None = None,
    late_classes: list[int] | None = None,
    missing_mod_classes: list[int] | None = None,
    zero_support_by_tower: dict[str, list[int]] | None = None,
    sensitivity_excluded_class: int | None = None,
) -> dict[str, Any]:
    """Evaluate text, image, and paired views plus 3-view mean, worst-view, and missing-modality recalls."""
    views = {
        vw: eval_classification_metrics(logits_by_view[vw], labels, classes, early_classes, late_classes, missing_mod_classes, sensitivity_excluded_class)
        for vw in ("text", "image", "paired")
        if vw in logits_by_view
    }
    f1_vals = [views[vw]["macro_f1"] for vw in ("text", "image", "paired") if vw in views]
    summary: dict[str, Any] = {
        "n_views": len(f1_vals),
        "view3_mean_f1": sum(f1_vals) / 3 if len(f1_vals) == 3 else None,
        "worst_view_f1": min(f1_vals) if len(f1_vals) == 3 else None,
    }
    if "paired" in views:
        er = views["paired"]["early_recall"]
        lr = views["paired"]["late_recall"]
        if er is not None and lr is not None:
            summary["paired_worst_group_recall"] = min(er, lr)
    zs_vals: list[float] = []
    if zero_support_by_tower:
        for tw in ("text", "image"):
            zs_c = zero_support_by_tower.get(tw, [])
            if zs_c and tw in views:
                pcr = views[tw]["per_class_recall"]
                zs_vals.extend(float(pcr[str(c)]) for c in zs_c if pcr.get(str(c)) is not None)
    summary["zero_support_unimodal_recall"] = (sum(zs_vals) / len(zs_vals)) if zs_vals else None
    return {**views, "summary": summary}


def measure_cone_drift(u_adapted: torch.Tensor | None, u_base: torch.Tensor | None) -> dict[str, Any]:
    """Measure global cone-center angular drift (deg) and spread radii r_0, r_m on unit sphere."""
    if u_adapted is None or u_base is None or u_adapted.shape[0] == 0:
        return {"theta_deg": 0.0, "r_0": None, "r_m": None, "kappa_raw": 1.0, "top1_ev": 0.0}

    u0 = l2_normalize(u_base).to(dtype=torch.float64, device="cpu")
    um = l2_normalize(u_adapted).to(dtype=torch.float64, device="cpu")
    m0 = u0.mean(dim=0)
    mm = um.mean(dim=0)
    r0 = float(m0.norm().item())
    rm = float(mm.norm().item())
    mu0 = m0 / max(r0, 1e-12)
    mum = mm / max(rm, 1e-12)
    cos_t = max(-1.0, min(1.0, float(torch.dot(mu0, mum).item())))
    theta_deg = math.degrees(math.acos(cos_t))

    r0_c = min(max(r0, 1e-6), 1.0 - 1e-6)
    rm_c = min(max(rm, 1e-6), 1.0 - 1e-6)
    kap_0 = r0_c / math.sqrt(1.0 - r0_c * r0_c)
    kap_m = rm_c / math.sqrt(1.0 - rm_c * rm_c)

    diff = um - u0
    s2 = torch.linalg.eigvalsh((diff.T @ diff) if diff.shape[0] >= diff.shape[1] else (diff @ diff.T)).clamp_min(0.0)
    top1_ev = float((s2[-1] / s2.sum().clamp_min(1e-24)).item()) if s2.numel() > 0 else 0.0
    return {
        "theta_deg": float(theta_deg),
        "r_0": float(r0),
        "r_m": float(rm),
        "kappa_raw": float(kap_0 / max(kap_m, 1e-12)),
        "top1_ev": float(top1_ev),
    }


def _batch_macro_f1(flat_idx: torch.Tensor, idx_c: torch.Tensor, k: int) -> torch.Tensor:
    cur = idx_c.shape[0]
    cm = torch.zeros((cur, k * k), dtype=torch.int64).scatter_add_(1, flat_idx[idx_c], torch.ones_like(idx_c, dtype=torch.int64)).view(cur, k, k).double()
    den = cm.sum(dim=1) + cm.sum(dim=2)
    return torch.where(den > 0, 2.0 * cm.diagonal(dim1=1, dim2=2) / den.clamp_min(1.0), 0.0).mean(dim=1)


def _summarize_boot(point_diff: float, boot_parts: list[torch.Tensor], n_resamples: int, estimand: str = "fixed_trained_models_row_resample") -> dict[str, Any]:
    boot_t = torch.cat(boot_parts, dim=0).sort().values if boot_parts else torch.zeros(0, dtype=torch.float64)
    ci_lo = float(torch.quantile(boot_t, 0.025).item())
    ci_hi = float(torch.quantile(boot_t, 0.975).item())
    p_pos = float(((boot_t <= 0.0).sum().item() + 1.0) / float(n_resamples + 1))
    p_neg = float(((boot_t >= 0.0).sum().item() + 1.0) / float(n_resamples + 1))
    return {
        "delta_macro_f1": float(point_diff), "ci95_low": ci_lo, "ci95_high": ci_hi,
        "p_value": min(1.0, 2.0 * min(p_pos, p_neg)), "n_resamples": int(n_resamples),
        "estimand": estimand,
    }


def _cluster_group_cm(flat_idx: torch.Tensor, k: int, cluster_ids: list[str]) -> torch.Tensor:
    cl_map: dict[str, int] = {}
    rows_t = torch.tensor([cl_map.setdefault(str(cid), len(cl_map)) for cid in cluster_ids], dtype=torch.long)
    cm_cl = torch.zeros((len(cl_map), k * k), dtype=torch.int64)
    return cm_cl.index_put_((rows_t, flat_idx), torch.ones_like(flat_idx, dtype=torch.int64), accumulate=True)


def _batch_cluster_macro_f1(cm_cl: torch.Tensor, idx_c: torch.Tensor, k: int) -> torch.Tensor:
    cm = cm_cl[idx_c].sum(dim=1).view(idx_c.shape[0], k, k).double()
    den = cm.sum(dim=1) + cm.sum(dim=2)
    return torch.where(den > 0, 2.0 * cm.diagonal(dim1=1, dim2=2) / den.clamp_min(1.0), 0.0).mean(dim=1)


def _run_boot_f1(flats: list[torch.Tensor], k: int, n: int, n_resamples: int, seed: int, cluster_ids: list[str] | None, combine) -> tuple[list[torch.Tensor], str]:
    n_unique_cl = len(set(cluster_ids)) if cluster_ids is not None else 0
    use_cl = cluster_ids is not None and len(cluster_ids) == n and 20 <= n_unique_cl < n
    gen, parts, n_res = torch.Generator().manual_seed(int(seed)), [], int(n_resamples)
    if use_cl:
        assert cluster_ids is not None
        cms = [_cluster_group_cm(fl, k, cluster_ids) for fl in flats]
        n_cl = int(cms[0].shape[0])
        for start in range(0, n_res, 250):
            idx_c = torch.randint(0, n_cl, (min(250, n_res - start), n_cl), generator=gen)
            parts.append(combine([_batch_cluster_macro_f1(cm, idx_c, k) for cm in cms]))
        return parts, "fixed_trained_models_cluster_resample"
    for start in range(0, n_res, 250):
        idx_c = torch.randint(0, n, (min(250, n_res - start), n), generator=gen)
        parts.append(combine([_batch_macro_f1(fl, idx_c, k) for fl in flats]))
    return parts, "fixed_trained_models_row_resample"


def paired_bootstrap_diff(
    logits_a: torch.Tensor, logits_b: torch.Tensor, labels: torch.Tensor, classes: list[int],
    n_resamples: int = 10000, seed: int = 11, cluster_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI and two-sided p-value for Macro-F1 difference (A minus B; cluster-aware when clusters repeat)."""
    cls_map, k = {int(c): i for i, c in enumerate(classes)}, len(classes)
    y_loc = torch.tensor([cls_map[int(v)] for v in labels.detach().cpu().tolist()], dtype=torch.long)
    pa, pb = logits_a.detach().cpu().argmax(dim=-1), logits_b.detach().cpu().argmax(dim=-1)
    idx_all, n = list(range(k)), int(y_loc.shape[0])
    pt = lambda p: _macro_f1_from_cm(torch.bincount(k * y_loc + p, minlength=k * k).reshape(k, k), idx_all)
    parts, est = _run_boot_f1([k * y_loc + pa, k * y_loc + pb], k, n, n_resamples, seed, cluster_ids, lambda vs: vs[0] - vs[1])
    return _summarize_boot(pt(pa) - pt(pb), parts, n_resamples, est)


def paired_bootstrap_interaction_diff(
    logits_a1: torch.Tensor, logits_a0: torch.Tensor, logits_b1: torch.Tensor, logits_b0: torch.Tensor,
    labels: torch.Tensor, classes: list[int], n_resamples: int = 10000, seed: int = 11, cluster_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Paired bootstrap CI for interaction DiD: (F1(A1)-F1(A0)) - (F1(B1)-F1(B0))."""
    cls_map, k = {int(c): i for i, c in enumerate(classes)}, len(classes)
    y_loc = torch.tensor([cls_map[int(v)] for v in labels.detach().cpu().tolist()], dtype=torch.long)
    preds = [z.detach().cpu().argmax(dim=-1) for z in (logits_a1, logits_a0, logits_b1, logits_b0)]
    idx_all, n = list(range(k)), int(y_loc.shape[0])
    pt = lambda p: _macro_f1_from_cm(torch.bincount(k * y_loc + p, minlength=k * k).reshape(k, k), idx_all)
    point_did = (pt(preds[0]) - pt(preds[1])) - (pt(preds[2]) - pt(preds[3]))
    parts, est = _run_boot_f1([k * y_loc + p for p in preds], k, n, n_resamples, seed, cluster_ids, lambda vs: (vs[0] - vs[1]) - (vs[2] - vs[3]))
    return _summarize_boot(point_did, parts, n_resamples, est)


def holm_bonferroni_adjust(boot_map: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Apply step-down Holm-Bonferroni correction across a family of bootstrap comparisons."""
    if not boot_map:
        return boot_map
    m = len(boot_map)
    ordered = sorted(boot_map.items(), key=lambda kv: float(kv[1].get("p_value", 1.0)))
    running_max = 0.0
    for rank_i, (_, rec) in enumerate(ordered):
        raw_p = float(rec.get("p_value", 1.0))
        adj = min(1.0, max(running_max, raw_p * float(m - rank_i)))
        running_max = adj
        rec["p_value_holm"] = float(adj)
    return boot_map


def eval_retrieval_r1(
    feats_t: torch.Tensor,
    feats_i: torch.Tensor,
    ref_t: torch.Tensor | None = None,
    ref_i: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute multi-positive duplicate-safe cross-modal Recall@1 (I->T and T->I) plus strict diagonal diagnostics."""
    if feats_t.shape[0] == 0 or feats_t.shape[0] != feats_i.shape[0]:
        return {"i2t_r1": 0.0, "t2i_r1": 0.0}
    ut = torch.nn.functional.normalize(feats_t.detach().cpu().float(), dim=-1)
    ui = torch.nn.functional.normalize(feats_i.detach().cpu().float(), dim=-1)
    rt = torch.nn.functional.normalize(ref_t.detach().cpu().float(), dim=-1) if ref_t is not None else ut
    ri = torch.nn.functional.normalize(ref_i.detach().cpu().float(), dim=-1) if ref_i is not None else ui
    if rt.shape[0] != ut.shape[0] or ri.shape[0] != ui.shape[0]:
        raise ValueError("Reference retrieval tensors must match feats row count")
    sim = ui @ ut.T
    diag_idx = torch.arange(sim.shape[0])
    top_t = sim.argmax(dim=1)
    top_i = sim.argmax(dim=0)
    # Any caption paired with an identical reference image embedding (cos >= 1 - 1e-6) is a valid I->T positive (and vice versa).
    same_i = (ri @ ri.T) >= (1.0 - 1e-6)
    same_t = (rt @ rt.T) >= (1.0 - 1e-6)
    valid = same_i | same_t
    i2t_r1 = float(valid[diag_idx, top_t].float().mean().item())
    t2i_r1 = float(valid[diag_idx, top_i].float().mean().item())
    return {
        "i2t_r1": i2t_r1,
        "t2i_r1": t2i_r1,
        "i2t_r1_strict_diag": float((top_t == diag_idx).float().mean().item()),
        "t2i_r1_strict_diag": float((top_i == diag_idx).float().mean().item()),
    }

