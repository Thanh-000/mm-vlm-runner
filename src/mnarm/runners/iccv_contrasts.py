"""Matched within-stream contrasts and descriptive statistics for the supplementary report."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

_T_CRIT_95 = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646,
    8: 2.3060, 9: 2.2622, 10: 2.2281, 11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448,
    15: 2.1314, 16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860, 21: 2.0796,
    22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595, 26: 2.0555, 27: 2.0518, 28: 2.0484,
    29: 2.0452, 30: 2.0423,
}


def mean_std(vals: list[float]) -> tuple[float, float | None]:
    if not vals:
        return float("nan"), None
    m = sum(vals) / float(len(vals))
    if len(vals) < 2:
        return m, None
    var = sum((v - m) ** 2 for v in vals) / float(len(vals) - 1)
    return m, math.sqrt(max(0.0, var))


def mean_std_t_ci95(vals: list[float]) -> dict[str, float | int | None]:
    m, sd = mean_std(vals)
    if m != m:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    if sd is None:
        return {"n": len(vals), "mean": round(m, 3), "std": None, "ci95_low": None, "ci95_high": None}
    t_crit = _T_CRIT_95.get(len(vals) - 1, 1.9600)
    half = t_crit * sd / math.sqrt(float(len(vals)))
    return {
        "n": len(vals),
        "mean": round(m, 3),
        "std": round(sd, 3),
        "ci95_low": round(m - half, 3),
        "ci95_high": round(m + half, 3),
    }


def cell_val(rec: dict[str, Any], arm: str, reg: str, metric: str = "macro_f1") -> float | None:
    rg = rec.get("arms", {}).get(arm, {}).get("regimes", {}).get(reg)
    if not rg:
        return None
    val = rg.get("summary", {}).get("view3_mean_f1") if metric == "view3" else rg.get("paired", {}).get(metric)
    return float(val) * 100.0 if val is not None else None


def _filter_complete_prefix_cells(
    cells: set[Any], required_protos: tuple[str, ...],
) -> list[Any]:
    req_set = set(required_protos)
    by_pfx: dict[tuple[Any, ...], dict[str, Any]] = defaultdict(dict)
    for k in cells:
        if k[-1] in req_set:
            by_pfx[k[:-1]][str(k[-1])] = k
    out = [
        by_pfx[pfx][pr]
        for pfx in sorted(by_pfx)
        if req_set.issubset(by_pfx[pfx].keys())
        for pr in required_protos
    ]
    return sorted(out)


def aggregate_within_stream_contrasts(
    by_seed: dict[int, dict[Any, dict[str, Any]]],
    common_cells: set[Any],
    *,
    required_protos: tuple[str, ...] = ("P1", "P2", "P3", "P4"),
    require_complete_protos: bool = False,
) -> dict[str, dict[str, Any]]:
    """Compute Paired Macro-F1 contrasts strictly inside each (seed, cell) on complete protocol sets."""
    specs = (
        ("tsvm_css_minus_ncm", "tsvm", "zero_mnar", "tsvm", "ncm", None),
        ("tsvm_css_minus_oas", "tsvm", "zero_mnar", "tsvm", "oas_lda", None),
        ("css_exposure_minus_mean", "exposure", "zero_mnar", "mean", "zero_mnar", None),
        ("css_tsvm_minus_exposure", "tsvm", "zero_mnar", "exposure", "zero_mnar", None),
        ("css_opcm_minus_exposure", "opcm", "zero_mnar", "exposure", "zero_mnar", None),
        ("css_tsvm_minus_mean", "tsvm", "zero_mnar", "mean", "zero_mnar", None),
        ("ncm_tsvm_minus_mean", "tsvm", "ncm", "mean", "ncm", None),
        ("tsvm_css_minus_theta0_frozen", "tsvm", "zero_mnar", "theta0_frozen", "zero_mnar", None),
        ("pgm_full_minus_opcm", "pgm_full", "zero_mnar", "opcm", "zero_mnar", None),
        ("pgm_full_minus_pgm_no_eps", "pgm_full", "zero_mnar", "pgm_no_eps", "zero_mnar", None),
        ("pgm_full_minus_pgm_no_gamma", "pgm_full", "zero_mnar", "pgm_no_gamma", "zero_mnar", None),
        ("pgm_full_minus_pgm_tower", "pgm_full", "zero_mnar", "pgm_tower", "zero_mnar", None),
        ("pgm_full_minus_pgm_tensor", "pgm_full", "zero_mnar", "pgm_tensor", "zero_mnar", None),
        ("did_tsvm_vs_mean_css_minus_ncm", "tsvm", "zero_mnar", "tsvm", "ncm", ("mean", "zero_mnar", "mean", "ncm")),
    )
    eligible = _filter_complete_prefix_cells(common_cells, required_protos) if require_complete_protos else sorted(common_cells)
    out: dict[str, dict[str, Any]] = {}
    for cname, a1, r1, a0, r0, did_b in specs:
        per_seed = {s: [] for s in sorted(by_seed)}
        valid_keys = []
        members = [(a1, r1), (a0, r0)]
        if did_b is not None:
            members.extend([(did_b[0], did_b[1]), (did_b[2], did_b[3])])
        per_key_deltas: dict[Any, dict[int, float]] = {}
        for key in eligible:
            deltas = {}
            for seed, cells in by_seed.items():
                values = [cell_val(cells.get(key, {}), a, reg) for a, reg in members]
                if any(v is None for v in values):
                    break
                delta = values[0] - values[1]
                if did_b is not None:
                    delta -= values[2] - values[3]
                deltas[seed] = delta
            if len(deltas) == len(by_seed) and deltas:
                per_key_deltas[key] = deltas
        final_keys = _filter_complete_prefix_cells(set(per_key_deltas), required_protos) if require_complete_protos else sorted(per_key_deltas)
        for key in final_keys:
            valid_keys.append(list(key))
            for seed, delta in per_key_deltas[key].items():
                per_seed[seed].append(delta)
        if valid_keys:
            seed_means = {s: sum(v) / len(v) for s, v in per_seed.items()}
            ci = mean_std_t_ci95(list(seed_means.values()))
            diffs = [d for values in per_seed.values() for d in values]
            out[cname] = {
                "mean": round(float(ci["mean"]), 4),
                "std": round(float(ci["std"]), 4) if ci["std"] is not None else None,
                "ci95_t_low": ci["ci95_low"],
                "ci95_t_high": ci["ci95_high"],
                "std_unit": "seed_mean",
                "seed_means": seed_means,
                "n_seeds": len(seed_means),
                "matched_cells": valid_keys,
                "min": round(min(diffs), 4),
                "max": round(max(diffs), 4),
                "pos_wins": sum(d > 0 for d in diffs),
                "n": len(diffs),
                "dependence_note": "pos_wins pools dependent (seed, dataset, backbone, protocol) cells; infer uncertainty from seed_means std/ci95_t.",
            }
    return out


def summarize_per_dataset_backbone(
    by_seed: dict[int, dict[Any, dict[str, Any]]],
    common_cells: set[Any],
    eval_arms: tuple[str, ...],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute per-(dataset, backbone) mean, std, and 95% t-CI across seeds without cross-dataset cancellation."""
    seeds = sorted(by_seed)
    pfxs = sorted({(k[-3], k[-2]) for k in common_cells})
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for ds, bb in pfxs:
        pfx_cells = {k for k in common_cells if k[-3] == ds and k[-2] == bb}
        pfx_key = f"{ds}:{bb}"
        arm_map: dict[str, dict[str, Any]] = {}
        for arm in eval_arms:
            entry: dict[str, Any] = {}
            for tag, prs, rg in (
                ("all_css", ("P1", "P2", "P3", "P4"), "zero_mnar"),
                ("p12_css", ("P1", "P2"), "zero_mnar"),
                ("p34_css", ("P3", "P4"), "zero_mnar"),
                ("p34_ncm", ("P3", "P4"), "ncm"),
            ):
                elig = _filter_complete_prefix_cells(pfx_cells, prs)
                if not elig:
                    continue
                if any(cell_val(by_seed[s][k], arm, rg) is None for s in seeds for k in elig):
                    continue
                per_s = [sum(float(cell_val(by_seed[s][k], arm, rg)) for k in elig) / float(len(elig)) for s in seeds]
                entry[tag] = mean_std_t_ci95(per_s)
            if entry:
                arm_map[arm] = entry
        if arm_map:
            out[pfx_key] = arm_map
    return out
