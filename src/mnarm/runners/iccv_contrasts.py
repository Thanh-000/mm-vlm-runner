"""Matched within-stream contrasts and descriptive statistics for the supplementary report."""

import math
from typing import Any


def mean_std(vals: list[float]) -> tuple[float, float | None]:
    if not vals:
        return float("nan"), None
    m = sum(vals) / float(len(vals))
    if len(vals) < 2:
        return m, None
    var = sum((v - m) ** 2 for v in vals) / float(len(vals) - 1)
    return m, math.sqrt(max(0.0, var))


def cell_val(rec: dict[str, Any], arm: str, reg: str, metric: str = "macro_f1") -> float | None:
    rg = rec.get("arms", {}).get(arm, {}).get("regimes", {}).get(reg)
    if not rg:
        return None
    val = rg.get("summary", {}).get("view3_mean_f1") if metric == "view3" else rg.get("paired", {}).get(metric)
    return float(val) * 100.0 if val is not None else None


def aggregate_within_stream_contrasts(
    by_seed: dict[int, dict[Any, dict[str, Any]]],
    common_cells: set[Any],
) -> dict[str, dict[str, Any]]:
    """Compute Paired Macro-F1 contrasts strictly inside each (seed, cell) before summarizing across cells."""
    specs = (
        ("tsvm_css_minus_ncm", "tsvm", "zero_mnar", "tsvm", "ncm", None),
        ("tsvm_css_minus_oas", "tsvm", "zero_mnar", "tsvm", "oas_lda", None),
        ("css_exposure_minus_mean", "exposure", "zero_mnar", "mean", "zero_mnar", None),
        ("css_tsvm_minus_exposure", "tsvm", "zero_mnar", "exposure", "zero_mnar", None),
        ("css_opcm_minus_exposure", "opcm", "zero_mnar", "exposure", "zero_mnar", None),
        ("css_tsvm_minus_mean", "tsvm", "zero_mnar", "mean", "zero_mnar", None),
        ("ncm_tsvm_minus_mean", "tsvm", "ncm", "mean", "ncm", None),
        ("tsvm_css_minus_theta0_frozen", "tsvm", "zero_mnar", "theta0_frozen", "zero_mnar", None),
        ("did_tsvm_vs_mean_css_minus_ncm", "tsvm", "zero_mnar", "tsvm", "ncm", ("mean", "zero_mnar", "mean", "ncm")),
    )
    out: dict[str, dict[str, Any]] = {}
    for cname, a1, r1, a0, r0, did_b in specs:
        per_seed = {s: [] for s in sorted(by_seed)}
        keys = []
        members = [(a1, r1), (a0, r0)]
        if did_b is not None:
            members.extend([(did_b[0], did_b[1]), (did_b[2], did_b[3])])
        for key in sorted(common_cells):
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
                keys.append(list(key))
                for seed, delta in deltas.items():
                    per_seed[seed].append(delta)
        if keys:
            seed_means = {s: sum(v) / len(v) for s, v in per_seed.items()}
            mu, sd = mean_std(list(seed_means.values()))
            diffs = [d for values in per_seed.values() for d in values]
            out[cname] = {
                "mean": round(mu, 4), "std": round(sd, 4) if sd is not None else None,
                "std_unit": "seed_mean", "seed_means": seed_means, "n_seeds": len(seed_means),
                "matched_cells": keys, "min": round(min(diffs), 4), "max": round(max(diffs), 4),
                "pos_wins": sum(d > 0 for d in diffs), "n": len(diffs),
            }
    return out
