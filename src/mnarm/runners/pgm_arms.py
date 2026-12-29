"""PGM arms for the Same-Bank runner: merge with kernel-selected coefficients, then score like every merged arm."""

from __future__ import annotations

from typing import Any, Callable

import torch

from mnarm.methods import merge_task_deltas
from mnarm.methods.iterative_merging import _tower_of
from mnarm.methods.pgm import DEFAULT_GRID, make_vlm_eps_fn, theta0_kernel

PGM_DEFAULTS: dict[str, Any] = {
    "use_eps": True, "use_gamma": True, "group_by": "layer", "lam": 1.0, "sweeps": 1,
    "alpha_split": 0.5, "grid": list(DEFAULT_GRID),
}

PGM_DEFAULT_VARIANTS: dict[str, dict[str, Any]] = {
    "pgm_full": {},
    "pgm_no_eps": {"use_eps": False},
    "pgm_no_gamma": {"use_gamma": False},
    "pgm_tower": {"group_by": "tower"},
    "pgm_tensor": {"group_by": "tensor"},
    "pgm_lam_low": {"lam": 0.1},
    "pgm_lam_high": {"lam": 10.0},
}


def pgm_variants(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if not bool(config.get("include_pgm", False)):
        return {}
    chosen = config.get("pgm_variants")
    table = {str(k): dict(v or {}) for k, v in chosen.items()} if chosen else {k: dict(v) for k, v in PGM_DEFAULT_VARIANTS.items()}
    bad = [k for k in table if not k.startswith("pgm_")]
    if bad:
        raise ValueError(f"PGM variant names must start with 'pgm_': {bad}")
    shared = dict(config.get("pgm_defaults") or {})
    return {k: {**PGM_DEFAULTS, **shared, **v} for k, v in table.items()}


def stage_gamma(ds: dict[str, Any], modality: str, n_stages: int) -> list[float] | None:
    counts = [sum(1 for r in st.get("fit", ()) if modality in r.get("mask", ())) for st in ds["stages"]]
    if len(counts) != n_stages or max(counts, default=0) == 0:
        return None
    top = max(counts)
    return [c / top for c in counts]


def build_anchor_batches(store: Any, cal_recs: list[dict[str, Any]], batch_size: int) -> list[dict[str, torch.Tensor]]:
    out: list[dict[str, torch.Tensor]] = []
    for views, chunk in store.make_batch_specs(cal_recs, batch_size=batch_size, shuffle=False):
        if "image" in views:
            out.append({"pixel_values": store.collate_chunk(views, chunk)["pixel_values"]})
    return out


def _compact_trace(trace: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {tw: [{"stage": r["stage"], "gamma": r["gamma"], "alphas": r["alphas"]} for r in rows] for tw, rows in trace.items()}


def run_pgm_arms(
    *, variants: dict[str, dict[str, Any]], ds: dict[str, Any], exp_deltas: list[dict[str, torch.Tensor]], bank: Any,
    cal_recs: list[dict[str, Any]], vlm: Any, store: Any, eff_eval_bs: int, lora_rank_eff: int,
    zs_by_tw: dict[str, list[int]], fit_prof: Any, sp_state: dict[str, dict[str, Any]],
    run_arm_fn: Callable[..., None], want_arm: Callable[[str], bool],
) -> None:
    names = [n for n in variants if want_arm(n)]
    if not names:
        return
    prompts = list(ds["orig_prompts"])
    anchors = build_anchor_batches(store, cal_recs, eff_eval_bs)
    gamma = {tw: g for tw, g in (("text", stage_gamma(ds, "text", len(exp_deltas))), ("vision", stage_gamma(ds, "image", len(exp_deltas)))) if g is not None}
    plain = merge_task_deltas(exp_deltas, "opcm", rank_per_task=lora_rank_eff)
    other = {tw: {k: v for k, v in plain.items() if _tower_of(k) != tw} for tw in ("text", "vision")}
    cols = {"vision": list(zs_by_tw.get("image", [])), "text": list(zs_by_tw.get("text", []))}
    k0 = theta0_kernel(vlm, anchors, prompts) if anchors else None
    for name in names:
        spec = variants[name]
        eps = {}
        if spec["use_eps"] and k0 is not None:
            eps = {tw: make_vlm_eps_fn(vlm, anchors, prompts, k0, cols[tw], other_delta=other[tw]) for tw in ("vision", "text") if cols[tw]}
        trace: dict[str, list[dict[str, Any]]] = {}
        with fit_prof.track(f"merge:{name}"):
            delta = merge_task_deltas(
                exp_deltas, "pgm", rank_per_task=lora_rank_eff, alpha_split=float(spec["alpha_split"]),
                gamma_by_tower=gamma if spec["use_gamma"] else None, eps_fn_by_tower=eps or None,
                lam=float(spec["lam"]), grid=tuple(spec["grid"]), group_by=str(spec["group_by"]),
                sweeps=int(spec["sweeps"]), trace=trace,
            )
        rec = fit_prof.records[f"merge:{name}"]
        for st in sp_state.values():
            st["prof"].records[f"merge:{name}"] = dict(rec)
        run_arm_fn(name, "delta", delta, bank, None)
        for st in sp_state.values():
            st["arms"][name]["pgm_trace"] = _compact_trace(trace)
            st["arms"][name]["pgm_spec"] = {k: spec[k] for k in sorted(spec)}
        del delta
