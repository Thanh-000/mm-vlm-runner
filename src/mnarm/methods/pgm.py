"""PGM (Platonic Gauge Merging): OPCM-based continual merging with kernel-selected per-group coefficients.

Components (all training-free, label-free; only forwards on unlabeled anchors are needed):

1. ``pgm_merge`` / ``pgm_merge_tower``: sequential OPCM projection per tower, but the cleaned update of every
   stage enters with a coefficient ``alpha_group * gamma_{tower,stage}``.  With all coefficients equal to 1 and
   ``renorm=True`` this is exactly OPCM (verified against ``_opcm_merge_tower`` in tests/test_pgm.py).
   ``alpha_group`` is chosen by minimising  eps_U(alpha)^2 + lam * sum (1 - alpha)^2  over a grid, where eps_U is the
   cross-modal kernel discrepancy on prompts of classes without support (``make_vlm_eps_fn``).  The search is greedy
   stage by stage and group by group (coordinate descent): at each step the chosen value is never worse than
   alpha = 1 given the same history, but there is no global optimality guarantee over the whole sequence.
2. ``gpa_consensus`` (pgm_shared.py): generalized Procrustes over several feature sets (stage experts + theta_0) giving a consensus
   configuration G and the non-rotatable residuals E_i.  Rotations only, never scaling.
3. ``fill_missing_shift`` (pgm_shared.py): predicts the kernel/feature shift of a (tower, class) pair that has no data from the other
   tower's shift, through a rank-limited orthogonal map fitted on classes observed by both towers, with
   leave-one-class-out reliability and the CS2 weight r / (1 - r^2).

Nothing here is validated on real CLIP/SigLIP runs yet.  The unit tests use synthetic data and a mock VLM.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Sequence

import torch

from mnarm.methods.iterative_merging import _fast_svd, _gpu_svd_allowed, _tower_of

EpsFn = Callable[[dict[str, torch.Tensor]], float]
DEFAULT_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def opcm_clean_matrix(prev_m: torch.Tensor, task_m: torch.Tensor, alpha_split: float) -> torch.Tensor:
    """Part of ``task_m`` not already used by the accumulated update ``prev_m`` (same rule as OPCM)."""
    if float(task_m.norm().item()) <= 1e-12 or float(prev_m.norm().item()) <= 1e-12 or prev_m.ndim != 2:
        return task_m
    sq = prev_m.shape[0] == prev_m.shape[1]
    u, s, vh = _fast_svd(prev_m, rank_hint=32) if sq else torch.linalg.svd(prev_m, full_matrices=False)
    pos_rank = int((s > 1e-6).sum().item())
    if sq and u.shape[1] < prev_m.shape[0] and pos_rank >= u.shape[1]:
        u, s, vh = torch.linalg.svd(prev_m, full_matrices=False)
        pos_rank = int((s > 1e-6).sum().item())
    s_sum = s.sum().clamp_min(1e-12)
    split_rank = int((s.cumsum(dim=0) / s_sum > float(alpha_split)).float().argmax().item())
    proj = u.T @ task_m @ vh.T
    if sq and u.shape[1] < prev_m.shape[0]:
        dp = torch.zeros_like(proj)
        if pos_rank > 0:
            dp.diagonal()[:pos_rank].copy_(proj.diagonal()[:pos_rank])
        dp[:split_rank, :split_rank] = proj[:split_rank, :split_rank]
        return task_m - (u @ dp @ vh)
    if pos_rank > 0:
        proj.diagonal()[:pos_rank].fill_(0.0)
    proj[:split_rank, :split_rank] = 0.0
    return u @ proj @ vh


def group_of(key: str, group_by: str) -> str:
    """Coefficient group of a tensor key: 'tower' (coarsest), 'layer' (default) or 'tensor' (finest)."""
    if group_by == "tensor":
        return key
    tw = _tower_of(key)
    if group_by == "tower":
        return tw
    if group_by == "layer":
        m = re.search(r"(?:layers|layer|blocks|resblocks)\.(\d+)\.", key)
        return f"{tw}.L{m.group(1)}" if m else f"{tw}.other"
    raise ValueError(f"group_by must be 'tower', 'layer' or 'tensor', got {group_by!r}")


def _vec_norm(d: dict[str, torch.Tensor], keys: Sequence[str]) -> float:
    return float(torch.cat([d[k].reshape(-1) for k in keys]).norm().item())


def pgm_merge_tower(
    deltas: list[dict[str, torch.Tensor]],
    keys: list[str],
    alpha_split: float = 0.5,
    gamma: Sequence[float] | None = None,
    eps_fn: EpsFn | None = None,
    lam: float = 1.0,
    grid: Sequence[float] = DEFAULT_GRID,
    group_by: str = "layer",
    sweeps: int = 1,
    renorm: bool = True,
    trace: list[dict[str, Any]] | None = None,
) -> dict[str, torch.Tensor]:
    """Sequentially merge the active stages of one tower.

    ``gamma[i]`` is the support weight of stage i for this tower (default 1).  ``eps_fn`` maps a candidate merged
    delta of this tower (dict key -> tensor, on the working device) to the scalar kernel discrepancy eps_U; when it is
    None every group coefficient is 1.  Coefficients are fitted stage by stage by coordinate descent over ``grid``.
    """
    if not deltas:
        raise ValueError("pgm_merge_tower needs at least one stage")
    gam = [1.0] * len(deltas) if gamma is None else [float(g) for g in gamma]
    if len(gam) != len(deltas):
        raise ValueError("gamma must have one entry per stage")
    dev = torch.device("cuda" if _gpu_svd_allowed() else "cpu")
    merged = {k: float(gam[0]) * deltas[0][k].float().to(dev).clone() for k in keys}
    all_norms = [_vec_norm({k: deltas[0][k].float() for k in keys}, keys)]
    prev_lambda = 1.0
    groups: dict[str, list[str]] = {}
    for k in keys:
        groups.setdefault(group_of(k, group_by), []).append(k)
    with torch.no_grad():
        for i, nxt in enumerate(deltas[1:], start=1):
            t_vec = {k: nxt[k].float().to(dev) for k in keys}
            all_norms.append(_vec_norm(t_vec, keys))
            avg_norm = sum(all_norms) / float(len(all_norms))
            cleaned = {k: opcm_clean_matrix(merged[k], t_vec[k], alpha_split) for k in keys}
            base = {k: prev_lambda * merged[k] for k in keys}
            alphas = {g: 1.0 for g in groups}

            def assemble(al: dict[str, float]) -> tuple[dict[str, torch.Tensor], float]:
                cand = {k: base[k] + al[group_of(k, group_by)] * gam[i] * cleaned[k] for k in keys}
                cur = _vec_norm(cand, keys)
                if renorm and cur > 1e-12 and avg_norm > 1e-12:
                    sc = avg_norm / cur
                    cand = {k: v * sc for k, v in cand.items()}
                return cand, cur

            rec: dict[str, Any] = {"stage": i, "gamma": gam[i], "alphas": {}, "J": {}}
            if eps_fn is not None:
                for _ in range(max(1, int(sweeps))):
                    for g, gk in groups.items():
                        if sum(float(cleaned[k].norm().item()) for k in gk) <= 1e-12:
                            continue
                        best_a, best_j, js = alphas[g], math.inf, {}
                        for a in grid:
                            trial = dict(alphas)
                            trial[g] = float(a)
                            cand, _ = assemble(trial)
                            j = float(eps_fn(cand)) ** 2 + float(lam) * (1.0 - float(a)) ** 2
                            js[float(a)] = j
                            if j < best_j - 1e-15:
                                best_a, best_j = float(a), j
                        alphas[g] = best_a
                        rec["J"][g] = js
            rec["alphas"] = dict(alphas)
            cand, cur = assemble(alphas)
            merged = cand
            prev_lambda = (cur / avg_norm) if (renorm and cur > 1e-12 and avg_norm > 1e-12) else 1.0
            if trace is not None:
                trace.append(rec)
    return {k: merged[k].detach().cpu() for k in keys}


def pgm_merge(
    deltas: list[dict[str, torch.Tensor]],
    keys: list[str] | None = None,
    alpha_split: float = 0.5,
    gamma_by_tower: dict[str, Sequence[float]] | None = None,
    eps_fn_by_tower: dict[str, EpsFn] | None = None,
    lam: float = 1.0,
    grid: Sequence[float] = DEFAULT_GRID,
    group_by: str = "layer",
    sweeps: int = 1,
    renorm: bool = True,
    trace: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, torch.Tensor]:
    """PGM over chronologically ordered per-stage dense deltas; towers are merged independently like OPCM.

    ``gamma_by_tower[tower][stage]`` (stage = index in ``deltas``) down-weights stages with little data for a tower;
    stages whose delta is zero on a tower are skipped, as in OPCM.  ``eps_fn_by_tower[tower]`` evaluates the kernel
    discrepancy of a candidate merged delta of that tower with the other tower held fixed by the caller.
    """
    keys = sorted(deltas[0]) if keys is None else list(keys)
    by_tw: dict[str, list[str]] = {}
    for k in keys:
        by_tw.setdefault(_tower_of(k), []).append(k)
    out: dict[str, torch.Tensor] = {}
    for tw, tw_keys in by_tw.items():
        idx = [i for i, d in enumerate(deltas) if sum(float(d[k].float().norm().item()) for k in tw_keys) > 1e-12]
        if not idx:
            for k in tw_keys:
                out[k] = torch.zeros_like(deltas[0][k].float().cpu())
            continue
        g_all = (gamma_by_tower or {}).get(tw)
        gam = None if g_all is None else [float(g_all[i]) for i in idx]
        if len(idx) == 1:
            s = 1.0 if gam is None else gam[0]
            for k in tw_keys:
                out[k] = s * deltas[idx[0]][k].float().cpu().clone()
            continue
        tr: list[dict[str, Any]] | None = [] if trace is not None else None
        out.update(pgm_merge_tower(
            [deltas[i] for i in idx], tw_keys, alpha_split=alpha_split, gamma=gam,
            eps_fn=(eps_fn_by_tower or {}).get(tw), lam=lam, grid=grid, group_by=group_by,
            sweeps=sweeps, renorm=renorm, trace=tr,
        ))
        if trace is not None and tr is not None:
            trace[tw] = tr
    return out


def _normalized_features(vlm: Any, anchor_batches: Sequence[dict[str, torch.Tensor]], prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    dev = getattr(vlm, "device", "cpu")
    fi = []
    with torch.no_grad():
        for b in anchor_batches:
            x = {k: v.to(dev) for k, v in b.items()}
            fi.append(torch.nn.functional.normalize(vlm.encode_image(x).float(), dim=-1).cpu())
        ft = torch.nn.functional.normalize(vlm.encode_prompts_current(list(prompts)).float(), dim=-1).cpu()
    return torch.cat(fi, dim=0), ft


def theta0_kernel(vlm: Any, anchor_batches: Sequence[dict[str, torch.Tensor]], prompts: list[str]) -> torch.Tensor:
    """K0[i, j] = <f_0(x_i), g_0(p_j)> on unlabeled anchor images x all class prompts, frozen theta_0."""
    vlm.apply_dense_delta({})
    try:
        fi, ft = _normalized_features(vlm, anchor_batches, prompts)
    finally:
        vlm.restore_base_weights()
    return fi @ ft.T


def make_vlm_eps_fn(
    vlm: Any,
    anchor_batches: Sequence[dict[str, torch.Tensor]],
    prompts: list[str],
    k0: torch.Tensor,
    unsupported_cols: Sequence[int],
    other_delta: dict[str, torch.Tensor] | None = None,
) -> EpsFn:
    """eps_U(candidate) = || K_theta[:, U] - K_theta0[:, U] ||_F with the other tower fixed to ``other_delta``."""
    cols = list(unsupported_cols)
    if not cols:
        raise ValueError("unsupported_cols is empty: eps_U is undefined without zero-support classes")

    def eps_fn(candidate: dict[str, torch.Tensor]) -> float:
        full = dict(other_delta or {})
        full.update({k: v.detach().cpu() for k, v in candidate.items()})
        vlm.apply_dense_delta(full)
        try:
            fi, ft = _normalized_features(vlm, anchor_batches, prompts)
        finally:
            vlm.restore_base_weights()
        return float(torch.linalg.norm((fi @ ft.T)[:, cols] - k0[:, cols]).item())

    return eps_fn
