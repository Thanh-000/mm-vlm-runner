"""PGM components 2 and 3: generalized Procrustes consensus and shared-shift extrapolation (see pgm.py)."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch


def procrustes_rotation(f: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """R in O(d) minimising ||f R - g||_F (no scaling)."""
    u, _, vh = torch.linalg.svd(f.double().T @ g.double(), full_matrices=False)
    return (u @ vh).to(f.dtype)


def gpa_consensus(feats: Sequence[torch.Tensor], n_iter: int = 200, tol: float = 1e-10) -> dict[str, Any]:
    """Consensus G of centered feature sets (n, d) of the same anchors, in the frame of ``feats[0]``.

    Returns rotations R_i, consensus G, residuals E_i = X_i R_i - G (the part rotations cannot remove) and
    rho_i = 1 - ||X_i R_i - G||^2 / ||X_i - G||^2 (share of disagreement with G that a rotation removes; nan for
    the reference set feats[0], whose frame defines G).
    """
    xs = [f.double() - f.double().mean(dim=0, keepdim=True) for f in feats]
    g = xs[0].clone()
    rs = [torch.eye(x.shape[1], dtype=torch.float64) for x in xs]
    prev = math.inf
    for _ in range(n_iter):
        rs = [procrustes_rotation(x, g) for x in xs]
        g = torch.stack([x @ r for x, r in zip(xs, rs)]).mean(dim=0)
        cost = float(sum(((x @ r - g) ** 2).sum() for x, r in zip(xs, rs)).item())
        if abs(prev - cost) <= tol * max(1.0, prev):
            break
        prev = cost
    r0 = rs[0]
    rs = [r @ r0.T for r in rs]
    g = g @ r0.T
    res = [x @ r - g for x, r in zip(xs, rs)]
    rho = []
    for x, e in zip(xs, res):
        before = float(((x - g) ** 2).sum().item())
        rho.append(1.0 - float((e ** 2).sum().item()) / before if before > 1e-18 else 1.0)
    rho[0] = math.nan
    return {"G": g, "R": rs, "E": res, "rho": rho, "cost": prev}


def _rank_limited_map(d_src: torch.Tensor, d_tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthogonal Procrustes restricted to the span of the observed source shifts: x -> (x U) Vh."""
    p = d_src.double().T @ d_tgt.double()
    u, s, vh = torch.linalg.svd(p, full_matrices=False)
    r = int((s > 1e-9 * max(float(s[0]), 1e-30)).sum().item()) if s.numel() else 0
    return u[:, :r], vh[:r, :]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm().item()), float(b.norm().item())
    return float((a @ b).item() / (na * nb)) if na > 1e-12 and nb > 1e-12 else 0.0


def fill_missing_shift(
    d_src: torch.Tensor, d_tgt: torch.Tensor, x_src_new: torch.Tensor, r_clip: float = 0.99,
) -> dict[str, Any]:
    """Predict the target-tower shift of a class observed only by the source tower.

    d_src, d_tgt: (c, dim) shifts of the c classes observed by both towers (feature-space shifts, or kernel columns
    K_theta[:, class] - K_theta0[:, class], which are frame free).  x_src_new: (dim,) source shift of the new class.
    Returns the in-span prediction, its coverage (share of x_src_new inside the span of observed shifts), the
    leave-one-class-out reliability r, the CS2 weight w = r / (1 - r^2), the blend beta = w / (1 + w) and
    filled = beta * prediction.  With c < dim the map is only identified inside the span of the observed shifts.
    """
    c = int(d_src.shape[0])
    if c < 2 or d_tgt.shape[0] != c:
        raise ValueError("need >= 2 classes observed by both towers, with matching rows")
    u, vh = _rank_limited_map(d_src, d_tgt)
    x = x_src_new.double()
    pred = (x @ u) @ vh
    coverage = float((x @ u).norm().item() / max(float(x.norm().item()), 1e-12))
    rs, rel = [], []
    if c >= 3:
        for j in range(c):
            keep = [i for i in range(c) if i != j]
            uj, vhj = _rank_limited_map(d_src[keep], d_tgt[keep])
            pj = (d_src[j].double() @ uj) @ vhj
            rs.append(_cos(pj, d_tgt[j].double()))
            rel.append(float((pj - d_tgt[j].double()).norm().item() / max(float(d_tgt[j].double().norm().item()), 1e-12)))
    r = float(sum(rs) / len(rs)) if rs else 0.0
    rc = min(max(r, 0.0), float(r_clip))
    w = rc / (1.0 - rc * rc)
    beta = w / (1.0 + w)
    return {
        "pred": pred, "coverage": coverage, "r_loco": r, "rel_err_loco": (sum(rel) / len(rel)) if rel else None,
        "w": w, "beta": beta, "filled": beta * pred, "rank": int(u.shape[1]),
    }


def kernel_shift_descriptors(k_adapted: torch.Tensor, k0: torch.Tensor) -> torch.Tensor:
    """Per-class descriptors (classes, anchors): columns of K_theta - K_theta0 (invariant to a common tower rotation)."""
    return (k_adapted - k0).T.contiguous()


def descriptor_agreement(da: torch.Tensor, db: torch.Tensor) -> dict[str, float]:
    """H1 statistic: mean cosine of matching class descriptors minus the mean cosine of mismatched classes."""
    a = torch.nn.functional.normalize(da.double(), dim=-1)
    b = torch.nn.functional.normalize(db.double(), dim=-1)
    cm = a @ b.T
    c = cm.shape[0]
    diag = float(cm.diagonal().mean().item())
    off = float((cm.sum() - cm.diagonal().sum()).item() / max(c * (c - 1), 1))
    return {"matched": diag, "mismatched": off, "gap": diag - off}
