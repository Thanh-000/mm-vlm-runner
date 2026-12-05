"""Spherical sufficient statistics, O(d^2) cross-moments, and conjugate Empirical-Bayes estimators."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import torch
from torch.nn import functional as F

from mnarm.methods.iterative_merging import _gpu_svd_allowed
from mnarm.models.vlm import l2_normalize


def _svd_polar(mat: torch.Tensor) -> torch.Tensor:
    dev = torch.device("cuda") if _gpu_svd_allowed() else torch.device("cpu")
    u_m, _, vh_m = torch.linalg.svd(mat.to(dev), full_matrices=False)
    return (u_m @ vh_m).to(dtype=torch.float64, device="cpu")


def _polar_low_rank(src_c: torch.Tensor, dst_c: torch.Tensor, eff_anchor: float) -> tuple[torch.Tensor, torch.Tensor] | None:
    if 2 * int(src_c.shape[0]) >= int(src_c.shape[1]):
        return None
    q, _ = torch.linalg.qr(torch.cat([src_c.T, dst_c.T], dim=1), mode="reduced")
    eye_r = torch.eye(int(q.shape[1]), dtype=torch.float64)
    u_s, _, vh_s = torch.linalg.svd(float(eff_anchor) * eye_r + (dst_c @ q).T @ (src_c @ q), full_matrices=False)
    return q, (u_s @ vh_s) - eye_r


def _shrink_sample_cov(sample_cov: torch.Tensor, n_samples: int, dim: int, shrinkage: float | None = None, jitter: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Apply closed-form OAS shrinkage to a within-class sample covariance and invert via Cholesky."""
    eye = torch.eye(dim, dtype=torch.float64)
    tr_s = float(torch.trace(sample_cov).item())
    if tr_s <= 0.0 or n_samples <= 1:
        return eye, eye, 1.0
    mu_iso = max(tr_s / float(dim), 1e-8)

    if shrinkage is None:
        tr_s2 = float(sample_cov.square().sum().item())
        num = (1.0 - 2.0 / float(dim)) * tr_s2 + tr_s * tr_s
        den = (float(n_samples) + 1.0 - 2.0 / float(dim)) * (tr_s2 - (tr_s * tr_s) / float(dim))
        rho = 1.0 if den <= 1e-30 else min(1.0, max(0.0, num / den))
    else:
        rho = min(1.0, max(0.0, float(shrinkage)))

    cov = (1.0 - rho) * sample_cov + rho * mu_iso * eye + float(jitter) * eye
    return cov, torch.cholesky_inverse(torch.linalg.cholesky(cov)), float(rho)


def _oas_shrinkage_covariance(features: torch.Tensor, labels: torch.Tensor, obs_classes: list[int], shrinkage: float | None = None, jitter: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute pooled within-class covariance with closed-form OAS shrinkage."""
    u = features.to(dtype=torch.float64, device="cpu")
    n, d = u.shape
    eye = torch.eye(d, dtype=torch.float64)
    resid_parts = [u[labels == int(c)] - u[labels == int(c)].mean(dim=0, keepdim=True) for c in obs_classes if bool((labels == int(c)).any())]
    if not resid_parts or n <= len(obs_classes):
        return eye, eye, 1.0
    resid = torch.cat(resid_parts, dim=0)
    sample_cov = (resid.T @ resid) / float(max(n - len(obs_classes), 1))
    return _shrink_sample_cov(sample_cov, n_samples=n, dim=d, shrinkage=shrinkage, jitter=jitter)


def _identity_anchored_procrustes(src: torch.Tensor, dst: torch.Tensor, anchor_weight: float = 1.0, scale_by_n: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit scale-aware mean-shifted orthogonal Procrustes R mapping centered src -> dst."""
    d = src.shape[-1]
    src64, dst64 = src.to(dtype=torch.float64, device="cpu"), dst.to(dtype=torch.float64, device="cpu")
    src_mean, dst_mean = src64.mean(dim=0), dst64.mean(dim=0)
    src_c, dst_c = src64 - src_mean.unsqueeze(0), dst64 - dst_mean.unsqueeze(0)
    if src64.shape[0] < 2 or float(src_c.norm().item()) < 1e-8 or float(dst_c.norm().item()) < 1e-8:
        return torch.eye(d, dtype=torch.float64), src_mean, dst_mean
    eff_anchor = (float(anchor_weight) * max(float(src64.shape[0]) / float(d), 1e-3)) if scale_by_n else float(anchor_weight)
    fac = _polar_low_rank(src_c, dst_c, eff_anchor)
    if fac is not None:
        return torch.eye(d, dtype=torch.float64) + (fac[0] @ fac[1]) @ fac[0].T, src_mean, dst_mean
    return _svd_polar(eff_anchor * torch.eye(d, dtype=torch.float64) + (dst_c.T @ src_c)), src_mean, dst_mean


def _procrustes_apply_centered(src: torch.Tensor, dst: torch.Tensor, vec: torch.Tensor, anchor_weight: float = 1.0, scale_by_n: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    d = int(src.shape[-1])
    src64, dst64 = src.to(dtype=torch.float64, device="cpu"), dst.to(dtype=torch.float64, device="cpu")
    src_mean, dst_mean = src64.mean(dim=0), dst64.mean(dim=0)
    src_c, dst_c = src64 - src_mean.unsqueeze(0), dst64 - dst_mean.unsqueeze(0)
    v = vec.to(dtype=torch.float64, device="cpu") - src_mean
    if src64.shape[0] < 2 or float(src_c.norm().item()) < 1e-8 or float(dst_c.norm().item()) < 1e-8:
        return v, dst_mean
    eff_anchor = (float(anchor_weight) * max(float(src64.shape[0]) / float(d), 1e-3)) if scale_by_n else float(anchor_weight)
    fac = _polar_low_rank(src_c, dst_c, eff_anchor)
    if fac is not None:
        return v + fac[0] @ (fac[1] @ (fac[0].T @ v)), dst_mean
    return _svd_polar(eff_anchor * torch.eye(d, dtype=torch.float64) + (dst_c.T @ src_c)) @ v, dst_mean


def _procrustes_from_cross_moments(n_pairs: int, sum_src: torch.Tensor, sum_dst: torch.Tensor, cross_dst_src: torch.Tensor, anchor_weight: float = 1.0, scale_by_n: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(d^2) sufficient-statistics orthogonal Procrustes with zero stored samples."""
    d, n_f = int(sum_src.numel()), float(max(int(n_pairs), 1))
    src_mean, dst_mean = sum_src.to(dtype=torch.float64, device="cpu") / n_f, sum_dst.to(dtype=torch.float64, device="cpu") / n_f
    eye = torch.eye(d, dtype=torch.float64)
    if n_pairs < 2:
        return eye, src_mean, dst_mean
    cov = cross_dst_src.to(dtype=torch.float64, device="cpu") - n_f * torch.outer(dst_mean, src_mean)
    if float(cov.norm().item()) < 1e-10:
        return eye, src_mean, dst_mean
    eff_anchor = (float(anchor_weight) * max(n_f / float(d), 1e-3)) if scale_by_n else float(anchor_weight)
    return _svd_polar(eff_anchor * eye + cov), src_mean, dst_mean


def _safe_precision_from_cov(
    cov: torch.Tensor, is_partial: bool, partial_cov_mode: str, sigma2_trans: float = 0.0, alpha_ep: float = 0.5,
) -> torch.Tensor:
    """Prevent precision nullspace explosion and over-anisotropy on partial towers (S_m != Y)."""
    d = cov.shape[0]
    if partial_cov_mode == "isotropic_vmf":
        return torch.eye(d, dtype=torch.float64)
    if not is_partial or partial_cov_mode == "raw_oas":
        return torch.cholesky_inverse(torch.linalg.cholesky(cov))
    tr = max(float(torch.trace(cov).item()), 1e-12)
    lam_eff = max(float(cov.square().sum().item()) / tr, tr / float(d), 1e-6)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    lam_floor = eigvals.clamp_min(lam_eff)
    if partial_cov_mode == "marginal_epistemic":
        a_ep = min(1.0, max(0.0, float(alpha_ep)))
        lam_safe = (1.0 - a_ep) * lam_floor + a_ep * lam_eff + max(float(sigma2_trans), 0.0)
    else:
        lam_safe = lam_floor
    return (eigvecs / lam_safe.unsqueeze(0)) @ eigvecs.T


def _equalize_mahalanobis_centroids(mu_stack: torch.Tensor, prec: torch.Tensor, obs_indices: list[int]) -> torch.Tensor:
    """Equalize quadratic Mahalanobis norms so missing classes incur zero bias penalty."""
    m_norms = (mu_stack * (mu_stack @ prec)).sum(dim=-1).clamp_min(1e-12).sqrt()
    target_m = m_norms[obs_indices].mean() if obs_indices else m_norms.mean()
    return mu_stack * (target_m / m_norms).unsqueeze(-1)


def _scale_to_norm(vec: torch.Tensor, target_norm: float) -> torch.Tensor:
    return (vec / vec.norm().clamp_min(1e-12)) * float(target_norm)


def _stratified_folds(labels: list[int], k_folds: int) -> list[list[int]]:
    by_cls: dict[int, list[int]] = defaultdict(list)
    for idx, yv in enumerate(labels):
        by_cls[int(yv)].append(idx)
    folds: list[list[int]] = [[] for _ in range(k_folds)]
    for cls in sorted(by_cls):
        for pos, row_idx in enumerate(by_cls[cls]):
            folds[pos % k_folds].append(row_idx)
    return [sorted(f) for f in folds]


def _fit_oof_tau(oof_scores: torch.Tensor, oof_y_local: torch.Tensor, num_obs: int, balanced: bool = True) -> float:
    """Fit 1 scalar log-temperature tau > 0 in exact nat-scale via OOF NLL (class-balanced or empirical)."""
    if oof_scores.numel() == 0 or num_obs < 2:
        return 1.0
    if balanced:
        counts = torch.bincount(oof_y_local, minlength=num_obs).to(torch.float64).clamp_min(1.0)
        sw = 1.0 / counts[oof_y_local]
        sw = sw / sw.sum().clamp_min(1e-12)
    else:
        sw = torch.full((oof_y_local.shape[0],), 1.0 / float(max(oof_y_local.shape[0], 1)), dtype=torch.float64)
    z64 = oof_scores.to(torch.float64)
    spread = float((z64.max(dim=-1).values - z64.median(dim=-1).values).mean().clamp_min(1e-4).item())
    init_tau = min(max(2.0 / spread, 1e-4), 5.0)
    log_tau = torch.tensor(math.log(init_tau), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_tau], lr=1.0, max_iter=60, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        tau = torch.exp(torch.clamp(log_tau, -12.0, 6.0))
        loss = (sw * F.cross_entropy(tau * z64, oof_y_local, reduction="none")).sum() + 1e-3 * (log_tau - math.log(init_tau)).square()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(torch.clamp(log_tau.detach(), -12.0, 6.0)).item())


def _fit_direct_oof_tau(
    u: torch.Tensor, y: torch.Tensor, obs: list[int], shrinkage: float | None, is_partial: bool,
    partial_cov_mode: str, sigma2_trans: float, calib_folds: int, alpha_ep: float = 0.5,
) -> float:
    """Estimate OOF temperature tau_m using exact inference precision (with epistemic shrinkage)."""
    counts = [int((y == c).sum().item()) for c in obs]
    if len(obs) < 2 or not counts or min(counts) < 2:
        return 1.0
    folds = _stratified_folds([int(v) for v in y.tolist()], min(calib_folds, min(counts)))
    obs_map = {c: i for i, c in enumerate(obs)}
    oof_scores_list, oof_y_list, all_idx, obs_rng = [], [], set(range(int(u.shape[0]))), list(range(len(obs)))
    for f_idx in folds:
        tr_idx = sorted(all_idx - set(f_idx))
        u_tr, y_tr = u[tr_idx], y[tr_idx]
        cov_f, _, _ = _oas_shrinkage_covariance(u_tr, y_tr, obs, shrinkage=shrinkage)
        prec_f = _safe_precision_from_cov(cov_f, is_partial, partial_cov_mode, sigma2_trans=sigma2_trans, alpha_ep=alpha_ep)
        mu_mat = torch.stack([u_tr[y_tr == c].mean(dim=0) for c in obs], dim=0)
        if partial_cov_mode not in ("raw_oas", "spectral_floor_noeq"):
            mu_mat = _equalize_mahalanobis_centroids(mu_mat, prec_f, obs_rng)
        w_f = mu_mat @ prec_f
        oof_scores_list.append(u[f_idx] @ w_f.T + (-0.5 * (mu_mat * w_f).sum(dim=-1)).unsqueeze(0))
        oof_y_list.append(torch.tensor([obs_map[int(v)] for v in y[f_idx].tolist()], dtype=torch.long))
    return _fit_oof_tau(torch.cat(oof_scores_list, dim=0), torch.cat(oof_y_list, dim=0), len(obs))


def _fit_stat_oof_tau(
    centroids: dict[int, torch.Tensor], counts: dict[int, int], raw_sample_cov: torch.Tensor | None,
    prec: torch.Tensor, is_partial: bool, partial_cov_mode: str, calib_folds: int = 4, seed: int = 1729,
    extra_centroids: list[torch.Tensor] | None = None, trans_std: float = 0.0,
) -> float:
    """Calibrate nat-scale tau_m over all |Y| centroids from full-rank covariance sufficient statistics."""
    obs = sorted(centroids)
    k_cls = len(obs)
    if k_cls < 2:
        return 1.0
    extra = list(extra_centroids or ())
    k_tot, d, n_folds = k_cls + len(extra), int(centroids[obs[0]].numel()), max(2, int(calib_folds))
    g = torch.Generator().manual_seed(int(seed) + 37 * k_tot + d)
    mean_norm = sum(float(centroids[c].norm().item()) for c in obs) / float(k_cls)
    if raw_sample_cov is not None:
        eig_v, eig_u = torch.linalg.eigh(raw_sample_cov.to(dtype=torch.float64, device="cpu"))
        sqrt_cov = eig_u * eig_v.clamp_min(0.0).sqrt().unsqueeze(0)
    else:
        sqrt_cov = math.sqrt(max(1.0 - mean_norm * mean_norm, 1e-4) / float(d)) * torch.eye(d, dtype=torch.float64)

    eff_w = {c: math.sqrt(max(float(counts.get(c, 1)), 1.0)) for c in obs}
    tot_eff = max(sum(eff_w.values()), 1.0)
    target_m = min(max(sum(max(int(counts.get(c, 1)), 1) for c in obs), 48 * k_cls), 960)
    m_per = {c: max(n_folds, int(round(target_m * eff_w[c] / tot_eff))) for c in obs}
    m_extra = max(n_folds, int(round(float(target_m) / float(k_cls))))
    oof_scores, oof_y, obs_rng = [], [], list(range(k_cls))
    for _ in range(n_folds):
        mu_fold = [
            centroids[c].to(dtype=torch.float64, device="cpu")
            + (torch.randn(d, dtype=torch.float64, generator=g) @ sqrt_cov.T) / math.sqrt(max(float(counts.get(c, 10)) * float(n_folds - 1) / float(n_folds), 1.0))
            for c in obs
        ] + [ec.to(dtype=torch.float64, device="cpu") for ec in extra]
        mu_f = torch.stack(mu_fold, dim=0)
        if partial_cov_mode not in ("raw_oas", "spectral_floor_noeq"):
            mu_f = _equalize_mahalanobis_centroids(mu_f, prec, obs_rng)
        w_f = mu_f @ prec
        b_f = -0.5 * (mu_f * w_f).sum(dim=-1)
        xs_f, ys_f = [], []
        for idx_c, c in enumerate(obs):
            mc, mu_c = max(1, m_per[c] // n_folds), centroids[c].to(dtype=torch.float64, device="cpu")
            u_c = _dir(mu_c)
            z = torch.randn(mc, d, dtype=torch.float64, generator=g) @ sqrt_cov.T
            z = z - (z @ u_c).unsqueeze(-1) * u_c.unsqueeze(0)
            xs_f.append(l2_normalize((mu_c.unsqueeze(0) + z).float()).to(torch.float64))
            ys_f.append(torch.full((mc,), idx_c, dtype=torch.long))
        for idx_e, ec in enumerate(extra):
            me, ec64 = max(1, m_extra // n_folds), ec.to(dtype=torch.float64, device="cpu")
            true_ec = _scale_to_norm(ec64 + torch.randn(d, dtype=torch.float64, generator=g) * float(trans_std), mean_norm) if trans_std > 0.0 else ec64
            u_e = _dir(true_ec)
            z = torch.randn(me, d, dtype=torch.float64, generator=g) @ sqrt_cov.T
            z = z - (z @ u_e).unsqueeze(-1) * u_e.unsqueeze(0)
            xs_f.append(l2_normalize((true_ec.unsqueeze(0) + z).float()).to(torch.float64))
            ys_f.append(torch.full((me,), k_cls + idx_e, dtype=torch.long))
        oof_scores.append(torch.cat(xs_f, dim=0) @ w_f.T + b_f.unsqueeze(0))
        oof_y.append(torch.cat(ys_f, dim=0))
    return _fit_oof_tau(torch.cat(oof_scores, dim=0), torch.cat(oof_y, dim=0), k_tot, balanced=False)


def _dir(vec: torch.Tensor) -> torch.Tensor:
    return vec / vec.norm().clamp_min(1e-12)


def _cone_aperture_scale(src: torch.Tensor, dst: torch.Tensor) -> float:
    """Estimate centered cone-aperture scale ratio sigma_dst / sigma_src for Sim(d) transport."""
    if src.shape[0] < 2 or dst.shape[0] < 2:
        return 1.0
    s64, d64 = src.to(dtype=torch.float64, device="cpu"), dst.to(dtype=torch.float64, device="cpu")
    sn, dn = float((s64 - s64.mean(dim=0, keepdim=True)).norm().item()), float((d64 - d64.mean(dim=0, keepdim=True)).norm().item())
    return min(max(dn / sn, 0.1), 2.5) if (sn >= 1e-8 and dn >= 1e-8) else 1.0


def _estimate_conjugate_weights(
    obs: list[int], centroids_m: dict[int, torch.Tensor], p_all: torch.Tensor, other_centroids: dict[int, torch.Tensor],
    cross_map: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, anchor_weight: float = 1.0,
) -> dict[str, float]:
    """Estimate unbiased LOO cone-aperture vMF sensor reliability weights (w_P, w_CM) and sigma^2_trans."""
    if not obs:
        return {"w_p": 1.0, "w_cm": 0.0, "r_p_eff": 0.0, "r_cm_eff": 0.0, "base_cos": 0.0, "sigma2_trans": 1e-4, "cone_scale_p": 1.0, "cone_scale_cm": 1.0}
    d = int(p_all.shape[-1])
    mean_norm = sum(float(centroids_m[c].norm().item()) for c in obs) / float(len(obs))
    obs_mat = torch.stack([centroids_m[c].to(dtype=torch.float64, device="cpu") for c in obs], dim=0)
    p_obs = torch.stack([p_all[c].to(dtype=torch.float64, device="cpu") for c in obs], dim=0)
    obs_dirs = torch.stack([_dir(centroids_m[c]) for c in obs], dim=0)
    base_cos = float(((obs_dirs @ obs_dirs.T).sum().item() - len(obs)) / float(len(obs) * (len(obs) - 1))) if len(obs) >= 2 else 0.0
    gam_p, cos_p_list = _cone_aperture_scale(p_obs, obs_mat), []
    for cj in obs:
        mu_cj = centroids_m[cj].to(dtype=torch.float64, device="cpu")
        if len(obs) >= 3:
            sub = [c for c in obs if c != cj]
            ps, ms = torch.stack([p_all[c] for c in sub], dim=0), torch.stack([centroids_m[c] for c in sub], dim=0)
            rv, mb_l = _procrustes_apply_centered(ps, ms, p_all[cj], anchor_weight=max(anchor_weight, 1.0))
            pred_d = _cone_aperture_scale(ps, ms) * rv
            cos_p_list.append(float((_dir(pred_d) @ _dir(mu_cj - mb_l)).item()))
        elif len(obs) == 2:
            oc = obs[1] if cj == obs[0] else obs[0]
            fac1 = _polar_low_rank(p_all[oc].unsqueeze(0), centroids_m[oc].unsqueeze(0), max(anchor_weight, 1.0))
            v_p = p_all[cj].to(dtype=torch.float64, device="cpu")
            pred_d = _dir(v_p + fac1[0] @ (fac1[1] @ (fac1[0].T @ v_p))) if fac1 is not None else _dir(_svd_polar(max(anchor_weight, 1.0) * torch.eye(d, dtype=torch.float64) + torch.outer(centroids_m[oc], p_all[oc])) @ v_p)
            cos_p_list.append(float(((pred_d @ _dir(mu_cj)).item() - base_cos) / max(1.0 - base_cos, 1e-4)))
        else:
            cos_p_list.append(0.0)
    r_p_eff = min(max(sum(cos_p_list) / float(len(cos_p_list)), 0.0), 0.995)
    w_p = max(r_p_eff / (1.0 - r_p_eff * r_p_eff), 1e-2)

    co_obs = [c for c in obs if c in other_centroids]
    w_cm, r_cm_eff, gam_cm = 0.0, 0.0, 1.0
    if cross_map is not None and co_obs:
        rot_cm, src_m, dst_m = cross_map
        oc_mat = torch.stack([other_centroids[c].to(dtype=torch.float64, device="cpu") for c in co_obs], dim=0)
        mc_mat = torch.stack([centroids_m[c].to(dtype=torch.float64, device="cpu") for c in co_obs], dim=0)
        gam_cm = _cone_aperture_scale(oc_mat, mc_mat)
        cos_cm_list: list[float] = []
        for cj in co_obs:
            mu_cj = centroids_m[cj].to(dtype=torch.float64, device="cpu")
            if len(co_obs) >= 3:
                sub = [c for c in co_obs if c != cj]
                os_s, ms_s = torch.stack([other_centroids[c] for c in sub], dim=0), torch.stack([centroids_m[c] for c in sub], dim=0)
                rv_cm, dl = _procrustes_apply_centered(os_s, ms_s, other_centroids[cj], anchor_weight=max(anchor_weight, 1.0))
                pred_cm_d = _cone_aperture_scale(os_s, ms_s) * rv_cm
                cos_cm_list.append(float((_dir(pred_cm_d) @ _dir(mu_cj - dl)).item()))
            elif len(co_obs) == 2:
                c_map = _scale_to_norm(dst_m + gam_cm * (rot_cm @ (other_centroids[cj] - src_m)), mean_norm)
                cos_cm_list.append(float(((_dir(c_map) @ _dir(mu_cj)).item() - base_cos) / max(1.0 - base_cos, 1e-4)))
            else:
                cos_cm_list.append(0.0)
        r_cm_eff = min(max(sum(cos_cm_list) / float(len(cos_cm_list)), 0.0), 0.995)
        w_cm = max(r_cm_eff / (1.0 - r_cm_eff * r_cm_eff), 1e-2)

    rp_f, pb_f, mb_f = _identity_anchored_procrustes(p_obs, obs_mat, anchor_weight=max(anchor_weight, 1.0))
    sq_errs: list[float] = []
    for cj in obs:
        cp = _dir(mb_f + gam_p * (rp_f @ (p_all[cj] - pb_f)))
        if cross_map is not None and cj in other_centroids:
            ccm = _dir(cross_map[2] + gam_cm * (cross_map[0] @ (other_centroids[cj] - cross_map[1])))
            comb = _scale_to_norm(w_p * cp + w_cm * ccm, mean_norm)
        else:
            comb = _scale_to_norm(cp, mean_norm)
        sq_errs.append(float((centroids_m[cj] - comb).square().sum().item()) / float(d))
    sigma2_trans = max(sum(sq_errs) / float(len(sq_errs)), 1e-6)
    return {
        "w_p": float(w_p), "w_cm": float(w_cm), "r_p_eff": float(r_p_eff), "r_cm_eff": float(r_cm_eff),
        "base_cos": float(base_cos), "sigma2_trans": float(sigma2_trans), "cone_scale_p": float(gam_p), "cone_scale_cm": float(gam_cm),
    }
