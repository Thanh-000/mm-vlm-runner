"""Verbatim official Analytic PTM-CIL baselines: RanPAC (NeurIPS'23) and FeCAM (NeurIPS'23)."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from mnarm.core.determinism import hw_bf16_supported
from mnarm.methods.iterative_merging import _gpu_svd_allowed


def _solve_linear_spd(mat: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    dev = torch.device("cuda") if _gpu_svd_allowed() else torch.device("cpu")
    return torch.linalg.solve(mat.to(dev), rhs.to(dev)).to(dtype=mat.dtype, device="cpu")


class RanPACTower:
    """Verbatim RanPAC (RanPAC/RanPAC RanPAC.py & inc_net.py) on one modality tower."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        m_dim: int = 10000,
        seed: int = 11,
        use_input_norm: bool = True,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.num_classes = int(num_classes)
        self.m_dim = int(m_dim)
        self.seed = int(seed)
        self.use_input_norm = bool(use_input_norm)
        self.feat_dim = self.m_dim if self.m_dim > 0 else self.embed_dim
        if self.m_dim > 0:
            gen = torch.Generator().manual_seed(self.seed)
            self.w_rand: torch.Tensor | None = torch.randn((self.embed_dim, self.m_dim), dtype=torch.float64, generator=gen)
        else:
            self.w_rand = None
        self.gram = torch.zeros((self.feat_dim, self.feat_dim), dtype=torch.float64)
        self.rhs = torch.zeros((self.feat_dim, self.num_classes), dtype=torch.float64)
        self.n_samples = 0
        self.stage_calls = 0
        self.best_ridge = 100.0
        self.weights: torch.Tensor | None = None
        self._last_h: torch.Tensor | None = None
        self._last_y: torch.Tensor | None = None
        self._dirty = False

    def _project(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats.detach().float().cpu()
        if self.use_input_norm:
            x = F.normalize(x, p=2, dim=-1)
        x64 = x.to(torch.float64)
        return F.relu(x64 @ self.w_rand) if self.w_rand is not None else x64

    def optimise_ridge_parameter(self, features: torch.Tensor, y_oh: torch.Tensor) -> float:
        """Verbatim RanPAC.py:optimise_ridge_parameter (80/20 MSE split over 10**[-8..8])."""
        n_rows = int(features.shape[0])
        num_tr = int(n_rows * 0.8)
        if num_tr < 1 or num_tr >= n_rows:
            return 100.0
        gen = torch.Generator().manual_seed(self.seed + 997 * self.stage_calls + 13)
        perm = torch.randperm(n_rows, generator=gen)
        x_tr, y_tr = features[perm[:num_tr]], y_oh[perm[:num_tr]]
        x_val, y_val = features[perm[num_tr:]], y_oh[perm[num_tr:]]
        ridges = [10.0 ** p for p in range(-8, 9)]
        best_r, best_mse = ridges[0], float("inf")
        if num_tr < self.feat_dim:
            k_tr = x_tr @ x_tr.T
            k_val = x_val @ x_tr.T
            eye_n = torch.eye(num_tr, dtype=torch.float64)
            for ridge in ridges:
                dual = torch.linalg.solve(k_tr + float(ridge) * eye_n, y_tr)
                mse = float(F.mse_loss(k_val @ dual, y_val).item())
                if mse < best_mse:
                    best_mse, best_r = mse, float(ridge)
        else:
            g_val = x_tr.T @ x_tr
            q_val = x_tr.T @ y_tr
            eye_m = torch.eye(self.feat_dim, dtype=torch.float64)
            for ridge in ridges:
                wo_t = _solve_linear_spd(g_val + float(ridge) * eye_m, q_val)
                mse = float(F.mse_loss(x_val @ wo_t, y_val).item())
                if mse < best_mse:
                    best_mse, best_r = mse, float(ridge)
        return best_r

    def update(self, feats: torch.Tensor | None, labels: torch.Tensor | None) -> None:
        if feats is None or labels is None or feats.shape[0] == 0:
            return
        h = self._project(feats)
        y_oh = F.one_hot(labels.detach().cpu().long(), num_classes=self.num_classes).to(torch.float64)
        self.gram += h.T @ h
        self.rhs += h.T @ y_oh
        self.n_samples += int(h.shape[0])
        self.stage_calls += 1
        self._last_h, self._last_y = h, y_oh
        self._dirty = True

    def _ensure_solved(self) -> None:
        if not self._dirty or self.n_samples <= 0:
            return
        if self._last_h is not None and self._last_y is not None:
            self.best_ridge = self.optimise_ridge_parameter(self._last_h, self._last_y)
        eye = torch.eye(self.feat_dim, dtype=torch.float64)
        self.weights = _solve_linear_spd(self.gram + float(self.best_ridge) * eye, self.rhs).T.float()
        self._last_h = self._last_y = None
        self._dirty = False

    def predict(self, feats: torch.Tensor, seen_classes: list[int]) -> torch.Tensor:
        self._ensure_solved()
        if self.weights is None:
            return torch.zeros((int(feats.shape[0]), len(seen_classes)), dtype=torch.float32)
        h = self._project(feats).float()
        w_seen = self.weights[[int(c) for c in seen_classes], :]
        return h @ w_seen.T


class MultimodalRanPACClassifier:
    """Dual-tower wrapper running verbatim per-tower RanPAC on observed modality streams."""

    def __init__(self, embed_dim: int, num_classes: int, m_dim: int = 10000, seed: int = 11, use_input_norm: bool = True) -> None:
        self.towers = {
            "text": RanPACTower(embed_dim, num_classes, m_dim=m_dim, seed=int(seed) + 101, use_input_norm=use_input_norm),
            "image": RanPACTower(embed_dim, num_classes, m_dim=m_dim, seed=int(seed) + 202, use_input_norm=use_input_norm),
        }

    def update_stage(
        self,
        u_t: torch.Tensor | None,
        y_t: torch.Tensor | None,
        u_i: torch.Tensor | None,
        y_i: torch.Tensor | None,
    ) -> None:
        self.towers["text"].update(u_t, y_t)
        self.towers["image"].update(u_i, y_i)

    def predict_views(self, u_t: torch.Tensor, u_i: torch.Tensor, seen_classes: list[int]) -> dict[str, torch.Tensor]:
        zt = self.towers["text"].predict(u_t, seen_classes)
        zi = self.towers["image"].predict(u_i, seen_classes)
        return {"text": zt, "image": zi, "paired": 0.5 * (zt + zi)}

    def predict_batch(self, u_t: torch.Tensor | None, u_i: torch.Tensor | None, mask: tuple[str, ...], seen_classes: list[int]) -> torch.Tensor:
        parts = []
        if "text" in mask and u_t is not None:
            parts.append(self.towers["text"].predict(u_t, seen_classes))
        if "image" in mask and u_i is not None:
            parts.append(self.towers["image"].predict(u_i, seen_classes))
        if not parts:
            n = int(u_t.shape[0]) if u_t is not None else int(u_i.shape[0])  # type: ignore[union-attr]
            return torch.zeros((n, len(seen_classes)), dtype=torch.float32)
        return torch.stack(parts, dim=0).mean(dim=0)


def fecam_shrink_cov(cov: torch.Tensor, alpha1: float = 1.0, alpha2: float = 0.0) -> torch.Tensor:
    """Verbatim dipamgoswami/FeCAM shrink_cov (models/base.py:160-169 & FeCAM_vit_cifar100.py:31-39)."""
    cov64 = cov.to(dtype=torch.float64, device="cpu")
    diag_mean = torch.diagonal(cov64).mean()
    off_diag = cov64.clone()
    off_diag.fill_diagonal_(0.0)
    mask = off_diag != 0.0
    off_diag_mean = (off_diag * mask).sum() / mask.sum().clamp_min(1.0)
    iden = torch.eye(int(cov64.shape[0]), dtype=torch.float64)
    return cov64 + float(alpha1) * diag_mean * iden + float(alpha2) * off_diag_mean * (1.0 - iden)


def fecam_normalize_cov(cov: torch.Tensor) -> torch.Tensor:
    """Verbatim dipamgoswami/FeCAM normalize_cov correlation matrix normalization."""
    cov64 = cov.to(dtype=torch.float64, device="cpu")
    sd = torch.sqrt(torch.diagonal(cov64).clamp_min(1e-12))
    return cov64 / (sd.unsqueeze(1) @ sd.unsqueeze(0))


class FeCAMTower:
    """Verbatim FeCAM (dipamgoswami/FeCAM) non-exemplar per-class shrunk Mahalanobis classifier."""

    def __init__(self, embed_dim: int, alpha1: float = 1.0, alpha2: float = 0.0, shrink: bool = True, norm_cov: bool = True) -> None:
        self.embed_dim = int(embed_dim)
        self.alpha1, self.alpha2 = float(alpha1), float(alpha2)
        self.shrink, self.norm_cov = bool(shrink), bool(norm_cov)
        self.counts: dict[int, int] = {}
        self.sums: dict[int, torch.Tensor] = {}
        self.outers: dict[int, torch.Tensor] = {}
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def update(self, feats: torch.Tensor | None, labels: torch.Tensor | None) -> None:
        if feats is None or labels is None or feats.shape[0] == 0:
            return
        u = F.normalize(feats.detach().float().cpu(), p=2, dim=-1).to(torch.float64)
        y = labels.detach().cpu().long()
        for cls in sorted({int(v) for v in y.tolist()}):
            xc = u[y == cls]
            nc = int(xc.shape[0])
            sc = xc.sum(dim=0)
            oc = xc.T @ xc
            if cls in self.counts:
                self.counts[cls] += nc
                self.sums[cls] = self.sums[cls] + sc
                self.outers[cls] = self.outers[cls] + oc
            else:
                self.counts[cls] = nc
                self.sums[cls] = sc
                self.outers[cls] = oc
            self._cache.pop(cls, None)

    def _class_params(self, cls: int) -> tuple[torch.Tensor, torch.Tensor]:
        if cls in self._cache:
            return self._cache[cls]
        nc = self.counts[cls]
        mu = self.sums[cls] / float(nc)
        if nc <= 1:
            cov = torch.eye(self.embed_dim, dtype=torch.float64)
        else:
            cov = (self.outers[cls] - float(nc) * torch.outer(mu, mu)) / float(nc - 1)
        if self.shrink:
            cov = fecam_shrink_cov(cov, alpha1=self.alpha1, alpha2=self.alpha2)
        if self.norm_cov:
            cov = fecam_normalize_cov(cov)
        dev = torch.device("cuda") if _gpu_svd_allowed() else torch.device("cpu")
        inv_cov = torch.linalg.pinv(cov.to(dev), hermitian=True).to(dtype=torch.float64, device="cpu")
        mu_dir = F.normalize(mu.unsqueeze(0), p=2, dim=-1).squeeze(0)
        self._cache[cls] = (mu_dir, inv_cov)
        return mu_dir, inv_cov

    def predict(self, feats: torch.Tensor, seen_classes: list[int], uninit_fill: float = -1e9) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (-mahalanobis_dist [N, C], initialized_mask [C])."""
        u = F.normalize(feats.detach().float().cpu(), p=2, dim=-1).to(torch.float64)
        n = int(u.shape[0])
        cols: list[torch.Tensor] = []
        init_mask: list[bool] = []
        for c in seen_classes:
            ci = int(c)
            if ci not in self.counts:
                cols.append(torch.full((n,), float(uninit_fill), dtype=torch.float32))
                init_mask.append(False)
            else:
                mu_dir, inv_cov = self._class_params(ci)
                diff = u - mu_dir.unsqueeze(0)
                maha = ((diff @ inv_cov) * diff).sum(dim=-1)
                cols.append((-maha).float())
                init_mask.append(True)
        return torch.stack(cols, dim=1), torch.tensor(init_mask, dtype=torch.bool)


class MultimodalFeCAMClassifier:
    """Dual-tower wrapper running verbatim FeCAM per modality with initialized-tower pairing."""

    def __init__(self, embed_dim: int, alpha1: float = 1.0, alpha2: float = 0.0, shrink: bool = True, norm_cov: bool = True) -> None:
        self.towers = {
            "text": FeCAMTower(embed_dim, alpha1=alpha1, alpha2=alpha2, shrink=shrink, norm_cov=norm_cov),
            "image": FeCAMTower(embed_dim, alpha1=alpha1, alpha2=alpha2, shrink=shrink, norm_cov=norm_cov),
        }

    def update_stage(
        self,
        u_t: torch.Tensor | None,
        y_t: torch.Tensor | None,
        u_i: torch.Tensor | None,
        y_i: torch.Tensor | None,
    ) -> None:
        self.towers["text"].update(u_t, y_t)
        self.towers["image"].update(u_i, y_i)

    def predict_views(self, u_t: torch.Tensor, u_i: torch.Tensor, seen_classes: list[int]) -> dict[str, torch.Tensor]:
        zt, mt = self.towers["text"].predict(u_t, seen_classes)
        zi, mi = self.towers["image"].predict(u_i, seen_classes)
        paired = torch.empty_like(zt)
        for j in range(len(seen_classes)):
            if bool(mt[j]) and bool(mi[j]):
                paired[:, j] = 0.5 * (zt[:, j] + zi[:, j])
            elif bool(mt[j]):
                paired[:, j] = zt[:, j]
            elif bool(mi[j]):
                paired[:, j] = zi[:, j]
            else:
                paired[:, j] = -1e9
        return {"text": zt, "image": zi, "paired": paired}

    def predict_batch(self, u_t: torch.Tensor | None, u_i: torch.Tensor | None, mask: tuple[str, ...], seen_classes: list[int]) -> torch.Tensor:
        has_t = "text" in mask and u_t is not None
        has_i = "image" in mask and u_i is not None
        if has_t and has_i:
            return self.predict_views(u_t, u_i, seen_classes)["paired"]  # type: ignore[arg-type]
        if has_t:
            return self.towers["text"].predict(u_t, seen_classes)[0]  # type: ignore[arg-type]
        if has_i:
            return self.towers["image"].predict(u_i, seen_classes)[0]  # type: ignore[arg-type]
        return torch.zeros((0, len(seen_classes)), dtype=torch.float32)


def analytic_model_cal_biases(
    model: Any,
    seen: list[int],
    cal_recs: list[dict[str, Any]],
    vlm: Any,
    store: Any,
    eval_bs: int,
    use_amp: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Fit masked calibration biases for frozen-feature analytic baselines (RanPAC/FeCAM)."""
    from mnarm.methods.logit_controls import fit_cal_bias, fit_unlabeled_center

    if not cal_recs:
        return {}, {}
    vlm.restore_base_weights()
    vlm.zero_lora()
    vlm.clip.eval()
    amp_on = bool(use_amp and vlm.device == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
    cal_sc_p: dict[str, list[torch.Tensor]] = {"text": [], "image": [], "paired": []}
    cal_lb_p: dict[str, list[torch.Tensor]] = {"text": [], "image": [], "paired": []}
    with torch.inference_mode():
        for views, batch in store.iter_batches(cal_recs, batch_size=eval_bs, shuffle=False):
            dev_inp = {k: v.to(vlm.device, non_blocking=True) for k, v in batch.items() if k not in ("label", "sample_id")}
            lbl = batch["label"].clone()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                ut = vlm.encode_text(dev_inp).float().cpu() if "text" in views else None
                ui = vlm.encode_image(dev_inp).float().cpu() if "image" in views else None
            if ut is not None:
                cal_sc_p["text"].append(model.predict_batch(ut, None, ("text",), seen)); cal_lb_p["text"].append(lbl)
            if ui is not None:
                cal_sc_p["image"].append(model.predict_batch(None, ui, ("image",), seen)); cal_lb_p["image"].append(lbl)
            if ut is not None or ui is not None:
                cal_sc_p["paired"].append(model.predict_batch(ut, ui, views, seen)); cal_lb_p["paired"].append(lbl)
    if not cal_sc_p["paired"]:
        return {}, {}
    cal_sc = {vw: torch.cat(ps, dim=0) for vw, ps in cal_sc_p.items() if ps}
    cal_lb = {vw: torch.cat(ls, dim=0) for vw, ls in cal_lb_p.items() if ls}
    return (
        {vw: fit_unlabeled_center(cal_sc[vw])["bias"] for vw in cal_sc},
        {vw: fit_cal_bias(cal_sc[vw], cal_lb[vw], seen)["bias"] for vw in cal_sc},
    )
