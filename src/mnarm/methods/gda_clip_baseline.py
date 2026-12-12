"""Verbatim GDA-CLIP (Wang et al., ICLR 2024, mrflogs/ICLR24) streaming baseline for multimodal VLMs."""

from __future__ import annotations

import math
from typing import Any

import torch

from mnarm.eval.metrics import eval_classification_metrics
from mnarm.methods.spherical_stats import _shrink_sample_cov

VALID_COV_MODES = ("ks_verbatim", "oas_norm")
VALID_MISSING_MODES = ("zero_gda", "prompt_proxy")
AUTHOR_ALPHA_GRID = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)


def _unit64(x: torch.Tensor) -> torch.Tensor:
    xf = x.detach().cpu().to(torch.float64)
    return xf / xf.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class GDACLIPTower:
    """Exemplar-free streaming GDA-CLIP tower matching mrflogs/ICLR24/main_few_shots.py."""

    def __init__(
        self,
        embed_dim: int,
        cov_mode: str = "ks_verbatim",
        missing_class_mode: str = "zero_gda",
        zs_scale: float = 100.0,
        alpha: float = 1.0,
    ) -> None:
        if cov_mode not in VALID_COV_MODES:
            raise ValueError(f"Unsupported cov_mode={cov_mode!r}")
        if missing_class_mode not in VALID_MISSING_MODES:
            raise ValueError(f"Unsupported missing_class_mode={missing_class_mode!r}")
        self.embed_dim = int(embed_dim)
        self.cov_mode = cov_mode
        self.missing_class_mode = missing_class_mode
        self.zs_scale = float(zs_scale)
        self.alpha = float(alpha)
        self.counts: dict[int, int] = {}
        self.centroids: dict[int, torch.Tensor] = {}
        self.scatter: torch.Tensor | None = None
        self.total_samples = 0
        self._prec_cache: torch.Tensor | None = None

    def update(self, feats: torch.Tensor | None, labels: torch.Tensor | None) -> None:
        """Accumulate exact Chan-Golub-LeVeque class means and pooled within-class scatter."""
        if feats is None or labels is None or feats.shape[0] == 0:
            return
        u = _unit64(feats)
        y = labels.detach().cpu().long()
        d = int(u.shape[-1])
        if self.scatter is None:
            self.scatter = torch.zeros((d, d), dtype=torch.float64)
        for c in sorted({int(v) for v in y.tolist()}):
            uc = u[y == c]
            n_new = int(uc.shape[0])
            mu_new = uc.mean(dim=0)
            rc = uc - mu_new.unsqueeze(0)
            self.scatter += rc.T @ rc
            n_old = self.counts.get(c, 0)
            if n_old > 0:
                mu_old = self.centroids[c]
                delta = mu_new - mu_old
                n_tot = n_old + n_new
                self.centroids[c] = (n_old * mu_old + n_new * mu_new) / float(n_tot)
                self.scatter += (float(n_old * n_new) / float(n_tot)) * torch.outer(delta, delta)
                self.counts[c] = n_tot
            else:
                self.centroids[c] = mu_new
                self.counts[c] = n_new
            self.total_samples += n_new
        self._prec_cache = None

    def precision_matrix(self) -> torch.Tensor:
        """Compute Kubokawa-Srivastava (verbatim main_few_shots.py:53) or OAS precision."""
        if self._prec_cache is not None:
            return self._prec_cache
        d = self.embed_dim
        eye = torch.eye(d, dtype=torch.float64)
        if self.scatter is None or self.total_samples <= 1 or not self.centroids:
            self._prec_cache = eye
            return eye
        n_m = self.total_samples
        if self.cov_mode == "ks_verbatim":
            # Exact match to main_few_shots.py:53:
            # center_vecs.T.cov() == M / (N - 1), so (N - 1) * cov == M and cov.trace() == Tr(M) / (N - 1).
            tr_cov = max(float(torch.trace(self.scatter).item()) / float(max(n_m - 1, 1)), 1e-8)
            mat = self.scatter + tr_cov * eye
            prec = float(d) * torch.linalg.pinv(mat)
        else:
            dof = max(n_m - len(self.centroids), 1)
            sample_cov = self.scatter / float(dof)
            _, prec, _ = _shrink_sample_cov(sample_cov, n_samples=n_m, dim=d, shrinkage=None)
        self._prec_cache = prec
        return prec

    def gda_weights_and_biases(
        self, protos_full: torch.Tensor, seen_classes: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-class GDA linear weights W (K, d) and biases b (K,) for seen_classes."""
        k = len(seen_classes)
        d = self.embed_dim
        p_norm = _unit64(protos_full)
        prec = self.precision_matrix()
        log_prior = -math.log(float(max(k, 1)))
        w_rows: list[torch.Tensor] = []
        b_vals: list[float] = []
        for c in seen_classes:
            ci = int(c)
            if ci in self.centroids:
                mu = self.centroids[ci]
                w_c = prec @ mu
                b_c = log_prior - 0.5 * float((mu * w_c).sum().item())
            elif self.missing_class_mode == "prompt_proxy":
                mu = p_norm[ci]
                w_c = prec @ mu
                b_c = log_prior - 0.5 * float((mu * w_c).sum().item())
            else:
                w_c = torch.zeros(d, dtype=torch.float64)
                b_c = 0.0
            w_rows.append(w_c)
            b_vals.append(b_c)
        return torch.stack(w_rows, dim=0), torch.tensor(b_vals, dtype=torch.float64)

    def score(
        self,
        feats: torch.Tensor,
        protos_full: torch.Tensor,
        seen_classes: list[int],
        alpha: float | None = None,
    ) -> torch.Tensor:
        """Compute logit = zs_scale * (u @ P^T) + alpha * (u @ W^T + b)."""
        u = _unit64(feats)
        p_seen = _unit64(protos_full)[seen_classes]
        zs_logits = self.zs_scale * (u @ p_seen.T)
        w_mat, b_vec = self.gda_weights_and_biases(protos_full, seen_classes)
        gda_logits = u @ w_mat.T + b_vec.unsqueeze(0)
        eff_a = self.alpha if alpha is None else float(alpha)
        return (zs_logits + eff_a * gda_logits).float()


class MultimodalGDACLIPClassifier:
    """Two-tower multimodal adaptation of verbatim GDA-CLIP (Wang et al., ICLR 2024)."""

    def __init__(
        self,
        embed_dim: int,
        cov_mode: str = "ks_verbatim",
        missing_class_mode: str = "zero_gda",
        zs_scale: float = 100.0,
        alpha: float = 1.0,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.cov_mode = cov_mode
        self.missing_class_mode = missing_class_mode
        self.zs_scale = float(zs_scale)
        self.towers = {
            tw: GDACLIPTower(embed_dim, cov_mode=cov_mode, missing_class_mode=missing_class_mode, zs_scale=zs_scale, alpha=alpha)
            for tw in ("text", "image")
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

    def fit_alpha_on_cal(
        self,
        cal_t: torch.Tensor | None,
        cal_y_t: torch.Tensor | None,
        cal_i: torch.Tensor | None,
        cal_y_i: torch.Tensor | None,
        protos_full: torch.Tensor,
        seen_classes: list[int],
        grid: tuple[float, ...] = AUTHOR_ALPHA_GRID,
        metric: str = "macro_f1",
    ) -> dict[str, float]:
        """Grid-search per-tower alpha on labeled D_cal matching mrflogs/ICLR24/main_few_shots.py:59."""
        best_map: dict[str, float] = {}
        for tw, cx, cy in (("text", cal_t, cal_y_t), ("image", cal_i, cal_y_i)):
            if cx is None or cy is None or cx.shape[0] == 0:
                best_map[tw] = self.towers[tw].alpha
                continue
            best_a, best_s = float(grid[0]), -1.0
            for a_val in grid:
                z = self.towers[tw].score(cx, protos_full, seen_classes, alpha=float(a_val))
                m = eval_classification_metrics(z, cy, seen_classes)
                sc = float(m["accuracy"] if metric == "accuracy" else m["macro_f1"])
                if sc > best_s:
                    best_s, best_a = sc, float(a_val)
            self.towers[tw].alpha = best_a
            best_map[tw] = best_a
        return best_map

    def predict_views(
        self,
        feats_t: torch.Tensor | None,
        feats_i: torch.Tensor | None,
        protos_full: torch.Tensor,
        seen_classes: list[int],
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        if feats_t is not None:
            out["text"] = self.towers["text"].score(feats_t, protos_full, seen_classes)
        if feats_i is not None:
            out["image"] = self.towers["image"].score(feats_i, protos_full, seen_classes)
        if "text" in out and "image" in out:
            out["paired"] = out["text"] + out["image"]
        elif "text" in out:
            out["paired"] = out["text"]
        elif "image" in out:
            out["paired"] = out["image"]
        return out
