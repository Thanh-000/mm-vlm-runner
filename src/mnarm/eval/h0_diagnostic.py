"""H0 diagnostic for PGM: how much of a merged model's feature drift is a rigid rotation?

Conventions: F0, F are (n, d) feature matrices of the SAME n anchors from theta_0 and from a
merged model, for ONE tower. Row convention: rotated features are F @ R, R in O(d).
Nothing here needs labels or training; it only needs cached features.
"""
from __future__ import annotations
import numpy as np


def center(X):
    return X - X.mean(0, keepdims=True)


def pca_project(F0, F, k):
    """Project both onto the top-k principal axes of F0 (as the displacement-geometry paper does)."""
    _, _, Vt = np.linalg.svd(center(F0), full_matrices=False)
    P = Vt[:k].T
    return center(F0) @ P, center(F) @ P


def procrustes(F, G):
    """R = argmin_{R in O(d)} ||F R - G||_F  (rotation/reflection only, no scaling)."""
    U, _, Vt = np.linalg.svd(F.T @ G, full_matrices=False)
    return U @ Vt


def procrustes_value(F, G):
    """Closed form of the minimum: ||F||^2 + ||G||^2 - 2 ||F^T G||_* (nuclear norm)."""
    s = np.linalg.svd(F.T @ G, compute_uv=False)
    return (F ** 2).sum() + (G ** 2).sum() - 2 * s.sum()


def rho_rot_insample(F0, F):
    """Fraction of drift ||F-F0||^2 removed by the best rigid rotation, fit and scored on the same rows.
    In [0,1] by construction (R=I is feasible). Optimistic when n is not >> d."""
    drift = ((F - F0) ** 2).sum()
    return 1.0 - procrustes_value(F, F0) / drift


def rho_rot_heldout(F0, F, seed=0, n_splits=5, shuffle_pairs=False):
    """Fit R on one half of the anchors, score on the other half. Can be negative (rotation hurts).
    shuffle_pairs=True breaks the row pairing in the FIT half only: the null for 'Procrustes can always fit'."""
    rng = np.random.default_rng(seed)
    n = len(F0)
    out = []
    for _ in range(n_splits):
        idx = rng.permutation(n)
        a, b = idx[: n // 2], idx[n // 2:]
        Fa, Ga = F[a], F0[a]
        if shuffle_pairs:
            Ga = Ga[rng.permutation(len(a))]
        R = procrustes(Fa, Ga)
        drift = ((F[b] - F0[b]) ** 2).sum()
        out.append(1.0 - ((F[b] @ R - F0[b]) ** 2).sum() / drift)
    return float(np.mean(out)), float(np.std(out))


def anchor_report(F, k=None):
    """Effective rank and sigma_min of the (centered) anchor matrix. Rotation is identified only if
    effective rank r equals the dimension k used; otherwise a continuous gauge of dim (k-r)(k-r-1)/2 remains."""
    s = np.linalg.svd(center(F), compute_uv=False)
    p = s / s.sum()
    eff = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    k = k or len(s)
    return {"eff_rank": eff, "sigma_min_k": float(s[min(k, len(s)) - 1]), "sigma_max": float(s[0]),
            "cond_k": float(s[0] / s[min(k, len(s)) - 1]), "k": int(k)}


def gauge_dim(k, r):
    """Dimension of the leftover continuous rotation gauge when effective rank r < k."""
    r = min(int(np.floor(r)), k)
    return max(0, (k - r) * (k - r - 1) // 2)


def cross_kernel(F_img, F_txt):
    """K[i, j] = <f(x_i), g(p_j)> on (anchor images x class prompts); features assumed L2-normalised by caller."""
    return F_img @ F_txt.T


def kernel_eps(K, K0, cols=None):
    """Kernel discrepancy eps = ||K - K0||_F, optionally restricted to prompt columns (e.g. zero-support classes)."""
    if cols is not None:
        K, K0 = K[:, cols], K0[:, cols]
    return float(np.linalg.norm(K - K0))


def fold_rotation(W_proj, R):
    """Fold the rotation into the final projection (rows = output features): f' = f R  <=>  W_proj' = W_proj R.
    No new parameters."""
    return W_proj @ R


def report(F0, F, pca_dim=None, seed=0):
    if pca_dim:
        F0, F = pca_project(F0, F, pca_dim)
    else:
        F0, F = center(F0), center(F)
    m, s = rho_rot_heldout(F0, F, seed)
    mn, sn = rho_rot_heldout(F0, F, seed, shuffle_pairs=True)
    return {"rho_in": rho_rot_insample(F0, F), "rho_heldout": m, "rho_heldout_std": s,
            "null_shuffled": mn, "null_std": sn, "anchor": anchor_report(F0, pca_dim)}


if __name__ == "__main__":
    import sys
    z = np.load(sys.argv[1]); k = int(sys.argv[2]) if len(sys.argv) > 2 else None
    names = sorted({key.rsplit("_", 1)[0] for key in z.files if key.endswith("_img")} - {"f0"})
    for name in names:
        for tower in ("img", "txt"):
            if f"{name}_{tower}" in z.files and f"f0_{tower}" in z.files:
                r = report(z[f"f0_{tower}"], z[f"{name}_{tower}"], pca_dim=k)
                a = r["anchor"]
                print(f"{name:12s} {tower}  rho_in={r['rho_in']:.3f}  heldout={r['rho_heldout']:.3f}±{r['rho_heldout_std']:.3f}"
                      f"  null={r['null_shuffled']:.3f}  eff_rank={a['eff_rank']:.1f}/{a['k']}  cond_k={a['cond_k']:.1e}"
                      f"  gauge_dim={gauge_dim(a['k'], a['eff_rank'])}")
