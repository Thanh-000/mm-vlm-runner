import numpy as np

from mnarm.eval.h0_diagnostic import (
    anchor_report,
    center,
    cross_kernel,
    gauge_dim,
    kernel_eps,
    procrustes,
    procrustes_value,
    report,
    rho_rot_insample,
)


def rand_orth(d, rng):
    q, r = np.linalg.qr(rng.normal(size=(d, d)))
    return q * np.sign(np.diag(r))


def frac_power(q, lam):
    w, v = np.linalg.eig(q)
    return np.real(v @ np.diag(np.exp(1j * np.angle(w) * lam)) @ np.linalg.inv(v))


def setup():
    rng = np.random.default_rng(1)
    n, d = 600, 32
    scale = np.linspace(2.0, 0.3, d)
    return rng, n, d, scale, center(rng.normal(size=(n, d)) * scale)


def test_procrustes_closed_form_matches_minimiser():
    rng, n, d, _, f0 = setup()
    f = f0 @ rand_orth(d, rng) + 0.1 * rng.normal(size=(n, d))
    r = procrustes(f, f0)
    assert np.isclose(((f @ r - f0) ** 2).sum(), procrustes_value(f, f0))


def test_small_noise_has_low_rotation_share():
    rng, n, d, _, f0 = setup()
    fi = f0 + 0.05 * rng.normal(size=(n, d))
    assert rho_rot_insample(f0, fi) < 0.1


def test_rotation_share_is_monotone_and_null_is_flat():
    rng, n, d, scale, f0 = setup()
    q = rand_orth(d, rng)
    noise = rng.normal(size=(n, d)) * scale * 0.5
    rows = []
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        ql = np.eye(d) if lam == 0 else q if lam == 1 else frac_power(q, lam)
        fm = f0 @ ql + 0.3 * (1 - lam) * noise
        r = report(f0, fm)
        rows.append((r["rho_heldout"], r["null_shuffled"]))
    assert rows[-1][0] > 0.95 and rows[0][0] < 0.2
    assert all(rows[i][0] <= rows[i + 1][0] + 0.05 for i in range(len(rows) - 1))
    assert all(x[1] < 0.15 for x in rows)


def test_small_sample_inflates_in_sample_rho():
    rng, *_ = setup()
    r = report(rng.normal(size=(40, 32)), rng.normal(size=(40, 32)))
    assert r["rho_in"] > r["rho_heldout"] + 0.2


def test_common_rotation_is_invisible_per_tower_rotation_is_not():
    rng, _, d, _, f0 = setup()
    ft = center(rng.normal(size=(20, d)))
    k = cross_kernel(f0, ft)
    q1, q2 = rand_orth(d, rng), rand_orth(d, rng)
    assert kernel_eps(cross_kernel(f0 @ q1, ft @ q1), k) < 1e-8
    assert kernel_eps(cross_kernel(f0 @ q1, ft @ q2), k) > 1.0
    rr = procrustes(f0 @ q1, f0)
    assert kernel_eps(cross_kernel(f0 @ q1 @ rr, ft), k) < 1e-8


def test_low_rank_anchors_leave_larger_gauge():
    rng, _, d, _, _ = setup()
    k = 16
    low = center(rng.normal(size=(300, 5)) @ rng.normal(size=(5, d)) + 1e-3 * rng.normal(size=(300, d)))
    full = center(rng.normal(size=(300, d)))
    a1, a2 = anchor_report(low, k), anchor_report(full, k)
    assert a1["cond_k"] > 100 * a2["cond_k"]
    assert gauge_dim(k, a1["eff_rank"]) > gauge_dim(k, a2["eff_rank"])
