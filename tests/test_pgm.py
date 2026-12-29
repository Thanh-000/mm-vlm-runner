"""Synthetic-data tests for PGM (mnarm.methods.pgm). No real model, no dataset, CPU only."""

from __future__ import annotations

import math

import torch

from mnarm.methods.iterative_merging import _opcm_merge_tower
from mnarm.methods.merging import merge_task_deltas
from mnarm.methods.pgm import make_vlm_eps_fn, pgm_merge, pgm_merge_tower, theta0_kernel
from mnarm.methods.pgm_shared import (
    descriptor_agreement,
    fill_missing_shift,
    gpa_consensus,
    kernel_shift_descriptors,
    procrustes_rotation,
)


def _rand_orth(d: int, g: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def _deltas(n_stage: int = 3, seed: int = 0) -> tuple[list[dict[str, torch.Tensor]], list[str]]:
    g = torch.Generator().manual_seed(seed)
    keys = ["text_model.encoder.layers.0.q", "text_model.encoder.layers.1.v", "vision_model.encoder.layers.0.q", "vision_model.encoder.layers.1.v"]
    shapes = {keys[0]: (24, 24), keys[1]: (24, 16), keys[2]: (20, 20), keys[3]: (16, 24)}
    ds = [{k: 0.05 * torch.randn(*shapes[k], generator=g) for k in keys} for _ in range(n_stage)]
    return ds, keys


def test_pgm_reduces_to_opcm_when_coefficients_are_one():
    ds, keys = _deltas()
    tw = [k for k in keys if k.startswith("text_model")]
    ref = _opcm_merge_tower(ds, tw, 0.5)
    got = pgm_merge_tower(ds, tw, alpha_split=0.5)
    for k in tw:
        assert torch.allclose(ref[k], got[k], atol=1e-5, rtol=1e-4), k
    full = pgm_merge(ds, keys)
    ref_full = merge_task_deltas(ds, "opcm")
    for k in keys:
        assert torch.allclose(ref_full[k], full[k], atol=1e-5, rtol=1e-4), k


def test_merge_task_deltas_pgm_hook_matches_opcm_without_eps():
    ds, keys = _deltas()
    a = merge_task_deltas(ds, "pgm")
    b = merge_task_deltas(ds, "opcm")
    for k in keys:
        assert torch.allclose(a[k], b[k], atol=1e-5, rtol=1e-4)


def test_zero_coefficients_keep_the_first_stage_direction():
    ds, keys = _deltas()
    tw = [k for k in keys if k.startswith("vision_model")]
    calls = []

    def eps_fn(cand):
        calls.append(1)
        ref = ds[0]
        return float(sum(((cand[k] - ref[k]) ** 2).sum() for k in tw).sqrt())

    tr: list = []
    out = pgm_merge_tower(ds, tw, eps_fn=eps_fn, lam=1e-9, group_by="tower", trace=tr)
    assert calls
    assert all(abs(r["alphas"]["vision"]) < 1e-9 for r in tr)
    v_out = torch.cat([out[k].reshape(-1) for k in tw])
    v_0 = torch.cat([ds[0][k].reshape(-1) for k in tw])
    cos = float(v_out @ v_0 / (v_out.norm() * v_0.norm()))
    assert cos > 0.999


def test_large_lambda_restores_opcm_coefficients():
    ds, keys = _deltas()
    tw = [k for k in keys if k.startswith("text_model")]
    ref = pgm_merge_tower(ds, tw)
    tr: list = []
    out = pgm_merge_tower(ds, tw, eps_fn=lambda c: 0.0 * sum(float(v.sum()) for v in c.values()) + 1.0, lam=1e6, trace=tr)
    assert all(a == 1.0 for r in tr for a in r["alphas"].values())
    for k in tw:
        assert torch.allclose(ref[k], out[k], atol=1e-6)


def test_gamma_zero_makes_a_stage_not_contribute():
    ds, keys = _deltas()
    tw = [k for k in keys if k.startswith("text_model")]
    out = pgm_merge_tower(ds, tw, gamma=[1.0, 0.0, 0.0], renorm=False)
    for k in tw:
        assert torch.allclose(out[k], ds[0][k], atol=1e-6)


def test_gpa_recovers_planted_rotations_and_reports_nonrotatable_residual():
    g = torch.Generator().manual_seed(3)
    n, d, m = 300, 16, 4
    base = torch.randn(n, d, generator=g, dtype=torch.float64) * torch.linspace(2.0, 0.5, d, dtype=torch.float64)
    base = base - base.mean(0)
    qs = [_rand_orth(d, g) for _ in range(m)]
    noise = 0.05
    feats = [base @ q + noise * torch.randn(n, d, generator=g, dtype=torch.float64) for q in qs]
    out = gpa_consensus(feats)
    assert math.isnan(out["rho"][0])
    assert all(r > 0.97 for r in out["rho"][1:]), out["rho"]
    rel = float(out["E"][0].norm() / out["G"].norm())
    assert rel < 0.12
    feats2 = [base] + [torch.randn(n, d, generator=g, dtype=torch.float64) * 1.5 for _ in range(2)]
    out2 = gpa_consensus(feats2)
    assert min(out2["rho"][1:]) < 0.6


def test_procrustes_rotation_is_orthogonal_and_optimal():
    g = torch.Generator().manual_seed(5)
    q = _rand_orth(8, g)
    f = torch.randn(100, 8, generator=g, dtype=torch.float64)
    r = procrustes_rotation(f, f @ q)
    assert torch.allclose(r.T @ r, torch.eye(8, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(r, q, atol=1e-8)


def test_fill_missing_shift_recovers_shared_structure_inside_span_only():
    g = torch.Generator().manual_seed(7)
    dim, c = 64, 6
    q = _rand_orth(dim, g)
    d_src = torch.randn(c + 1, dim, generator=g, dtype=torch.float64)
    d_tgt = d_src @ q + 0.02 * torch.randn(c + 1, dim, generator=g, dtype=torch.float64)
    comb = d_src[:c].T @ torch.randn(c, generator=g, dtype=torch.float64)
    out = fill_missing_shift(d_src[:c], d_tgt[:c], comb)
    assert out["coverage"] > 0.999
    assert out["r_loco"] > 0.0
    tgt_true = comb @ q
    assert float(torch.nn.functional.cosine_similarity(out["pred"], tgt_true, dim=0)) > 0.95
    far = torch.randn(dim, generator=g, dtype=torch.float64)
    out_far = fill_missing_shift(d_src[:c], d_tgt[:c], far)
    assert out_far["coverage"] < 0.5
    assert float(out_far["pred"].norm()) < float(far.norm())


def test_fill_missing_shift_gives_no_weight_when_towers_share_nothing():
    g = torch.Generator().manual_seed(8)
    dim, c = 128, 8
    d_src = torch.randn(c, dim, generator=g, dtype=torch.float64)
    d_tgt = torch.randn(c, dim, generator=g, dtype=torch.float64)
    out = fill_missing_shift(d_src, d_tgt, torch.randn(dim, generator=g, dtype=torch.float64))
    assert out["beta"] < 0.35
    assert abs(out["r_loco"]) < 0.4


def test_descriptor_agreement_separates_matched_from_mismatched():
    g = torch.Generator().manual_seed(9)
    base = torch.randn(7, 200, generator=g, dtype=torch.float64)
    a = base + 0.3 * torch.randn(7, 200, generator=g, dtype=torch.float64)
    b = base + 0.3 * torch.randn(7, 200, generator=g, dtype=torch.float64)
    shared = descriptor_agreement(a, b)
    indep = descriptor_agreement(a, torch.randn(7, 200, generator=g, dtype=torch.float64))
    assert shared["gap"] > 0.6 and abs(indep["gap"]) < 0.2
    k0 = torch.randn(200, 7, generator=g, dtype=torch.float64)
    assert kernel_shift_descriptors(k0 + 1.0, k0).shape == (7, 200)


class _MockVLM:
    """Linear 'towers' whose weights are theta0 + delta; enough to exercise the eps_U plumbing."""

    device = "cpu"

    def __init__(self, d_in: int = 12, d_out: int = 8, n_cls: int = 5, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.w0 = {"vision_model.q": torch.randn(d_out, d_in, generator=g), "text_model.q": torch.randn(d_out, d_in, generator=g)}
        self.cur = {k: v.clone() for k, v in self.w0.items()}
        self.prompt_x = torch.randn(n_cls, d_in, generator=g)
        self.restored = 0

    def apply_dense_delta(self, delta):
        self.cur = {k: self.w0[k] + delta[k].float() if k in delta else self.w0[k].clone() for k in self.w0}

    def restore_base_weights(self):
        self.cur = {k: v.clone() for k, v in self.w0.items()}
        self.restored += 1

    def encode_image(self, inputs):
        return inputs["x"] @ self.cur["vision_model.q"].T

    def encode_prompts_current(self, prompts):
        return self.prompt_x[: len(prompts)] @ self.cur["text_model.q"].T


def test_eps_fn_is_zero_at_theta0_grows_with_drift_and_restores_weights():
    vlm = _MockVLM()
    g = torch.Generator().manual_seed(1)
    anchors = [{"x": torch.randn(10, 12, generator=g)}, {"x": torch.randn(6, 12, generator=g)}]
    prompts = [f"p{i}" for i in range(5)]
    k0 = theta0_kernel(vlm, anchors, prompts)
    assert k0.shape == (16, 5)
    eps = make_vlm_eps_fn(vlm, anchors, prompts, k0, unsupported_cols=[3, 4], other_delta={})
    assert eps({"vision_model.q": torch.zeros(8, 12)}) < 1e-6
    small = eps({"vision_model.q": 0.05 * torch.randn(8, 12, generator=g)})
    big = eps({"vision_model.q": 0.5 * torch.randn(8, 12, generator=g)})
    assert 0.0 < small < big
    assert all(torch.equal(vlm.cur[k], vlm.w0[k]) for k in vlm.w0)
    q = _rand_orth(8, g).float()
    dv = q @ vlm.w0["vision_model.q"] - vlm.w0["vision_model.q"]
    dt = q @ vlm.w0["text_model.q"] - vlm.w0["text_model.q"]
    eps_both = make_vlm_eps_fn(vlm, anchors, prompts, k0, [3, 4], other_delta={"text_model.q": dt})
    assert eps_both({"vision_model.q": dv}) < 1e-4
    assert eps_both({"vision_model.q": torch.zeros(8, 12)}) > 0.1


def test_pgm_with_vlm_eps_fn_runs_end_to_end_and_each_step_is_no_worse_than_alpha_one():
    vlm = _MockVLM()
    g = torch.Generator().manual_seed(2)
    anchors = [{"x": torch.randn(20, 12, generator=g)}]
    prompts = [f"p{i}" for i in range(5)]
    k0 = theta0_kernel(vlm, anchors, prompts)
    stages = [{"vision_model.q": 0.2 * torch.randn(8, 12, generator=g), "text_model.q": 0.2 * torch.randn(8, 12, generator=g)} for _ in range(3)]
    eps_v = make_vlm_eps_fn(vlm, anchors, prompts, k0, [3, 4], other_delta={})
    tr: dict = {}
    lam = 0.05
    out = pgm_merge(stages, eps_fn_by_tower={"vision": eps_v}, lam=lam, group_by="tower", trace=tr)
    base = pgm_merge(stages)
    for rec in tr["vision"]:
        for grp, js in rec["J"].items():
            chosen = rec["alphas"][grp]
            assert js[chosen] <= min(js.values()) + 1e-12
            assert js[chosen] <= js[1.0] + 1e-12
    assert tr["vision"] and "J" in tr["vision"][0]
    assert not torch.allclose(out["vision_model.q"], base["vision_model.q"])
    assert set(out) == {"vision_model.q", "text_model.q"}
