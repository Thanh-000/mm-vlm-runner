"""Round 9 regression tests covering all Group (a) and Group (b)+(c) deep research audit fixes (H1-H18, M1-M6)."""

from __future__ import annotations

import json
import os
import re
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from mnarm.core.determinism import (
    apply_scaled_update,
    build_run_lock,
    comparison_mismatches,
    compute_run_fingerprint,
)
from mnarm.core.io import sha256_bytes
from mnarm.data.crisismmd import load_crisismmd_contracts, uid_hash
from mnarm.data.disaster_suite import _INC_MAP, _M3_MASK_RE, load_benchmark_contracts
from mnarm.data.protocol_builder import (
    _group_stratified_split,
    _select_monotonic_cluster_mask,
    build_p1_p4_contracts,
    build_stages_from_splits,
)
from mnarm.eval.metrics import (
    eval_retrieval_r1,
    holm_bonferroni_adjust,
    paired_bootstrap_diff,
)
from mnarm.methods.bayes_transport import SelfNormalizedBayesTransportHead
from mnarm.methods.l_mnar import analyze_co_observation_graph
from mnarm.methods.logit_controls import fit_gr_clip_gap, gr_clip_logits
from mnarm.methods.streaming_bank import StreamingClassBank
from mnarm.methods.vlm_cl_sota import IntraModalCosineClassifier, PALRLSClassifier, mg_clip_eval_logits
from mnarm.runners.iccv_arm_fit import ABLATION_SPECS, _fit_head_prepared, fit_arm_bundle
from mnarm.runners.iccv_factorial_audit import audit_dev_factorial_sources
from mnarm.runners.iccv_master_table import write_ecosystem_master_summary
from mnarm.runners.iccv_supp_fmt import SWEEP_TRACKS, select_strict_split
from mnarm.runners.iccv_supplementary import write_supplementary_suite
from tests.test_v4_round6_completeness_and_restore_audit import _write_locked_result


def _write_rgb(p: Path, rgb: tuple[int, int, int]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), color=rgb).save(p)


def test_r9_h1_h2_m6_shard_invariance_hardware_provenance_and_fp16_guard() -> None:
    # H1: Notebook shard partition is VRAM-independent (0 overlap, 0 missing across >=36 and <36 GiB)
    nb = json.loads(Path("colab/ICCV_Supplementary_3Piece_ColabWeb.ipynb").read_text(encoding="utf8"))
    c4 = "".join(nb["cells"][4]["source"])
    assert "shard_w_tbl" in c4 and "_shard_sort_key" in c4
    assert "--text-source-mode" in c4
    nb_sb = json.loads(Path("colab/ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb").read_text(encoding="utf8"))
    assert "TEXT_SOURCE_MODE" in "".join(nb_sb["cells"][1]["source"])
    assert "--text-source-mode" in "".join(nb_sb["cells"][4]["source"])

    # H2 & M6: build_run_lock captures hardware/precision fields; comparison_mismatches detects drift; class_order_seed None==11
    cfg_none = {"dataset": "dmd", "protocol": "P4", "backbone": "clip_b16", "seed": 11, "split_seed": 11, "class_order_seed": None, "use_amp": True}
    cfg_11 = {**cfg_none, "class_order_seed": 11}
    dh = {"dataset_manifest_sha256": "m1", "stage_contract_sha256": "s1"}
    assert compute_run_fingerprint(cfg_none, dh, git_commit="abc") == compute_run_fingerprint(cfg_11, dh, git_commit="abc")
    lk = build_run_lock(cfg_11, dataset_hashes=dh)
    for k in ("amp_dtype", "bf16_supported", "svd_device", "mnarm_active_slots"):
        assert k in lk
    r_a = {"split": "dev", "config": cfg_11, "provenance": {"git_commit": "abc", "amp_dtype": "bf16", "gpu_name": "A100", "svd_device": "cpu"}}
    r_b = {"split": "dev", "config": {**cfg_11, "seed": 22, "class_order_seed": 22}, "provenance": {"git_commit": "abc", "amp_dtype": "fp16", "gpu_name": "T4", "svd_device": "cuda"}}
    mism = comparison_mismatches([r_a, r_b], axis="coupled_seed")
    assert "amp_dtype" in mism and "gpu_name" in mism and "svd_device" in mism

    # H2 / M6: FP16 underflow guard raises when GradScaler collapses below scale=1.0
    p = torch.nn.Parameter(torch.ones(4))
    p.grad = torch.full((4,), float("inf"))
    opt = torch.optim.SGD([p], lr=0.1)

    class _FakeUnderflowScaler:
        def __init__(self) -> None:
            self._s = 1.0
        def is_enabled(self) -> bool:
            return True
        def get_scale(self) -> float:
            return self._s
        def unscale_(self, _o: object) -> None:
            return None
        def step(self, _o: object) -> None:
            return None
        def update(self) -> None:
            self._s = 0.5

    with pytest.raises(FloatingPointError, match="underflow"):
        apply_scaled_update(opt, _FakeUnderflowScaler(), lambda: None, clip_params=[p], max_grad_norm=1.0)


def _write_dual_split_cell(cell_dir: Path, *, ds: str, bb: str, pr: str, seed: int = 11, splits: tuple[str, ...] = ("dev", "test")) -> None:
    for sp in splits:
        _write_locked_result(cell_dir, ds=ds, bb=bb, pr=pr, seed=seed, split=sp)
    if len(splits) > 1:
        # Align run_id/run_fingerprint and completed_splits across dev + test
        d_dev = json.loads((cell_dir / "ICCV_PROTOCOL_RESULTS.json").read_text(encoding="utf8"))
        d_tst = json.loads((cell_dir / "ICCV_PROTOCOL_TEST_RESULTS.json").read_text(encoding="utf8"))
        lk = json.loads((cell_dir / "RUN_LOCK.json").read_text(encoding="utf8"))
        rid = f"rid_{ds}_{bb}_{pr}_{seed}_dual"
        lk["run_id"] = d_dev["provenance"]["run_id"] = d_tst["provenance"]["run_id"] = rid
        lk["completed_splits"] = list(splits)
        lk["allow_test"] = "test" in splits
        (cell_dir / "ICCV_PROTOCOL_RESULTS.json").write_text(json.dumps(d_dev), encoding="utf8")
        (cell_dir / "ICCV_PROTOCOL_TEST_RESULTS.json").write_text(json.dumps(d_tst), encoding="utf8")
        (cell_dir / "RUN_LOCK.json").write_text(json.dumps(lk), encoding="utf8")


def test_r9_h3_h7_m4_split_purity_2bb_scienceqa_and_factorial_dedup(tmp_path: Path) -> None:
    # H3: select_strict_split ignores empty groups, unified split across supplementary pieces, master splits=("dev",)
    g1, g2, g3 = tmp_path / "g1", tmp_path / "g2", tmp_path / "g3"
    g3.mkdir()
    _write_dual_split_cell(g1 / "dmd/clip_b16_p4", ds="dmd", bb="clip_b16", pr="P4", seed=11, splits=("dev", "test"))
    _write_dual_split_cell(g2 / "dmd/clip_b16_p4", ds="dmd", bb="clip_b16", pr="P4", seed=22, splits=("dev",))
    assert select_strict_split([g1, g2, g3]) == "dev"

    # Master summary with splits=("dev",) emits ONLY dev and never leaks test
    m_root = tmp_path / "master_dev_only"
    for pr in ("P1", "P2", "P3", "P4"):
        _write_dual_split_cell(m_root / "dmd/clip_same_bank" / f"clip_b16_{pr.lower()}", ds="dmd", bb="clip_b16", pr=pr, seed=11, splits=("dev", "test"))
    write_ecosystem_master_summary(m_root, splits=("dev",))
    mdoc = json.loads((m_root / "ICCV_ECOSYSTEM_MASTER_RESULTS.json").read_text(encoding="utf8"))
    assert "dev" in mdoc and not mdoc.get("test")
    assert (m_root / "ICCV_ECOSYSTEM_MASTER_TABLE_DEV.tex").is_file()
    assert not (m_root / "ICCV_ECOSYSTEM_MASTER_TABLE_TEST.tex").exists()
    assert mdoc["dev"][0]["p12_css"] is not None and mdoc["dev"][0]["p34_css"] is not None

    # H7: 2-backbone complete ScienceQA-MM8 populates ood_scienceqa_by_backbone AND ood_scienceqa
    supp = tmp_path / "supp_2bb"
    for bb in ("clip_b16", "siglip_b16"):
        for pr in ("P1", "P2", "P3", "P4"):
            _write_dual_split_cell(
                supp / "multiseed" / "scienceqa_mm8" / "seed_11" / f"{bb}_same_bank" / f"{bb}_{pr.lower()}",
                ds="scienceqa_mm8", bb=bb, pr=pr, seed=11,
                splits=("dev", "test") if bb == "clip_b16" else ("dev",),  # mixed -> unified split MUST stay 'dev'
            )
    write_supplementary_suite(supp)
    sm = json.loads((supp / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json").read_text(encoding="utf8"))
    assert sm["split_mode"] == "dev"
    assert sm["piece1_multiseed"]["split_mode"] == "dev"
    assert sm["piece2_scaling_ood"]["split_mode"] == "dev"
    assert sm["piece2_scaling_ood"]["balanced_2b"] is True
    assert set(sm["piece2_scaling_ood"]["ood_scienceqa_by_backbone"]) == {"clip_b16", "siglip_b16"}
    assert sm["piece2_scaling_ood"]["ood_scienceqa"]["tsvm"]["css"] is not None

    # M4: audit_dev_factorial_sources merges arms_subset variants (no double count) and separates rate < 1.0
    aud_root = tmp_path / "aud_dedup"
    p_full = _write_locked_result(aud_root / "full/dmd/clip_b16_p4", ds="dmd", bb="clip_b16", pr="P4", seed=11, split="dev", arms_list=("tsvm", "mean", "theta0_frozen"))
    p_sub = _write_locked_result(aud_root / "sub/dmd/clip_b16_p4", ds="dmd", bb="clip_b16", pr="P4", seed=11, split="dev", arms_list=("tsvm", "mean"))
    # Align fingerprints / run_ids only on distinct arms_subset to simulate subset+full in same archive
    d_sub = json.loads(p_sub.read_text(encoding="utf8"))
    d_sub["config"]["arms_subset"] = ["tsvm", "mean"]
    lk_sub = json.loads((p_sub.parent / "RUN_LOCK.json").read_text(encoding="utf8"))
    lk_sub["run_id"] = d_sub["provenance"]["run_id"] = "rid_sub_distinct"
    lk_sub["run_fingerprint"] = d_sub["provenance"]["run_fingerprint"] = compute_run_fingerprint(d_sub["config"], lk_sub["dataset_hashes"], git_commit=lk_sub["git_commit"], turbo_kernels=False)
    p_sub.write_text(json.dumps(d_sub), encoding="utf8")
    (p_sub.parent / "RUN_LOCK.json").write_text(json.dumps(lk_sub), encoding="utf8")
    # Also add a rate=0.50 sweep artifact
    p_sw = _write_locked_result(aud_root / "sweep/dmd/rho_50/clip_b16_p4", ds="dmd", bb="clip_b16", pr="P4", seed=11, split="dev", arms_list=("tsvm", "mean"))
    d_sw = json.loads(p_sw.read_text(encoding="utf8"))
    d_sw["config"]["mnar_missing_rate"] = 0.5
    lk_sw = json.loads((p_sw.parent / "RUN_LOCK.json").read_text(encoding="utf8"))
    lk_sw["run_id"] = d_sw["provenance"]["run_id"] = "rid_sw_50"
    lk_sw["run_fingerprint"] = d_sw["provenance"]["run_fingerprint"] = compute_run_fingerprint(d_sw["config"], lk_sw["dataset_hashes"], git_commit=lk_sw["git_commit"], turbo_kernels=False)
    p_sw.write_text(json.dumps(d_sw), encoding="utf8")
    (p_sw.parent / "RUN_LOCK.json").write_text(json.dumps(lk_sw), encoding="utf8")
    # Also drop a test lock to check expanded test_exposure_ledger
    (aud_root / "leak_test").mkdir()
    (aud_root / "leak_test" / "UID_PREDICTIONS_test.json").write_text("{}", encoding="utf8")
    aud = audit_dev_factorial_sources([aud_root])
    v4_t = aud["tiers"]["v4_verified"]
    assert v4_t["n_dev_cells"] == 1 and v4_t["contrasts_pts"]["tsvm_css_minus_ncm"]["n"] == 1
    assert "0.5000" in v4_t["contrasts_pts_by_rate"]
    assert aud["test_exposure_ledger"][0]["any_test_evidence_present"] is True
    assert aud["test_exposure_ledger"][0]["test_uid_files_present"] == 1


def test_r9_h4_h6_m1_monotonic_cluster_mask_protocol_invariant_order_and_min_clusters() -> None:
    # H4: Monotonicity and whole-cluster preservation across all sweep rates
    rows = [{"uid": f"u_{g}_{i}", "group_id": f"grp_{g}"} for g in range(25) for i in range(2)]
    prev: set[int] = set()
    for rate in (0.0, 0.25, 0.50, 0.75, 0.90, 1.0):
        cur = _select_monotonic_cluster_mask(rows, rate, rng_seed=11 * 131 + 1)
        assert prev.issubset(cur), f"Non-monotonic loss at rate={rate}: {prev - cur}"
        # Every 2-item cluster is either fully selected or fully unselected
        for g in range(25):
            pair = {2 * g, 2 * g + 1}
            assert len(cur & pair) in (0, 2)
        prev = cur
    assert prev == set(range(len(rows)))
    # SWEEP_TRACKS includes Mean + CSS-CT and Frozen theta0 + CSS-CT
    lbls = {t[2] for t in SWEEP_TRACKS}
    assert "Mean + CSS-CT" in lbls and "Frozen theta0 + CSS-CT" in lbls

    # H6: class_order is identical across P1, P2, P3, P4 for every seed (11, 22, 33, 44, 55)
    tr, dv, ts = [], [], []
    for c in range(8):
        for sp, dst, cnt in (("tr", tr, 10), ("dv", dv, 3), ("ts", ts, 3)):
            for i in range(cnt):
                u = f"k8_{sp}_{c}_{i}"
                dst.append({"uid": u, "group_id": u, "label": c, "text": u, "text_sha256": sha256_bytes(u.encode()), "image": f"{u}.png", "image_sha256": sha256_bytes(f"i:{u}".encode())})
    names = [f"c{i}" for i in range(8)]
    for s in (11, 22, 33, 44, 55):
        orders = {
            pr: build_stages_from_splits(
                dataset_name="s8", tr_rows=tr, dev_rows_raw=dv, test_rows_raw=ts,
                class_names=names, orig_prompts=names, unseen_prompts=names,
                protocol=pr, seed=s, split_seed=11, class_order_seed=s,
            )["class_order"]
            for pr in ("P1", "P2", "P3", "P4")
        }
        assert orders["P1"] == orders["P2"] == orders["P3"] == orders["P4"]

    # M1: _group_stratified_split fails loudly if any class has < 3 clusters
    tiny = [
        {"uid": f"t_{c}_{i}", "group_id": f"g_{c}_{i}", "label": c, "text": f"x_{c}_{i}", "text_sha256": sha256_bytes(f"x_{c}_{i}".encode()), "image": f"{c}_{i}.png", "image_sha256": sha256_bytes(f"img_{c}_{i}".encode())}
        for c in range(4) for i in range(2 if c == 3 else 4)
    ]
    with pytest.raises(ValueError, match="only 2 clusters"):
        _group_stratified_split(tiny, num_classes=4, seed=11)


def test_r9_h5_h13_bootstrap_resolution_cluster_mode_and_retrieval_duplicates() -> None:
    # H5: default B=10000 gives p_holm < 0.01 even under m=19 comparisons
    y = torch.arange(8).repeat(20)
    la = F.one_hot(y, num_classes=8).float() * 10.0
    lb = F.one_hot((y + 1) % 8, num_classes=8).float() * 10.0
    r = paired_bootstrap_diff(la, lb, y, list(range(8)), seed=11)
    assert r["n_resamples"] == 10000
    adj = holm_bonferroni_adjust({f"c{i}": dict(r) for i in range(19)})
    assert min(v["p_value_holm"] for v in adj.values()) < 0.01
    # Cluster bootstrap mode activates when cluster_ids repeat
    cids = [f"cl_{i // 4}" for i in range(len(y))]
    r_cl = paired_bootstrap_diff(la, lb, y, list(range(8)), n_resamples=200, seed=11, cluster_ids=cids)
    assert r_cl["estimand"] == "fixed_trained_models_cluster_resample"

    # H13: multi-positive duplicate-safe retrieval returns 1.0 for BOTH i2t and t2i
    gen = torch.Generator().manual_seed(11)
    ui = F.normalize(torch.randn(10, 16, generator=gen), dim=-1)
    ui[:5] = ui[0].unsqueeze(0).expand(5, -1)
    ut = F.normalize(ui + 0.01 * torch.randn(10, 16, generator=gen), dim=-1)
    r1 = eval_retrieval_r1(ut, ui)
    assert r1["i2t_r1"] == pytest.approx(1.0)
    assert r1["t2i_r1"] == pytest.approx(1.0)
    assert r1["i2t_r1_strict_diag"] <= 0.61


def test_r9_h8_h10_h11_h12_m3_readout_ablations_unseen_and_grclip() -> None:
    gen = torch.Generator().manual_seed(11)
    d = 32
    p0 = F.normalize(torch.randn(4, d, generator=gen), dim=-1)
    drift = F.normalize(torch.randn(1, d, generator=gen), dim=-1)
    pm = F.normalize(0.4 * p0 + 0.9 * drift, dim=-1)

    # H8: ncm on P3 early image uses per-tower target_protos (immune to drifted text protos_m)
    bank = StreamingClassBank()
    ut = torch.cat([F.normalize(p0[c] + 0.12 * torch.randn(40, d, generator=gen), dim=-1) for c in range(4)], dim=0)
    yt = torch.cat([torch.full((40,), c, dtype=torch.long) for c in range(4)], dim=0)
    ui = torch.cat([F.normalize(p0[c] + 0.12 * torch.randn(40, d, generator=gen), dim=-1) for c in (2, 3)], dim=0)
    yi = torch.cat([torch.full((40,), c, dtype=torch.long) for c in (2, 3)], dim=0)
    bank.update_stage(u_expert_t=ut, u_base_t=ut, y_t=yt, u_expert_i=ui, u_base_i=ui, y_i=yi, paired_base_t=ut[80:], paired_base_i=ui)
    cb = bank.canonical_stats([0, 1, 2, 3])
    tb = bank.transport_to_target_stats(bridge_u0_t=ut[:12], bridge_um_t=ut[:12], bridge_u0_i=ui[:12], bridge_um_i=ui[:12], seen_classes=[0, 1, 2, 3], protos_0=p0, protos_m=pm)
    re_id = {"active": True, "q_mat": torch.eye(d), "cos_after": 1.0}
    h_ncm = _fit_head_prepared(
        bridge_mode="none_zero_shot", partial_cov_mode="isotropic_vmf", use_reanchor=False,
        protos_full=p0, protos_m=pm, seen_classes=[0, 1, 2, 3], fallback_scale=100.0,
        shrinkage=None, re_t=re_id, re_i=re_id, canon_bstats=cb, target_bstats=tb, use_target_stats=True,
    )
    ev_i = torch.cat([F.normalize(p0[c] + 0.12 * torch.randn(30, d, generator=gen), dim=-1) for c in (0, 1)], dim=0)
    ev_y = torch.cat([torch.zeros(30, dtype=torch.long), torch.ones(30, dtype=torch.long)], dim=0)
    assert float((h_ncm.predict_views(ev_i, ev_i)["image"].argmax(-1) == ev_y).float().mean().item()) > 0.95

    # H11: ABLATION_SPECS has all single-factor rungs as 4-tuples + conjugate_bayes_no_pull & spectral_floor_noeq work
    spec_names = {s[0] for s in ABLATION_SPECS}
    assert {"cm_sfloor_noeq", "conj_vmf", "hybrid_epistemic", "css_ct_no_pull"}.issubset(spec_names)
    assert all(len(s) == 4 for s in ABLATION_SPECS)
    h_np = SelfNormalizedBayesTransportHead(bridge_mode="conjugate_bayes_no_pull", partial_cov_mode="spectral_floor_noeq")
    h_np.fit_from_sufficient_stats(cb["towers"], None, None, p0, [0, 1, 2, 3], paired_moments=cb["paired_moments"])
    assert h_np.diagnostics["towers"]["image"]["partial_cov_mode"] == "spectral_floor_noeq"

    # M3: gr_clip_logits uses only seen-class prototypes (no future-class leakage)
    p_seen = p0[:2]
    p_future_garbage = torch.cat([p_seen, torch.ones(2, d) * 100.0], dim=0)
    gap_op = fit_gr_clip_gap(ut[:8], ui[:8])
    z1 = gr_clip_logits(ut[:8], ui[:8], p_seen, seen_classes=[0, 1], scale=20.0, gap_op=gap_op)["paired"]
    z2 = gr_clip_logits(ut[:8], ui[:8], p_future_garbage, seen_classes=[0, 1], scale=20.0, gap_op=gap_op)["paired"]
    torch.testing.assert_close(z1, z2)


def test_r9_h14_h16_m5_m6_disaster_masking_shared_prompt_scienceqa_official_and_crisismmd_hash(tmp_path: Path) -> None:
    # H14a: expanded masking regex + multiline DISASTER strip + hurricane -> storm(4)
    assert _INC_MAP["hurricane"] == 4
    sample = "PREAMBLE: ok\nDISASTER: flood\nThe flooded town had burning roofs, seismic tremors, typhoon winds, detonations, and volcanic lava."
    stripped = re.sub(r"^\s*DISASTER:[^\n\r]*[\n\r]*", "", sample, flags=re.IGNORECASE | re.MULTILINE)
    masked = _M3_MASK_RE.sub("hazard event", stripped).lower()
    for leak in ("disaster:", "flooded", "burning", "seismic", "tremors", "typhoon", "detonations", "volcanic", "lava"):
        assert leak not in masked

    # H14b & M5: DisasterM3 pre_annotation_only with shared prompt works without split-overlap crash and groups by event
    m3_dir = tmp_path / "m3_sh" / "DisasterM3_Bench"
    m3_rows = []
    for c_i, haz in enumerate(("earthquake", "wildfire", "tornado", "hurricane", "flood", "tsunami", "explosion", "volcano")):
        for e_i in range(4):
            rel = f"tiles/{haz}_{e_i}.png"
            _write_rgb(m3_dir / rel, (c_i * 25 % 250, e_i * 50 % 250, 90))
            m3_rows.append({
                "event": f"ev_{haz}_{e_i}", "pre_image_path": f"{haz}_{e_i}_pre.png", "post_image_path": rel,
                "prompt": "Generate a remote-sensing damage report for this post-event satellite image.",
                "task": "Disaster Report", "ground_truth": f"DISASTER: {haz}\nDAMAGE: Unique report {c_i}_{e_i}.",
            })
    (m3_dir / "benchmark_release.json").write_text(json.dumps(m3_rows), encoding="utf8")
    ds_pre = load_benchmark_contracts("disaster_m3", m3_dir.parent, m3_dir.parent, "P4", allow_test=True, seed=11, text_source_mode="pre_annotation_only")
    assert ds_pre["num_classes"] == 8 and len(ds_pre["test"]) > 0

    # H16: ScienceQA-MM8 preserves official train/dev/test splits & shared_image_uids when official_split is present
    sqa = tmp_path / "sqa_off"
    lines = []
    shared_rel = "images/shared_map.png"
    _write_rgb(sqa / shared_rel, (123, 45, 67))
    for c in range(8):
        for sp, cnt in (("train", 4), ("dev", 1), ("test", 1)):
            for i in range(cnt):
                rel = shared_rel if (c == 0 and i == 0 and sp in ("train", "dev", "test")) else f"images/{c}_{sp}_{i}.png"
                if rel != shared_rel:
                    _write_rgb(sqa / rel, ((c * 31 + i) % 250, 40 if sp == "train" else (120 if sp == "dev" else 200), 80))
                lines.append(json.dumps({
                    "uid": f"sqa:{sp}_{c}_{i}", "group_id": rel, "official_split": sp,
                    "label": c, "text": f"q {c} {sp} {i}", "image_rel": rel, "skill": f"skill_{c}",
                }))
    (sqa / "scienceqa_mm8.jsonl").write_text("\n".join(lines) + "\n", encoding="utf8")
    ds_sqa = load_benchmark_contracts("scienceqa_mm8", sqa, sqa, "P4", allow_test=True, seed=11)
    assert {r["uid"] for r in ds_sqa["dev"]} == {f"sqa:dev_{c}_0" for c in range(8)}
    assert {r["uid"] for r in ds_sqa["test"]} == {f"sqa:test_{c}_0" for c in range(8)}
    assert "sqa:dev_0_0" in ds_sqa["shared_image_uids"]["dev"]
    assert "sqa:test_0_0" in ds_sqa["shared_image_uids"]["test"]

    # M6: CrisisMMD dataset_manifest_sha256 invariant between allow_test=False and allow_test=True
    seq_dir, img_dir = tmp_path / "cm_seq", tmp_path / "cm_img"
    seq_dir.mkdir(); img_dir.mkdir()
    tr_r, dv_r, ts_r = [], [], []
    sid_i = 0
    for c in range(8):
        for sp, dst, cnt in (("train", tr_r, 4), ("dev", dv_r, 1), ("test", ts_r, 1)):
            for _ in range(cnt):
                tw, im_id, txt = f"t{sid_i}", f"i{sid_i}", f"crisis {sp} {c} {sid_i}"
                rel = f"data_image/ev1/{sp}_{c}_{sid_i}.png"
                _write_rgb(img_dir / rel, (c * 29 % 250, sid_i * 7 % 250, 111))
                dst.append({"sample_id": uid_hash(tw, im_id), "label": c, "image": rel, "text_sha256": sha256_bytes(txt.encode()), "tweet_id": tw, "image_id": im_id, "tweet_text": txt})
                sid_i += 1
    (seq_dir / "manifest.json").write_text(json.dumps({"rows": {"train": tr_r, "dev": dv_r, "test": ts_r}}), encoding="utf8")
    (seq_dir / "PLANS.json").write_text(json.dumps({"P4": [{"stage": s, "seen_classes": list(range(8)), "buffer": [], "calibration_latest_views": []} for s in range(1, 5)]}), encoding="utf8")
    (seq_dir / "partition_contract.json").write_text(json.dumps({"protocols": {"P4": [{"stage": s, "modalities": ["text", "image"], "train_ids": []} for s in range(1, 5)]}}), encoding="utf8")
    with zipfile.ZipFile(seq_dir / "splits.zip", "w") as zf:
        for sp, rlist in (("train", tr_r), ("dev", dv_r), ("test", ts_r)):
            zf.writestr(f"task_humanitarian_text_img_{sp}.tsv", "\n".join(["tweet_id\timage_id\ttweet_text"] + [f"{r['tweet_id']}\t{r['image_id']}\t{r['tweet_text']}" for r in rlist]))
    cm_dev = load_crisismmd_contracts(seq_dir, img_dir, "P4", allow_test=False, seed=11)
    cm_tst = load_crisismmd_contracts(seq_dir, img_dir, "P4", allow_test=True, seed=11)
    assert cm_dev["hashes"]["dataset_manifest_sha256"] == cm_tst["hashes"]["dataset_manifest_sha256"]
    assert "test_image_content_sha256" not in cm_dev["hashes"]
    assert "test_image_content_sha256" in cm_tst["hashes"]


def test_r9_h15_h17_h18_uid_dedup_mgclip_zero_support_and_palrls_stability() -> None:
    # H15: UID-deduplicated fit_mask_by_uid yields pi_image == 1.0 after P1 Stage-2 completion
    fit_by_uid: dict[str, dict[str, object]] = {}
    for st_fit in (
        [{"uid": "u0", "label": 0, "mask": ["text"]}, {"uid": "u1", "label": 1, "mask": ["text"]}],
        [{"uid": "u0", "label": 0, "mask": ["text", "image"]}, {"uid": "u1", "label": 1, "mask": ["text", "image"]}],
    ):
        for r in st_fit:
            fit_by_uid[str(r["uid"])] = {"label": int(r["label"]), "mask": list(r["mask"])}
    g = analyze_co_observation_graph(list(fit_by_uid.values()), [0, 1])
    assert g["tower_propensities"]["image"][0] == pytest.approx(1.0)
    assert g["tower_propensities"]["image"][1] == pytest.approx(1.0)

    # H17: MG-CLIP conditional intra-probability blending restores zero-support recall without altering all-init behavior
    d, k = 16, 4
    protos = F.normalize(torch.eye(d)[:k], dim=-1)
    head_t = IntraModalCosineClassifier(d, k)
    head_i = IntraModalCosineClassifier(d, k)
    # Initialize only late classes {2, 3} on text (zero-support early classes {0, 1})
    with torch.no_grad():
        head_t.weight[2:].copy_(protos[2:])
        head_t.initialized[2:] = True
        head_i.weight.copy_(protos)
        head_i.initialized[:] = True
    cross = {"text": 20.0 * (protos @ protos.T), "image": 20.0 * (protos @ protos.T), "paired": 20.0 * (protos @ protos.T)}
    z_zs = mg_clip_eval_logits(protos, protos, cross, {"text": head_t, "image": head_i}, list(range(k)), logit_scale=20.0)
    assert (z_zs["text"][:2].argmax(dim=-1) == torch.tensor([0, 1])).all()
    # When all classes are initialized, exact parity with (p_cross + 4 * p_intra) / 5
    with torch.no_grad():
        head_t.weight[:2].copy_(protos[:2])
        head_t.initialized[:2] = True
    z_all = mg_clip_eval_logits(protos, protos, cross, {"text": head_t, "image": head_i}, list(range(k)), logit_scale=20.0)
    p_cross = F.softmax(20.0 * (protos @ protos.T), dim=-1)
    p_intra = F.softmax(head_t(protos, list(range(k))), dim=-1)
    torch.testing.assert_close(z_all["text"], torch.log(((p_cross + 4.0 * p_intra) / 5.0).clamp_min(1e-12)), atol=1e-5, rtol=1e-5)

    # H18: PAL-RLS zero-imputation prevents running-mean shift collapse on P4 early classes
    gen = torch.Generator().manual_seed(11)
    c_emb = F.normalize(torch.randn(4, d, generator=gen), dim=-1)
    pal = PALRLSClassifier(embed_dim=d, num_classes=4, lam=1.0, seed=11, auto_lam=False)
    xi_early = torch.cat([F.normalize(c_emb[c] + 0.08 * torch.randn(30, d, generator=gen), dim=-1) for c in (0, 1)], dim=0)
    y_early = torch.cat([torch.zeros(30, dtype=torch.long), torch.ones(30, dtype=torch.long)], dim=0)
    pal.update(None, xi_early, y_early, ("image",))
    acc_before = float((pal.predict_batch(None, xi_early, ("image",), [0, 1, 2, 3]).argmax(-1) == y_early).float().mean().item())
    # Now add late paired classes {2, 3} with strong text mean offset
    xt_late = torch.cat([F.normalize(c_emb[c] + 0.08 * torch.randn(60, d, generator=gen), dim=-1) for c in (2, 3)], dim=0)
    xi_late = torch.cat([F.normalize(c_emb[c] + 0.08 * torch.randn(60, d, generator=gen), dim=-1) for c in (2, 3)], dim=0)
    y_late = torch.cat([torch.full((60,), 2, dtype=torch.long), torch.full((60,), 3, dtype=torch.long)], dim=0)
    pal.update(xt_late, xi_late, y_late, ("text", "image"))
    acc_after = float((pal.predict_batch(None, xi_early, ("image",), [0, 1, 2, 3]).argmax(-1) == y_early).float().mean().item())
    assert acc_before > 0.95 and acc_after > 0.95


def test_r9_gpu_throughput_svd_device_bf16_bank_and_95gb_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from unittest.mock import MagicMock
    from mnarm.data.tensor_store import PreprocessedTensorStore
    from mnarm.methods.subspace_merging import _svd_dev

    # 1. _svd_dev uses CUDA on >=36 GiB GPUs even at 8 slots, and falls back to CPU on <36 GiB GPUs at 4+ slots
    p_hi, p_lo = MagicMock(), MagicMock()
    p_hi.total_memory = 95 * (1024 ** 3)
    p_lo.total_memory = 24 * (1024 ** 3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Mock RTX 95GB")
    monkeypatch.setenv("MNARM_ACTIVE_SLOTS", "8")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i=0: p_hi)
    assert _svd_dev().type == "cuda"
    lk_hi = build_run_lock({"dataset": "dmd", "protocol": "P4", "backbone": "clip_l14", "seed": 11})
    assert lk_hi["svd_device"] == "cuda"
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i=0: p_lo)
    assert _svd_dev().type == "cpu"

    # 2. PreprocessedTensorStore divides PIL workers by MNARM_ACTIVE_SLOTS and picks bf16 on bf16 CUDA
    class _StubVLM:
        device = "cuda"
        backbone_key = "clip_l14"

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (80 * (1024 ** 3), 95 * (1024 ** 3)))
    img_p = tmp_path / "x.png"
    _write_rgb(img_p, (10, 20, 30))
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    st = PreprocessedTensorStore({"u0": {"uid": "u0", "label": 0, "text": "a", "image": img_p}}, _StubVLM())
    assert st.gpu_cache is True and st.img_dtype == torch.bfloat16 and st.workers == 2
    monkeypatch.setattr(os, "cpu_count", lambda: 48)
    st_g4 = PreprocessedTensorStore({"u0": {"uid": "u0", "label": 0, "text": "a", "image": img_p}}, _StubVLM())
    assert st_g4.gpu_cache is True and st_g4.img_dtype == torch.bfloat16 and st_g4.workers == 6

