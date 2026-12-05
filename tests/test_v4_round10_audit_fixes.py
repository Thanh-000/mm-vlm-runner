"""Round 10 regression tests covering Batches A, B, C, and D audit fixes."""

from __future__ import annotations

import inspect
import json
import re
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image
from torch import nn

from mnarm.core.determinism import compute_run_fingerprint, current_hardware_signature
from mnarm.core.io import sha256_bytes, write_json_atomic
from mnarm.data.protocol_builder import build_stages_from_splits
from mnarm.data.replay_and_hashes import is_resume_config_and_lock_valid
from mnarm.data.tensor_store import PreprocessedTensorStore
from mnarm.eval.label_disagreement import evaluate_predictions_by_disagreement
from mnarm.eval.metrics import eval_retrieval_r1, paired_bootstrap_diff
from mnarm.methods import PALRLSClassifier, StreamingClassBank, fit_canonical_reanchor, verify_projection_weight_fold
from mnarm.methods.iterative_merging import _gpu_svd_allowed
from mnarm.methods.pal_downdate import pal_replace_completion
from mnarm.methods import spherical_stats as sstats
from mnarm.methods.subspace_merging import _svd_dev
from mnarm.runners import iccv_arm_fit, iccv_same_bank as sb_mod
from mnarm.runners.iccv_eval import evaluate_arm_all_regimes
from mnarm.runners.iccv_factorial_audit import audit_dev_factorial_sources
from mnarm.runners.iccv_master_table import write_ecosystem_master_summary
from mnarm.runners.iccv_report import render_protocol_report, write_same_bank_suite_outputs
from mnarm.runners.iccv_supp_piece2 import summarize_piece2
from mnarm.runners.iccv_supplementary import merge_supplementary_zips, write_supplementary_suite
from mnarm.runners.protocol_validation import verify_v4_protocol_artifact
from mnarm.runners.provenance_audit import DERIVED_SUPP_FILES, audit_artifact_sources
from tests.test_v4_round6_completeness_and_restore_audit import _write_locked_result

REPO_ROOT = Path(__file__).resolve().parents[1]


def _nb_cell(nb_name: str, idx: int) -> str:
    nb = json.loads((REPO_ROOT / "colab" / nb_name).read_text(encoding="utf8"))
    return "".join(nb["cells"][idx]["source"])


def test_r10_a1_a6_a7_a8_mirror_derived_split_and_provenance(tmp_path: Path) -> None:
    # A6: DERIVED_SUPP_FILES contains both DEV and TEST ecosystem TeX tables
    assert "ICCV_ECOSYSTEM_MASTER_TABLE_DEV.tex" in DERIVED_SUPP_FILES
    assert "ICCV_ECOSYSTEM_MASTER_TABLE_TEST.tex" in DERIVED_SUPP_FILES

    # A1: mirror skips when mnar_sweep/dmd absent or lock is in_progress, then overwrites differing bytes atomically
    supp = tmp_path / "supp_a1"
    src_d = supp / "multiseed/dmd/seed_11/clip_b16_same_bank/clip_b16_p4"
    _write_locked_result(src_d, ds="dmd", bb="clip_b16", pr="P4", seed=11, val=0.75, split="dev")
    (src_d / "UID_PREDICTIONS_dev.json").write_text('{"uids":["u0"]}', encoding="utf8")
    # Without mnar_sweep/dmd dir -> do NOT create rho_100
    write_supplementary_suite(supp, split_mode="dev")
    dst_d = supp / "mnar_sweep/dmd/rho_100/clip_b16_same_bank/clip_b16_p4"
    assert not dst_d.exists()
    # With mnar_sweep/dmd dir but in_progress lock -> skip mirroring
    (supp / "mnar_sweep/dmd").mkdir(parents=True)
    lk = json.loads((src_d / "RUN_LOCK.json").read_text(encoding="utf8"))
    lk["status"] = "in_progress"
    (src_d / "RUN_LOCK.json").write_text(json.dumps(lk), encoding="utf8")
    write_supplementary_suite(supp, split_mode="dev")
    assert not dst_d.exists()
    # With completed lock & stale differing bytes in rho_100 -> overwrite cleanly without raising
    lk["status"] = "completed"
    (src_d / "RUN_LOCK.json").write_text(json.dumps(lk), encoding="utf8")
    dst_d.mkdir(parents=True)
    (dst_d / "ICCV_PROTOCOL_RESULTS.json").write_text('{"stale": true}', encoding="utf8")
    write_supplementary_suite(supp, split_mode="dev")
    assert (dst_d / "ICCV_PROTOCOL_RESULTS.json").read_bytes() == (src_d / "ICCV_PROTOCOL_RESULTS.json").read_bytes()
    assert (dst_d / "UID_PREDICTIONS_dev.json").is_file()

    # A8: audit_artifact_sources marks byte-identical rho_100 mirror as mirror_of_seed_11 (not unverified)
    aud = audit_artifact_sources([supp])
    by_dir = {c["dir"]: c["status"] for c in aud["sources"][0]["cells"]}
    assert by_dir["multiseed/dmd/seed_11/clip_b16_same_bank/clip_b16_p4"] == "v4_verified"
    assert by_dir["mnar_sweep/dmd/rho_100/clip_b16_same_bank/clip_b16_p4"] == "mirror_of_seed_11"
    assert aud["unverified_count"] == 0
    # Tampered rho_100 JSON with same run_id is still quarantined
    tampered = json.loads((dst_d / "ICCV_PROTOCOL_RESULTS.json").read_text(encoding="utf8"))
    tampered["extra_tamper"] = True
    (dst_d / "ICCV_PROTOCOL_RESULTS.json").write_text(json.dumps(tampered), encoding="utf8")
    aud_bad = audit_artifact_sources([supp])
    assert aud_bad["unverified_count"] == 1

    # A7: merge_supplementary_zips honors explicit split_mode="dev" even when test exists
    z_src = tmp_path / "z_src"
    c_dir = z_src / "multiseed/dmd/seed_11/clip_b16_same_bank/clip_b16_p1"
    _write_locked_result(c_dir, ds="dmd", bb="clip_b16", pr="P1", seed=11, val=0.71, split="dev")
    _write_locked_result(c_dir, ds="dmd", bb="clip_b16", pr="P1", seed=11, val=0.73, split="test")
    d_dev = json.loads((c_dir / "ICCV_PROTOCOL_RESULTS.json").read_text(encoding="utf8"))
    d_tst = json.loads((c_dir / "ICCV_PROTOCOL_TEST_RESULTS.json").read_text(encoding="utf8"))
    lk_z = json.loads((c_dir / "RUN_LOCK.json").read_text(encoding="utf8"))
    lk_z["run_id"] = d_dev["provenance"]["run_id"] = d_tst["provenance"]["run_id"] = "rid_dual_a7"
    lk_z["completed_splits"] = ["dev", "test"]
    lk_z["allow_test"] = True
    (c_dir / "ICCV_PROTOCOL_RESULTS.json").write_text(json.dumps(d_dev), encoding="utf8")
    (c_dir / "ICCV_PROTOCOL_TEST_RESULTS.json").write_text(json.dumps(d_tst), encoding="utf8")
    (c_dir / "RUN_LOCK.json").write_text(json.dumps(lk_z), encoding="utf8")
    zp = tmp_path / "shard.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for fp in sorted(z_src.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(z_src).as_posix())
    out_m = tmp_path / "merged_dev"
    merge_supplementary_zips([zp], out_m, split_mode="dev")
    m_doc = json.loads((out_m / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json").read_text(encoding="utf8"))
    assert m_doc["split_mode"] == "dev"


def test_r10_a2_a3_a4_a5_a9_notebooks_atomic_tmp_lazy_vlm_and_hw_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A2, A3, A5: static checks on rebuilt notebooks + atomic temp suffix
    c4_supp = _nb_cell("ICCV_FullMatrix_PartA_ColabWeb.ipynb", 4)
    c4_sb = _nb_cell("ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb", 4)
    assert "_inflight_dirs" in c4_supp and "_bg_ckpt_thr.join(timeout=60)" in c4_supp
    assert "(*dt[\"args\"][:8], True)" in c4_supp and "len(pending_groups) < max_slots" in c4_supp
    assert "_inflight_dirs" in c4_sb and "(*done_t[\"args\"][:8], True)" in c4_sb and "n_total_jobs < max_slots" in c4_sb
    assert 'suffix=".tmp"' in inspect.getsource(write_json_atomic)
    write_json_atomic(tmp_path / "ok.json", {"a": 1})
    assert not list(tmp_path.glob("*.tmp"))

    # A9: expected_hw rejects GPU mismatch and accepts when None
    res_p = _write_locked_result(tmp_path / "hw_cell/clip_b16_p1", ds="dmd", bb="clip_b16", pr="P1", seed=11, split="dev")
    lk_p = res_p.parent / "RUN_LOCK.json"
    doc = json.loads(res_p.read_text(encoding="utf8"))
    lk = json.loads(lk_p.read_text(encoding="utf8"))
    hw = current_hardware_signature(False)
    for k, v in hw.items():
        lk[k] = doc["provenance"][k] = v
    res_p.write_text(json.dumps(doc), encoding="utf8")
    lk_p.write_text(json.dumps(lk), encoding="utf8")
    assert is_resume_config_and_lock_valid(doc["config"], doc["config"], lk["dataset_hashes"], lk_p, cached_provenance=doc["provenance"], expected_split="dev", expected_hw=None) is True
    assert is_resume_config_and_lock_valid(doc["config"], doc["config"], lk["dataset_hashes"], lk_p, cached_provenance=doc["provenance"], expected_split="dev", expected_hw=hw) is True
    assert is_resume_config_and_lock_valid(doc["config"], doc["config"], lk["dataset_hashes"], lk_p, cached_provenance=doc["provenance"], expected_split="dev", expected_hw={**hw, "gpu_name": "Different GPU"}) is False

    # A4: run_iccv_same_bank with all-resumed protocols never constructs MultimodalVLM
    def _boom(*_a: object, **_kw: object) -> None:
        raise AssertionError("MultimodalVLM must not be constructed when all protocols hit resume cache")

    monkeypatch.setattr(sb_mod, "MultimodalVLM", _boom)
    monkeypatch.setattr(sb_mod, "load_benchmark_contracts", lambda *_a, **_kw: {"hashes": lk["dataset_hashes"], "orig_prompts": ["a"], "unseen_prompts": ["b"], "lookup": {}})
    monkeypatch.setattr(sb_mod, "_is_v21_valid", lambda *_a, **_kw: doc)
    cfg_r = {**doc["config"], "arms_subset": ["mean", "tsvm", "theta0_frozen"], "use_amp": False}
    out_sb = sb_mod.run_iccv_same_bank(cfg_r, tmp_path, tmp_path, tmp_path / "sb_lazy", protocols=["P1"], resume=True, write_suite=False)
    assert out_sb["protocols"] == ["P1"]


def test_r10_b1_b2_b3_b4_b5_b6_b7_b8_methods_and_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # B1: ABLATION_SPECS uses use_target_stats=False so css_raw_frame stays in canonical frame
    assert "use_target_stats=False" in inspect.getsource(iccv_arm_fit.fit_arm_bundle)
    g = torch.Generator().manual_seed(11)
    d = 16
    p0 = torch.nn.functional.normalize(torch.randn(4, d, generator=g), dim=-1)
    bnk = StreamingClassBank()
    x_c = torch.cat([torch.nn.functional.normalize(p0[c] + 0.1 * torch.randn(16, d, generator=g), dim=-1) for c in range(4)], dim=0)
    y_c = torch.arange(4).repeat_interleave(16)
    bnk.update_stage(u_expert_t=x_c, u_base_t=x_c, y_t=y_c, u_expert_i=x_c, u_base_i=x_c, y_i=y_c, paired_base_t=x_c, paired_base_i=x_c)
    cb = bnk.canonical_stats([0, 1, 2, 3])
    q_rot = -torch.eye(d)
    tb = bnk.transport_to_target_stats(bridge_u0_t=x_c[:8], bridge_um_t=x_c[:8] @ q_rot.T, bridge_u0_i=x_c[:8], bridge_um_i=x_c[:8] @ q_rot.T, seen_classes=[0, 1, 2, 3], protos_0=p0, protos_m=p0 @ q_rot.T)
    re_id = {"active": False, "q_mat": torch.eye(d), "cos_after": 1.0}
    h_can = iccv_arm_fit._fit_head_prepared(bridge_mode="conjugate_bayes", partial_cov_mode="marginal_epistemic", use_reanchor=False, protos_full=p0, protos_m=p0 @ q_rot.T, seen_classes=[0, 1, 2, 3], fallback_scale=20.0, shrinkage=None, re_t=re_id, re_i=re_id, canon_bstats=cb, target_bstats=tb, use_target_stats=False)
    h_tgt = iccv_arm_fit._fit_head_prepared(bridge_mode="conjugate_bayes", partial_cov_mode="marginal_epistemic", use_reanchor=False, protos_full=p0, protos_m=p0 @ q_rot.T, seen_classes=[0, 1, 2, 3], fallback_scale=20.0, shrinkage=None, re_t=re_id, re_i=re_id, canon_bstats=cb, target_bstats=tb, use_target_stats=True)
    assert not torch.allclose(h_can.weights["text"], h_tgt.weights["text"])

    # B2: dev/test rows carry group_id & cluster bootstrap falls back to row resample when <20 clusters
    mk = lambda sp, n_c: [{"uid": f"{sp}_{c}_{i}", "sample_id": f"{sp}_{c}_{i}", "group_id": f"g_{sp}_{c}_{i // 2}", "label": c, "text": f"{sp} {c} {i}", "text_sha256": sha256_bytes(f"{sp}_{c}_{i}".encode()), "image": Path(f"{sp}_{c}_{i}.png"), "image_sha256": sha256_bytes(f"i_{sp}_{c}_{i}".encode())} for c in range(4) for i in range(n_c)]
    ds_b2 = build_stages_from_splits(dataset_name="syn", tr_rows=mk("tr", 8), dev_rows_raw=mk("dv", 4), test_rows_raw=mk("te", 4), class_names=["a", "b", "c", "d"], orig_prompts=["a", "b", "c", "d"], unseen_prompts=["a", "b", "c", "d"], protocol="P4", allow_test=True, seed=11)
    assert all("group_id" in r for r in ds_b2["dev"]) and all("group_id" in r for r in ds_b2["test"])
    y_b = torch.arange(4).repeat(15)
    la, lb = torch.nn.functional.one_hot(y_b, 4).float() * 5.0, torch.nn.functional.one_hot((y_b + 1) % 4, 4).float() * 5.0
    small_cl = [f"c_{i // 6}" for i in range(len(y_b))]  # 10 clusters < 20
    big_cl = [f"c_{i // 2}" for i in range(len(y_b))]    # 30 clusters >= 20
    assert paired_bootstrap_diff(la, lb, y_b, [0, 1, 2, 3], n_resamples=50, seed=11, cluster_ids=small_cl)["estimand"] == "fixed_trained_models_row_resample"
    assert paired_bootstrap_diff(la, lb, y_b, [0, 1, 2, 3], n_resamples=50, seed=11, cluster_ids=big_cl)["estimand"] == "fixed_trained_models_cluster_resample"

    # B3: PAL-RLS completion replacement matches fresh paired PAL within rtol=1e-6
    ut, ui = torch.randn(24, 12, generator=g), torch.randn(24, 12, generator=g)
    yp = torch.arange(4).repeat(6)
    p_rep = PALRLSClassifier(12, 4, lam=1.0, expand_dim=48, seed=11, auto_lam=True)
    p_rep.update(ut, None, yp, ("text",))
    pal_replace_completion(p_rep, {("text",): (ut, None, yp)}, {("text", "image"): (ut, ui, yp)})
    p_ref = PALRLSClassifier(12, 4, lam=1.0, expand_dim=48, seed=11, auto_lam=True)
    p_ref.update(ut, ui, yp, ("text", "image"))
    assert torch.allclose(p_rep.gram, p_ref.gram, rtol=1e-6, atol=1e-10)
    assert torch.allclose(p_rep.rhs, p_ref.rhs, rtol=1e-6, atol=1e-10)
    assert p_rep.n_samples == p_ref.n_samples and p_rep.mod_count == p_ref.mod_count
    assert torch.allclose(p_rep.predict_batch(ut, ui, ("text", "image"), [0, 1, 2, 3]), p_ref.predict_batch(ut, ui, ("text", "image"), [0, 1, 2, 3]), rtol=1e-6, atol=1e-6)

    # B4: spectral_floor_noeq OOF paths skip _equalize_mahalanobis_centroids
    monkeypatch.setattr(sstats, "_equalize_mahalanobis_centroids", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not equalize for spectral_floor_noeq")))
    tau_d = sstats._fit_direct_oof_tau(x_c.double(), y_c, [0, 1, 2, 3], None, True, "spectral_floor_noeq", 1e-3, 3)
    tau_s = sstats._fit_stat_oof_tau({c: x_c[y_c == c].double().mean(0) for c in range(4)}, {c: 16 for c in range(4)}, None, torch.eye(d, dtype=torch.float64), True, "spectral_floor_noeq", 3)
    assert tau_d > 0.0 and tau_s > 0.0

    # B5: collapsed encoder scores < 1.0 when distinct reference embeddings are provided
    collapsed = torch.ones(16, 12)
    ref_distinct = torch.nn.functional.normalize(torch.randn(16, 12, generator=g), dim=-1)
    r_col = eval_retrieval_r1(collapsed, collapsed, ref_t=ref_distinct, ref_i=ref_distinct)
    assert r_col["i2t_r1"] < 0.2 and r_col["t2i_r1"] < 0.2

    # B6: evaluate_arm_all_regimes accepts unseen_prompts
    assert "unseen_prompts" in inspect.signature(evaluate_arm_all_regimes).parameters

    # B7 & B8: _gpu_svd_allowed unified + allow_bf16=False forces float16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _gpu_svd_allowed() is False and _svd_dev().type == "cpu"
    p_hi = MagicMock(); p_hi.total_memory = 80 * (1024 ** 3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i=0: p_hi)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (70 * (1024 ** 3), 80 * (1024 ** 3)))
    monkeypatch.setenv("MNARM_ACTIVE_SLOTS", "6")
    assert _gpu_svd_allowed() is True and _svd_dev().type == "cuda"
    img_p = tmp_path / "b8.png"
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(img_p)
    st_no_bf = PreprocessedTensorStore({"u0": {"uid": "u0", "label": 0, "text": "x", "image": img_p}}, MagicMock(device="cuda", backbone_key="clip_b16"), allow_bf16=False)
    assert st_no_bf.img_dtype == torch.float16


def test_r10_c1_c2_c3_c4_d4_tables_reports_validation_and_reanchor(tmp_path: Path) -> None:
    # C1: TeX col spec matches every row, \textbf{CSS-CT}, (subset) tag, and stale TEST.tex removal
    m_root = tmp_path / "master_c1"
    for pr in ("P1", "P2", "P3", "P4"):
        _write_locked_result(m_root / "dmd/clip_same_bank" / f"clip_b16_{pr.lower()}", ds="dmd", bb="clip_b16", pr=pr, seed=11, split="dev", arms_list=("mean", "tsvm"))
    stale_tex = m_root / "ICCV_ECOSYSTEM_MASTER_TABLE_TEST.tex"
    stale_tex.write_text("STALE", encoding="utf8")
    md_p = write_ecosystem_master_summary(m_root, splits=("dev",))
    assert not stale_tex.exists()
    assert "(subset)" in md_p.read_text(encoding="utf8")
    tex_txt = (m_root / "ICCV_ECOSYSTEM_MASTER_TABLE_DEV.tex").read_text(encoding="utf8")
    assert "**CSS-CT**" not in tex_txt and "\\textbf{CSS-CT}" in tex_txt
    m_spec = re.search(r"\\begin\{tabular\}\{([lcr]+)\}", tex_txt)
    assert m_spec is not None
    n_cols = len(m_spec.group(1))
    data_lines = [ln for ln in tex_txt.splitlines() if ln.endswith("\\\\")]
    assert data_lines and all(ln.count("&") == n_cols - 1 for ln in data_lines)

    # C2: ScienceQA cross-backbone mismatch sets balanced_2b=False & Piece 2A includes b16/siglip
    s2 = tmp_path / "supp_c2"
    for bb, ep in (("clip_b16", 5), ("siglip_b16", 10)):
        for pr in ("P1", "P2", "P3", "P4"):
            p = _write_locked_result(s2 / "multiseed/scienceqa_mm8/seed_11" / f"{bb}_same_bank/{bb}_{pr.lower()}", ds="scienceqa_mm8", bb=bb, pr=pr, seed=11, split="dev")
            doc = json.loads(p.read_text(encoding="utf8"))
            lk = json.loads((p.parent / "RUN_LOCK.json").read_text(encoding="utf8"))
            doc["config"]["epochs"] = ep
            fp = compute_run_fingerprint(doc["config"], lk["dataset_hashes"], git_commit=lk["git_commit"], turbo_kernels=False)
            doc["provenance"]["run_fingerprint"] = lk["run_fingerprint"] = fp
            p.write_text(json.dumps(doc), encoding="utf8")
            (p.parent / "RUN_LOCK.json").write_text(json.dumps(lk), encoding="utf8")
    p2 = summarize_piece2(s2, s2, split_mode="dev")
    assert p2["balanced_2b"] is False
    assert any("scienceqa_cross_backbone_mismatch" in u for u in p2["unbalanced_methods_2b"])
    assert "scaling_b16" in p2 and "scaling_siglip" in p2

    # C3: report renders real disagreement + per-view CSS-Raw + None peak drop + ref arm + no trailing midrule
    rows_d = [{"uid": f"u{i}", "label": i % 2} for i in range(4)]
    mod_l = {f"u{i}": {"label": i % 2, "label_text": i % 2, "label_image": (i + 1) % 2 if i < 2 else i % 2} for i in range(4)}
    dis = evaluate_predictions_by_disagreement({"mean:zero_mnar": {"paired": [0, 1, 0, 1], "image": [0, 1, 0, 1], "text": [0, 1, 0, 1]}}, rows_d, mod_l, [0, 1])
    arm_rec = {
        "cone_drift": {"text": {"theta_deg": 1.0}, "image": {"theta_deg": 1.0}},
        "encoder_preservation": {"unseen_prompt_paired_f1": 0.61, "unseen_prompt_vs_theta0_f1": 0.42, "unseen_prompt_reanchored_f1": 0.58, "retrieval": {"i2t_r1": 0.5}, "retrieval_reanchored": {"i2t_r1": 0.7}},
        "regimes": {
            "raw": {"paired": {"macro_f1": 0.5, "ece": 0.1, "early_recall": 0.4, "late_recall": 0.6}, "summary": {"view3_mean_f1": 0.5}},
            "zero_mnar": {"paired": {"macro_f1": 0.8, "ece": 0.05, "balanced_ece": 0.06, "early_recall": 0.7, "late_recall": 0.8, "per_class_support": {"0": 2}, "per_class_f1": {"0": 0.8}}, "summary": {"view3_mean_f1": 0.75}},
        },
    }
    rep_p = tmp_path / "rep.md"
    render_protocol_report({
        "config": {"dataset": "crisismmd", "backbone": "clip_b16", "protocol": "P4"}, "split": "dev",
        "arms": {"mean": arm_rec},
        "factorial_contrasts": {"readout_css_minus_raw": {"mean": {"paired_f1": 0.3, "macro_f1_by_view": {"text": 0.25, "image": 0.20, "paired": 0.30}}}},
        "label_disagreement_analysis": dis,
        "stage_trajectory": {"summary": {"mean:raw": {"stage1_g1_f1": 0.5, "final_g1_f1": 0.5, "g1_delta_from_stage1_f1": 0.0, "max_g1_peak_drop_f1": None, "max_g1_forgetting_f1": 0.1, "all_cohorts_max_peak_drop_f1": 0.0, "mean_seen_paired_f1": 0.5}}},
    }, rep_p)
    rep_txt = rep_p.read_text(encoding="utf8")
    assert "42.00->58.00 (self 61.00)" in rep_txt and "total=4, agree=2, cross_disagree=2" in rep_txt
    assert "+25.00 | +20.00 | +30.00" in rep_txt and "`mean:zero_mnar` Paired" in rep_txt
    sb_out = tmp_path / "sb_c3"
    write_same_bank_suite_outputs({"backbone": "clip_b16", "dataset": "dmd"}, {"P4": {"config": {"backbone": "clip_b16", "dataset": "dmd", "protocol": "P4"}, "arms": {"mean": arm_rec}}}, sb_out)
    sb_tex = (sb_out / "ICCV_SAME_BANK_clip_b16_TABLE.tex").read_text(encoding="utf8")
    assert "\\midrule\n\\bottomrule" not in sb_tex

    # C4: provenance_lock_mismatch + factorial text_source_mode & expanded test_exposure_ledger
    p_c4 = _write_locked_result(tmp_path / "c4_val/clip_b16_p4", ds="dmd", bb="clip_b16", pr="P4", seed=11, split="dev")
    d_c4 = json.loads(p_c4.read_text(encoding="utf8"))
    l_c4 = json.loads((p_c4.parent / "RUN_LOCK.json").read_text(encoding="utf8"))
    d_c4["provenance"]["gpu_name"] = "GPU_A"
    l_c4["gpu_name"] = "GPU_B"
    errs_c4 = verify_v4_protocol_artifact(d_c4, l_c4, expected_split="dev")
    assert "provenance_lock_mismatch:gpu_name" in errs_c4

    aud_c4 = tmp_path / "aud_c4"
    (aud_c4 / "ICCV_ECOSYSTEM_MASTER_TABLE_TEST.tex").parent.mkdir(parents=True, exist_ok=True)
    (aud_c4 / "ICCV_ECOSYSTEM_MASTER_TABLE_TEST.tex").write_text("% test", encoding="utf8")
    (aud_c4 / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json").write_text(json.dumps({"split_mode": "test"}), encoding="utf8")
    fa = audit_dev_factorial_sources([aud_c4])
    assert fa["test_exposure_ledger"][0]["test_reports_present"] == 1
    assert fa["test_exposure_ledger"][0]["master_summary_has_test"] is True

    # D4: SigLIP post_pool_orthogonal reports extra_params == d * d
    d_sig = 12
    class _SigStub:
        device, is_siglip = "cpu", True
        def __init__(self) -> None:
            self.clip = nn.Module()
            self.clip.get_image_features = lambda pixel_values: pixel_values.float()
    op = fit_canonical_reanchor(torch.eye(d_sig), -torch.eye(d_sig), anchor_weight=0.01)
    chk = verify_projection_weight_fold(_SigStub(), "image", op, {"pixel_values": torch.randn(4, d_sig)})
    assert chk["fold_mode"] == "post_pool_orthogonal" and chk["extra_params"] == d_sig * d_sig


def test_r10_hf_gated_auth_and_drive_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import io
    import urllib.error
    import mnarm.data.archive_ops as aops

    monkeypatch.delenv("HF_TOKEN", raising=False)
    rev = "a" * 40
    payload = b"cached-content"
    blob_id = hashlib.sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest()
    meta_resp = json.dumps({
        "sha": rev,
        "gated": "auto",
        "siblings": [{"rfilename": "bench.json", "size": len(payload), "blobId": blob_id}],
    }).encode("utf8")

    class _Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *_a): self.close()

    monkeypatch.setattr(aops.urllib.request, "urlopen", lambda req, timeout=60: _Resp(meta_resp))
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        aops.hf_lfs_batch_download("org/gated-ds", rev, ["bench.json"], tmp_path)

    # Already cached locally -> gated check must not block
    (tmp_path / "bench.json").write_bytes(payload)
    aops.hf_lfs_batch_download("org/gated-ds", rev, ["bench.json"], tmp_path)

    # HTTP 401 on info endpoint raises clear RuntimeError mentioning HF_TOKEN
    def _raise_401(req, timeout=60):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(aops.urllib.request, "urlopen", _raise_401)
    with pytest.raises(RuntimeError, match="Hugging Face access denied"):
        aops.hf_lfs_batch_download("org/private-ds", rev, ["bench.json"], tmp_path / "empty")

    # Generated Colab notebooks check mounted Drive folder, guard unlink to /content, and use tarfile filter="data"
    root = Path(__file__).resolve().parents[1]
    for nb_name in ("ICCV_FullMatrix_PartA_ColabWeb.ipynb", "ICCV_FullMatrix_PartB_ColabWeb.ipynb", "ICCV_Supplementary_3Piece_ColabWeb.ipynb", "ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb"):
        nb_src = "\n".join("".join(c.get("source", [])) for c in json.loads((root / "colab" / nb_name).read_text(encoding="utf8"))["cells"])
        assert "mnarm_iccv_datasets" in nb_src
        assert 'arc.parent == Path("/content")' in nb_src or 'archive_path.parent == Path("/content")' in nb_src
        assert "data_filter" in nb_src
        assert "tf.extractall(SEQ_DIR)" not in nb_src


def test_r10_speed_optimizations_exact_equivalence() -> None:
    from mnarm.eval.metrics import measure_cone_drift
    from mnarm.methods.l_mnar import compute_per_tower_ce_loss, compute_standard_ce_loss, tower_support_propensity_loss
    from mnarm.methods.reanchor import fit_canonical_reanchor
    from mnarm.methods.spherical_stats import _identity_anchored_procrustes, _procrustes_apply_centered

    g = torch.Generator().manual_seed(19)
    d, k = 128, 6
    src = torch.nn.functional.normalize(torch.randn(k, d, generator=g), dim=-1)
    dst = torch.nn.functional.normalize(torch.randn(k, d, generator=g), dim=-1)
    # 1. Thin-QR Procrustes matches full dense SVD to 1e-9
    r_fast, sm, dm = _identity_anchored_procrustes(src, dst, anchor_weight=1.0)
    sc, dc = src.double() - sm, dst.double() - dm
    alpha = 1.0 * max(float(k) / float(d), 1e-3)
    u_ref, _, vh_ref = torch.linalg.svd(alpha * torch.eye(d, dtype=torch.float64) + dc.T @ sc, full_matrices=False)
    r_ref = u_ref @ vh_ref
    assert torch.allclose(r_fast, r_ref, atol=1e-9, rtol=1e-9)
    v = torch.randn(d, dtype=torch.float64, generator=g)
    rv_fast, dm2 = _procrustes_apply_centered(src, dst, v, anchor_weight=1.0)
    assert torch.allclose(rv_fast, r_ref @ (v - sm), atol=1e-9, rtol=1e-9) and torch.allclose(dm2, dm)

    # 2. Thin-QR fit_canonical_reanchor matches full dense SVD
    op = fit_canonical_reanchor(dst, src, anchor_weight=0.05)
    eff = 0.05 * max(float(k) / float(d), 1e-2)
    u_r, _, vh_r = torch.linalg.svd(eff * torch.eye(d, dtype=torch.float64) + dst.double().T @ src.double(), full_matrices=False)
    assert torch.allclose(op["q_mat"], (u_r @ vh_r).float(), atol=1e-6, rtol=1e-5)

    # 3. Zero-sync losses match exact analytical values including unsupported & empty-support batches
    z = torch.randn(6, 4, requires_grad=True)
    y_mix = torch.tensor([0, 2, 1, 3, 2, 0])
    l_supp = tower_support_propensity_loss(z, y_mix, [0, 1, 2, 3], [0, 2], {0: 0.5, 2: 1.0})
    z_exp = z[torch.tensor([0, 1, 4, 5])][:, torch.tensor([0, 2])] + torch.log(torch.tensor([0.5, 1.0]))
    l_ref = torch.nn.functional.cross_entropy(z_exp, torch.tensor([0, 1, 1, 0]))
    assert torch.allclose(l_supp, l_ref, atol=1e-6)
    l_empty = tower_support_propensity_loss(z, torch.tensor([1, 3, 99, -1, 1, 3]), [0, 1, 2, 3], [0, 2], {0: 0.5, 2: 1.0})
    assert float(l_empty.item()) == 0.0 and l_empty.requires_grad
    p0 = torch.nn.functional.normalize(torch.randn(4, 16, generator=g), dim=-1)
    ft, fi = torch.randn(4, 16, generator=g), torch.randn(4, 16, generator=g)
    assert float(compute_per_tower_ce_loss({"text": ft, "image": fi}, p0, 10.0, torch.tensor([0, 1, 2, 3]), [0, 1, 2, 3]).item()) > 0.0
    assert float(compute_standard_ce_loss({"text": ft, "image": fi}, p0, 10.0, torch.tensor([0, 1, 2, 3]), [0, 1, 2, 3]).item()) > 0.0

    # 4. Gram eigvalsh cone drift matches svdvals top1_ev
    from mnarm.models.vlm import l2_normalize
    u0 = torch.nn.functional.normalize(torch.randn(40, 32, generator=g), dim=-1)
    um = torch.nn.functional.normalize(u0 + 0.15 * torch.randn(40, 32, generator=g), dim=-1)
    cd = measure_cone_drift(um, u0)
    s2 = torch.linalg.svdvals(l2_normalize(um).double() - l2_normalize(u0).double()).square()
    assert abs(cd["top1_ev"] - float((s2[0] / s2.sum()).item())) < 1e-12


def test_r10_fast_svd_all_seven_mergers_and_lmnar_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    from mnarm.methods import iterative_merging as im, subspace_merging as sm
    from mnarm.methods.merging import merge_task_deltas

    gen = torch.Generator().manual_seed(123)
    d = 256
    deltas = [
        {
            k: 2.0 * ((torch.randn(d, 8, generator=gen) * 0.03) @ (torch.randn(8, d, generator=gen) * 0.03))
            for k in ("text_model.l0.q_proj", "vision_model.l0.v_proj")
        }
        for _ in range(4)
    ]
    svd_methods = ("tsvm", "iso_c", "iso_cts", "knots", "opcm", "dop", "dc_lora")
    fast_out = {m: merge_task_deltas(deltas, m, rank_per_task=8) for m in svd_methods}

    dense_svd = lambda mat, rank_hint=32, oversample=16: torch.linalg.svd(mat, full_matrices=False)
    monkeypatch.setattr(im, "_fast_svd", dense_svd)
    monkeypatch.setattr(sm, "_fast_svd", dense_svd)
    ref_out = {m: merge_task_deltas(deltas, m, rank_per_task=8) for m in svd_methods}
    monkeypatch.undo()

    for m in svd_methods:
        for k in fast_out[m]:
            a, b = fast_out[m][k], ref_out[m][k]
            rel = (a - b).norm().item() / max(b.norm().item(), 1e-12)
            assert rel < 1e-4, f"{m}[{k}] rel_diff={rel:.3e}"

    # Full-rank 256x256 automatically falls back to dense SVD; zero matrix handled cleanly
    full_m = torch.randn(d, d, generator=gen) * 0.05
    _, s_full, _ = im._fast_svd(full_m, rank_hint=8)
    assert s_full.numel() == d
    _, s_zero, _ = im._fast_svd(torch.zeros(d, d), rank_hint=8)
    assert s_zero.numel() == d and float(s_zero.max().item()) == 0.0

    # _lmnar_matches_tower_ce: True for uniform paired/unimodal support, False under MNAR or unequal propensity
    paired_st1 = [{"label": c, "mask": ["text", "image"]} for c in (0, 0, 1, 1)]
    unimod_st1 = [{"label": c, "mask": ["text"]} for c in (0, 0, 1, 1)]
    mnar_st2 = paired_st1 + [{"label": 2, "mask": ["text"]}, {"label": 3, "mask": ["image"]}]
    part_st2 = paired_st1 + [{"label": 2, "mask": ["text", "image"]}, {"label": 2, "mask": ["text"]}]
    assert sb_mod._lmnar_matches_tower_ce(paired_st1, paired_st1, [0, 1]) is True
    assert sb_mod._lmnar_matches_tower_ce(unimod_st1, unimod_st1, [0, 1]) is True
    assert sb_mod._lmnar_matches_tower_ce(mnar_st2, mnar_st2, [0, 1, 2, 3]) is False
    assert sb_mod._lmnar_matches_tower_ce(part_st2, part_st2, [0, 1, 2]) is False
