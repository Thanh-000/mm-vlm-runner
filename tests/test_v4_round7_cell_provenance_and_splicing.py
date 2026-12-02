"""Round-7 audit regression tests blocking run cloning, partial-method averaging, cross-backbone splicing, renamed splits, disjoint intersections, and log conflicts."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pytest

from mnarm.core.determinism import compute_run_fingerprint
from mnarm.runners.iccv_report import write_ecosystem_master_summary, write_same_bank_suite_outputs
from mnarm.runners.iccv_supp_fmt import collect_proto_jsons
from mnarm.runners.iccv_supp_piece1 import summarize_piece1
from mnarm.runners.iccv_supplementary import write_supplementary_suite
from mnarm.runners.provenance_audit import audit_artifact_sources, restore_checkpoint_zips_safe


def _write_cell(
    cell_dir: Path,
    *,
    ds: str = "dmd",
    bb: str = "clip_b16",
    pr: str = "P1",
    seed: int = 11,
    split: str = "test",
    arm_scores: dict[str, dict[str, float]] | None = None,
    lr: float = 0.001,
    rid_override: str | None = None,
    stage_sha_override: str | None = None,
) -> dict[str, Any]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    rid = rid_override or f"rid_{ds}_{bb}_{pr}_{seed}_{split}"
    dh = {"dataset_manifest_sha256": f"m_{ds}", "stage_contract_sha256": stage_sha_override or f"s_{ds}_{pr}_{seed}"}
    cfg = {"dataset": ds, "backbone": bb, "protocol": pr, "seed": seed, "split_seed": 11, "lr": lr, "class_order_seed": seed, "mnar_missing_rate": 1.0, "allow_test": (split == "test")}
    fp = compute_run_fingerprint(cfg, dh, git_commit="c_r7", turbo_kernels=False)
    arms_in = arm_scores or {"tsvm": {"raw": 0.65, "ncm": 0.68, "cal_bias": 0.72, "zero_mnar": 0.77}}
    arms_payload = {
        arm: {
            "regimes": {
                rg: {"paired": {"macro_f1": sc, "early_recall": sc}, "summary": {"view3_mean_f1": sc}}
                for rg, sc in regs.items()
            }
        }
        for arm, regs in arms_in.items()
    }
    doc = {
        "schema": "mnarm-iccv-protocol-v4",
        "split": split,
        "config": cfg,
        "provenance": {"run_id": rid, "run_fingerprint": fp, "git_commit": "c_r7", "code_tree_sha256": "code_r7", **dh},
        "arms": arms_payload,
    }
    fn = "ICCV_PROTOCOL_TEST_RESULTS.json" if split == "test" else "ICCV_PROTOCOL_RESULTS.json"
    (cell_dir / fn).write_text(json.dumps(doc), encoding="utf8")
    (cell_dir / "RUN_LOCK.json").write_text(json.dumps({
        "schema": "mnarm-run-lock-v2", "status": "completed", "allow_test": (split == "test"),
        "completed_splits": [split], "run_id": rid, "run_fingerprint": fp,
        "git_commit": "c_r7", "code_tree_sha256": "code_r7", "dataset_hashes": dh,
    }), encoding="utf8")
    return doc


def test_r7_1_master_table_blocks_cloned_p1_across_p1_p4_dirs(tmp_path: Path) -> None:
    eco = tmp_path / "eco"
    sdir = eco / "dmd" / "clip_same_bank"
    _write_cell(sdir / "clip_b16_p1", ds="dmd", bb="clip_b16", pr="P1", arm_scores={"tsvm": {"zero_mnar": 0.77, "raw": 0.60}})
    for pr in ("P2", "P3", "P4"):
        shutil.copytree(sdir / "clip_b16_p1", sdir / f"clip_b16_{pr.lower()}")

    # Also test forged config.protocol="P2" reusing P1's run_id/stage_sha
    forged_p = sdir / "clip_b16_p2" / "ICCV_PROTOCOL_TEST_RESULTS.json"
    d_f = json.loads(forged_p.read_text(encoding="utf8"))
    d_f["config"]["protocol"] = "P2"
    forged_p.write_text(json.dumps(d_f), encoding="utf8")

    md = write_ecosystem_master_summary(eco)
    res = json.loads((eco / "ICCV_ECOSYSTEM_MASTER_RESULTS.json").read_text(encoding="utf8"))
    row = res["test"][0]
    assert row["n_protocols"] == 1
    assert row["coverage"] == "1/4 protocol (P1)"
    assert row["is_complete_4_protocols"] is False
    assert row["tsvm_css"] is None and row["css_ct"] is None
    assert len(res["unverified_artifacts"]) >= 3
    assert "1/4 protocol (P1)" in md.read_text(encoding="utf8")
    assert "77.00" not in md.read_text(encoding="utf8")

    # Same-bank report must also withhold Mean when per_proto clones P1's run_id across P1..P4
    p1_doc = json.loads((sdir / "clip_b16_p1" / "ICCV_PROTOCOL_TEST_RESULTS.json").read_text(encoding="utf8"))
    sb_out = write_same_bank_suite_outputs(
        {"dataset": "dmd", "backbone": "clip_b16"},
        {"P1": p1_doc, "P2": {**p1_doc, "config": {**p1_doc["config"], "protocol": "P2"}}, "P3": {**p1_doc, "config": {**p1_doc["config"], "protocol": "P3"}}, "P4": {**p1_doc, "config": {**p1_doc["config"], "protocol": "P4"}}},
        tmp_path / "sb_clone", split_name="test",
    )
    assert sb_out["is_complete_4_protocols"] is False
    assert sb_out["per_method_p1_p4"]["tsvm"]["zero_mnar"] is None


def test_r7_2_per_method_readout_coverage_allows_mean_4of4_blocks_tsvm_1of4(tmp_path: Path) -> None:
    eco = tmp_path / "eco"
    sdir = eco / "dmd" / "clip_same_bank"
    per_proto: dict[str, dict[str, Any]] = {}
    for pr in ("P1", "P2", "P3", "P4"):
        scores: dict[str, dict[str, float]] = {"mean": {"raw": 0.50, "ncm": 0.55, "cal_bias": 0.58, "zero_mnar": 0.60}}
        if pr == "P1":
            scores["tsvm"] = {"raw": 0.65, "ncm": 0.70, "cal_bias": 0.72, "zero_mnar": 0.75}
        per_proto[pr] = _write_cell(sdir / f"clip_b16_{pr.lower()}", ds="dmd", bb="clip_b16", pr=pr, arm_scores=scores)

    md = write_ecosystem_master_summary(eco)
    res = json.loads((eco / "ICCV_ECOSYSTEM_MASTER_RESULTS.json").read_text(encoding="utf8"))
    row = res["test"][0]
    assert row["tsvm_css"] is None
    assert row["css_ct"] is None  # pooled merge-suite withheld because tsvm lacks P2..P4
    assert row["is_complete_4_protocols"] is False
    assert row["per_method_p1_p4"]["mean"]["zero_mnar"] == 60.0
    assert row["per_method_p1_p4"]["tsvm"]["zero_mnar"] is None
    assert row["method_coverage"]["mean:zero_mnar:macro_f1"] == "4/4 protocol (P1,P2,P3,P4)"
    assert row["method_coverage"]["tsvm:zero_mnar:macro_f1"] == "1/4 protocol (P1)"
    assert row["per_protocol"]["P1"]["tsvm"]["zero_mnar"] == 75.0
    assert "75.00" not in md.read_text(encoding="utf8")

    sb_res = write_same_bank_suite_outputs({"dataset": "dmd", "backbone": "clip_b16"}, per_proto, tmp_path / "sb_mixed", split_name="test")
    assert sb_res["per_method_p1_p4"]["mean"]["zero_mnar"] == 60.0
    assert sb_res["per_method_p1_p4"]["tsvm"]["zero_mnar"] is None
    assert sb_res["method_coverage"]["tsvm:zero_mnar"] == "1/4 protocol (P1)"


def test_r7_3_scienceqa_blocks_cross_backbone_protocol_splicing(tmp_path: Path) -> None:
    supp = tmp_path / "supp"
    ood = supp / "ood_general" / "scienceqa_mm8"
    for pr in ("P1", "P2"):
        _write_cell(ood / "clip_b16_same_bank" / f"clip_b16_{pr.lower()}", ds="scienceqa_mm8", bb="clip_b16", pr=pr, arm_scores={"tsvm": {"raw": 0.45, "ncm": 0.48, "cal_bias": 0.49, "zero_mnar": 0.50}})
    for pr in ("P3", "P4"):
        _write_cell(ood / "siglip_b16_same_bank" / f"siglip_b16_{pr.lower()}", ds="scienceqa_mm8", bb="siglip_b16", pr=pr, arm_scores={"tsvm": {"raw": 0.55, "ncm": 0.58, "cal_bias": 0.59, "zero_mnar": 0.60}})

    write_supplementary_suite(supp)
    res = json.loads((supp / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json").read_text(encoding="utf8"))
    p2 = res["piece2_scaling_ood"]
    assert p2["balanced_2b"] is False
    assert p2["ood_scienceqa"]["tsvm"]["css"] is None
    assert p2["ood_scienceqa"]["tsvm"]["p34_css"] is None
    assert p2["ood_scienceqa_by_stream"]["seed_11:clip_b16"]["tsvm"]["css"] is None
    assert p2["ood_scienceqa_by_stream"]["seed_11:siglip_b16"]["tsvm"]["css"] is None
    md_p2 = (supp / "ICCV_SUPP_PIECE2_SCALING_OOD.md").read_text(encoding="utf8")
    assert "55.00" not in md_p2


def test_r7_4_provenance_audit_quarantines_dev_json_renamed_to_test(tmp_path: Path) -> None:
    cell_dir = tmp_path / "src_a" / "dmd" / "clip_same_bank" / "clip_b16_p1"
    _write_cell(cell_dir, ds="dmd", bb="clip_b16", pr="P1", split="dev")
    (cell_dir / "ICCV_PROTOCOL_RESULTS.json").rename(cell_dir / "ICCV_PROTOCOL_TEST_RESULTS.json")

    audit = audit_artifact_sources([tmp_path / "src_a"])
    assert audit["total_counts"].get("v4_verified", 0) == 0
    assert audit["unverified_count"] == 1
    assert audit["sources"][0]["cells"][0]["status"] == "quarantined_incomplete_or_mismatched"
    assert collect_proto_jsons(tmp_path / "src_a", "test") == {}


def test_r7_5_piece1_disjoint_protocols_across_seeds_sets_is_complete_4_false(tmp_path: Path) -> None:
    ms = tmp_path / "supp" / "multiseed"
    for pr in ("P1", "P2"):
        _write_cell(ms / "dmd" / "seed_11" / "clip_b16_same_bank" / f"clip_b16_{pr.lower()}", ds="dmd", bb="clip_b16", pr=pr, seed=11)
    for pr in ("P3", "P4"):
        _write_cell(ms / "dmd" / "seed_22" / "clip_b16_same_bank" / f"clip_b16_{pr.lower()}", ds="dmd", bb="clip_b16", pr=pr, seed=22)

    p1 = summarize_piece1(ms, tmp_path / "supp")
    assert p1["balanced"] is False
    assert p1["n_common_cells"] == 0
    assert p1["is_complete_4_protocols"] is False
    assert p1["protocol_coverage"] == {"dmd:clip_b16": "0/4 protocol ()"}
    assert p1["union_protocol_coverage"] == {"dmd:clip_b16": "4/4 protocol (P1,P2,P3,P4)"}


def test_r7_6_checkpoint_restore_ignores_differing_job_logs_while_blocking_evidence_conflicts(tmp_path: Path) -> None:
    d_a, d_b = tmp_path / "za_dir", tmp_path / "zb_dir"
    _write_cell(d_a / "multiseed/dmd/seed_11/clip_b16_p1", ds="dmd", bb="clip_b16", pr="P1", seed=11)
    shutil.copytree(d_a, d_b)
    (d_a / "job_p1.log").write_text("colab log line A\n", encoding="utf8")
    (d_b / "job_p1.log").write_text("colab log line B resumed\n", encoding="utf8")

    za, zb = tmp_path / "a.zip", tmp_path / "b.zip"
    for src_d, zp in ((d_a, za), (d_b, zb)):
        with zipfile.ZipFile(zp, "w") as zf:
            for fp in sorted(src_d.rglob("*")):
                if fp.is_file():
                    zf.write(fp, fp.relative_to(src_d).as_posix())

    dst = tmp_path / "restored"
    assert len(restore_checkpoint_zips_safe([za, zb], dst)) == 2
    assert (dst / "multiseed/dmd/seed_11/clip_b16_p1/RUN_LOCK.json").is_file()

    (d_b / "multiseed/dmd/seed_11/clip_b16_p1/RUN_LOCK.json").write_text('{"run_id":"tampered"}', encoding="utf8")
    zb_bad = tmp_path / "b_bad.zip"
    with zipfile.ZipFile(zb_bad, "w") as zf:
        for fp in sorted(d_b.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(d_b).as_posix())
    with pytest.raises(ValueError, match="Zip conflict"):
        restore_checkpoint_zips_safe([za, zb_bad], tmp_path / "restored_bad")


@pytest.mark.parametrize("second_lr,matched", [(0.001, True), (0.003, False)])
def test_multi_seed_table_requires_matched_recipe(tmp_path, second_lr, matched):
    root = tmp_path / "multiseed"
    for seed, lr in ((11, 0.001), (22, second_lr)):
        for pr in ("P1", "P2", "P3", "P4"):
            cell = root / "dmd" / f"seed_{seed}" / f"clip_b16_{pr.lower()}"
            _write_cell(cell, seed=seed, pr=pr, lr=lr)
    summary = summarize_piece1(root, tmp_path)
    assert summary["balanced"] is matched
    if matched:
        assert summary["arms"]["tsvm"]["all_css"] == {"mean": 77.0, "std": 0.0}
    else:
        assert summary["std_status"] == "no_matched_scores"
        assert summary["n_common_cells"] == 0
        assert "all_css" not in summary["arms"]["tsvm"]
        assert any("unmatched_coupled_seed" in reason and "lr" in reason for reason in summary["unbalanced_methods"])


def test_fixed_order_comparison_requires_same_observed_modalities():
    from mnarm.core.determinism import comparison_mismatches

    def record(seed, mask_hash):
        return {"config": {"seed": seed, "split_seed": 11, "class_order_seed": 11, "mnar_missing_rate": 0.5},
                "provenance": {"stage_contract_sha256": str(seed), "exposure_schedule_sha256": "same-uids",
                               "observed_schedule_sha256": mask_hash}}

    pair = [record(11, "same-masks"), record(22, "same-masks")]
    assert comparison_mismatches(pair, axis="fixed_order_seed") == []
    pair[1]["provenance"]["observed_schedule_sha256"] = "different-masks"
    assert comparison_mismatches(pair, axis="fixed_order_seed") == ["fit_cal_schedule"]
