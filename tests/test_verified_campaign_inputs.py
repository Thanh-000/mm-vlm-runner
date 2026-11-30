import json
from types import SimpleNamespace

import pytest

from mnarm.runners import iccv_same_bank
from mnarm.runners.iccv_same_bank import _is_v21_valid
from mnarm.runners.iccv_supp_fmt import collect_proto_jsons
from mnarm.runners.iccv_supplementary import _collect_seeded_jsons, write_supplementary_suite
from mnarm.runners.provenance_audit import verify_v4_protocol_artifact
from tests.test_v4_round6_completeness_and_restore_audit import _write_locked_result


def test_collector_checks_config_against_saved_fingerprint(tmp_path):
    path = _write_locked_result(tmp_path / "clip_b16_p1")
    assert collect_proto_jsons(tmp_path, "test")
    doc = json.loads(path.read_text())
    doc["config"]["epochs"] = 50
    path.write_text(json.dumps(doc))
    rejected = []
    assert not collect_proto_jsons(tmp_path, "test", rejected_out=rejected)
    assert "run_fingerprint_recompute_mismatch" in rejected[0]


def test_full_resume_rejects_missing_mergers(tmp_path):
    path = _write_locked_result(tmp_path, arms_list=("seq_magmax", "seq_tower_ce", "theta0_frozen"))
    assert _is_v21_valid(path) is None


def test_scaling_sources_preserve_ledgers_and_reject_conflicts(tmp_path):
    root = tmp_path / "multiseed"
    for ds in ("dmd", "crisismmd"):
        _write_locked_result(root / ds / "seed_11/clip_b16_p1", ds=ds)
    ledger = {}
    cells = _collect_seeded_jsons(tmp_path, "test", provenance_ledger_out=ledger)
    assert len(cells) == 2
    assert len(ledger["multiseed:seed_11"]) == 2
    path = _write_locked_result(tmp_path / "ood_general/dmd/clip_b16_p1")
    assert len(_collect_seeded_jsons(tmp_path, "test")) == 2
    doc = json.loads(path.read_text())
    doc["arms"]["mean"]["regimes"]["raw"]["paired"]["macro_f1"] = 0.01
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Conflicting"):
        _collect_seeded_jsons(tmp_path, "test")


def test_validator_uses_actual_default_order_and_exact_rate(tmp_path):
    path = _write_locked_result(tmp_path, seed=22)
    doc = json.loads(path.read_text())
    del doc["config"]["class_order_seed"]
    doc["config"]["mnar_missing_rate"] = 0.504
    errors = verify_v4_protocol_artifact(doc, None, expected_split="test", expected_class_order_seed=22,
                                        expected_rate_pct=50, require_lock_and_provenance=False)
    assert "class_order_seed_mismatch:11!=22" in errors and "rate_mismatch!=50" in errors


def test_empty_supplement_drops_stale_derived_outputs(tmp_path):
    stem = tmp_path / "ICCV_SUPP_PIECE3_MNAR_SWEEP"
    stem.with_suffix(".md").write_text("OLD COMPARISON")
    stem.with_suffix(".tex").write_text("OLD TABLE")
    fig = tmp_path / "figures/fig_mnar_severity_sweep.png"
    fig.parent.mkdir()
    fig.touch()
    md = write_supplementary_suite(tmp_path)
    assert "OLD COMPARISON" not in md.read_text(encoding="utf8")
    assert not any(p.exists() for p in (stem.with_suffix(".md"), stem.with_suffix(".tex"), fig))


def test_confirmatory_run_requires_verified_test_output(tmp_path, monkeypatch):
    contract = {"test": [], "hashes": {}, "orig_prompts": [], "unseen_prompts": []}
    monkeypatch.setattr(iccv_same_bank, "load_benchmark_contracts", lambda *args, **kw: contract)
    monkeypatch.setattr(iccv_same_bank, "run_single_protocol_same_bank", lambda *args, **kw: {})
    opts = dict(protocols=["P4"], confirm_freeze=True, write_suite=False,
                vlm=SimpleNamespace(encode_prompts=lambda prompts: []), store=object())
    cfg = {"backbone": "clip_b16"}
    with pytest.raises(ValueError, match="nonempty test split"):
        iccv_same_bank.run_iccv_same_bank(cfg, tmp_path, tmp_path, tmp_path, **opts)
    contract["test"].append({"uid": "test1"})
    with pytest.raises(RuntimeError, match="confirmatory test result"):
        iccv_same_bank.run_iccv_same_bank(cfg, tmp_path, tmp_path, tmp_path, **opts)
