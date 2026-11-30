import json

import pytest

from mnarm.core.determinism import compute_run_fingerprint
from mnarm.data.replay_and_hashes import compute_contract_hashes
from mnarm.runners.iccv_master_table import write_ecosystem_master_summary
from mnarm.runners.iccv_supplementary import _summarize_piece3
from tests.test_v4_round6_completeness_and_restore_audit import _write_locked_result


def test_exposure_hash_tracks_observations_independently_of_modality():
    def hashes(uids, mask, rate):
        records = [{"uid": u, "label": 0, "mask": mask} for u in uids]
        stage = {"stage": 1, "new_classes": [0], "fit": records, "calibration_latest_views": []}
        return compute_contract_hashes([], [], [], [stage], {}, {"mnar_missing_rate": rate})

    paired = hashes(["a", "b"], ["text", "image"], 0)
    masked = hashes(["a", "b"], ["text"], 1)
    assert paired["stage_contract_sha256"] != masked["stage_contract_sha256"]
    key = "exposure_schedule_sha256"
    assert paired[key] == masked[key]
    for changed in (["b", "a"], ["a", "c"], ["a", "b", "b"]):
        assert hashes(changed, ["text"], 1)[key] != masked[key]


def _save(path, doc, exposure=None):
    lock_path = path.parent / "RUN_LOCK.json"
    lock = json.loads(lock_path.read_text())
    hashes = lock["dataset_hashes"]
    if exposure is not None:
        hashes["exposure_schedule_sha256"] = doc["provenance"]["exposure_schedule_sha256"] = exposure
    fp = compute_run_fingerprint(doc["config"], hashes, git_commit=lock["git_commit"], turbo_kernels=False)
    lock["run_fingerprint"] = doc["provenance"]["run_fingerprint"] = fp
    path.write_text(json.dumps(doc))
    lock_path.write_text(json.dumps(lock))


def test_master_paired_denominators_missing_ncm_and_unequal_budget(tmp_path):
    for p in ("P1", "P2", "P3", "P4"):
        path = _write_locked_result(tmp_path / "dmd/clip_same_bank" / f"clip_b16_{p.lower()}", pr=p,
                                    arms_list=("tsvm", "seq_magmax", "joint_oracle"))
        doc = json.loads(path.read_text())
        doc["config"]["epochs"] = 5
        for a in ("seq_magmax", "joint_oracle"):
            del doc["arms"][a]["regimes"]["ncm"]
        if p != "P1":
            del doc["arms"]["tsvm"]["regimes"]["cal_bias"]
        _save(path, doc)
    report = write_ecosystem_master_summary(tmp_path)
    data = tmp_path / "ICCV_ECOSYSTEM_MASTER_RESULTS.json"
    row = json.loads(data.read_text())["test"][0]
    assert row["joint_ncm"] is row["seq_mm_ncm"] is None
    assert row["per_method_p1_p4"]["joint_oracle"]["raw"] == 62
    assert row["win_denominators"] == {"raw": 4, "gr_clip": 0, "ncm": 4, "cal_bias": 1}
    assert "1/1 (1/4 pairs)" in report.read_text(encoding="utf8")
    doc["config"]["epochs"] = 50  # P4 only, with a valid individual lock.
    _save(path, doc)
    write_ecosystem_master_summary(tmp_path)
    mixed = json.loads(data.read_text())["test"][0]
    assert not mixed["stream_homogeneous"] and not mixed["is_complete_4_protocols"]
    assert mixed["tsvm_css"] is mixed["wins"] is None
    assert mixed["mismatched_fields"] == ["epochs"]


@pytest.mark.parametrize("difference", [None, "class_order_seed", "seed", "split_seed", "revision",
                                        "lora_rank", "exposure", "missing_exposure"])
def test_sweep_requires_matched_training_and_exposure(tmp_path, difference, monkeypatch):
    monkeypatch.setattr("mnarm.runners.iccv_supplementary.save_mnar_sweep_figure", lambda *args: None)
    for rate in (50, 100):
        for p in ("P3", "P4"):
            path = _write_locked_result(tmp_path / f"dmd/rho_{rate}/clip_b16_same_bank/clip_b16_{p.lower()}",
                                        pr=p, arms_list=("tsvm",))
            doc = json.loads(path.read_text())
            doc["config"]["mnar_missing_rate"] = rate / 100
            exposure = f"ordered-fit-and-cal-{p}"
            if rate == 50:
                if difference == "missing_exposure":
                    exposure = None
                elif difference == "exposure":
                    exposure += "-different-uid"
                elif difference:
                    doc["config"][difference] = 22
            _save(path, doc, exposure)
    result = _summarize_piece3(tmp_path, tmp_path)
    series = result["series"]["TSV-M + CSS-CT (Ours)"]["f1"]
    if difference:
        assert not result["balanced"] and result["n_common_p34"] == 0
        assert series == [None, None]
        field = "exposure_schedule_sha256" if "exposure" in difference else difference
        assert any(field in reason for reason in result["unbalanced_methods"])
    else:
        assert result["balanced"] and result["n_common_p34"] == 2
        assert series == [77, 77]
