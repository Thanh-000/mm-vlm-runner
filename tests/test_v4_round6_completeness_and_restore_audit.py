"""Regression suite verifying all 8 Round-6 audit fixes without full GPU CrisisMMD runs."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from mnarm.data.crisismmd import CRISISMMD_CLASSES
from mnarm.data.protocol_builder import build_stages_from_splits
from mnarm.data.replay_and_hashes import (
    compute_run_fingerprint,
    is_resume_config_and_lock_valid,
)
from mnarm.runners import iccv_same_bank as sb_mod
from mnarm.runners.iccv_factorial_audit import audit_dev_factorial_sources
from mnarm.runners.iccv_report import write_ecosystem_master_summary
from mnarm.runners.iccv_supp_fmt import collect_proto_jsons, mean_std
from mnarm.runners.iccv_supp_piece1 import summarize_piece1
from mnarm.runners.iccv_supplementary import write_supplementary_suite
from mnarm.runners.iccv_trajectory import record_stage_dev_snapshot
from mnarm.runners.iccv_uid_and_ckpt import compute_theta0_preservation
from mnarm.runners.provenance_audit import restore_checkpoint_zips_safe
from tests.test_v4_hygiene_and_controls import _DummyVLMForV4


def _write_locked_result(
    cell_dir: Path,
    *,
    ds: str = "dmd",
    bb: str = "clip_b16",
    pr: str = "P1",
    seed: int = 11,
    class_order_seed: int | None = None,
    val: float = 0.72,
    split: str = "test",
    code_sha: str = "code_sha_v6",
    git_commit: str = "commit_v6",
    arms_list: tuple[str, ...] = ("mean", "tsvm", "theta0_frozen"),
) -> Path:
    cell_dir.mkdir(parents=True, exist_ok=True)
    cos = seed if class_order_seed is None else class_order_seed
    cfg = {
        "dataset": ds,
        "backbone": bb,
        "protocol": pr,
        "seed": seed,
        "class_order_seed": cos,
        "split_seed": 11,
        "mnar_missing_rate": 1.0,
    }
    dh = {"dataset_manifest_sha256": f"m_{ds}", "stage_contract_sha256": f"s_{ds}_{pr}_{cos}"}
    rid = f"rid_{ds}_{bb}_{pr}_{seed}_{cos}_{split}"
    fp = compute_run_fingerprint(cfg, dh, git_commit=git_commit, turbo_kernels=False)
    arms = {
        a: {
            "regimes": {
                "raw": {"paired": {"macro_f1": val - 0.1, "early_recall": 0.4}, "summary": {"view3_mean_f1": val - 0.1}},
                "ncm": {"paired": {"macro_f1": val - 0.05, "early_recall": 0.5}, "summary": {"view3_mean_f1": val - 0.05}},
                "cal_bias": {"paired": {"macro_f1": val, "early_recall": 0.6}, "summary": {"view3_mean_f1": val}},
                "zero_mnar": {"paired": {"macro_f1": val + 0.05, "early_recall": 0.7}, "summary": {"view3_mean_f1": val + 0.05}},
            }
        }
        for a in arms_list
    }
    res_p = cell_dir / ("ICCV_PROTOCOL_TEST_RESULTS.json" if split == "test" else "ICCV_PROTOCOL_RESULTS.json")
    res_p.write_text(json.dumps({
        "schema": "mnarm-iccv-protocol-v4",
        "split": split,
        "config": cfg,
        "provenance": {"run_id": rid, "run_fingerprint": fp, "git_commit": git_commit, "code_tree_sha256": code_sha, **dh},
        "arms": arms,
    }), encoding="utf8")
    (cell_dir / "RUN_LOCK.json").write_text(json.dumps({
        "schema": "mnarm-run-lock-v2",
        "status": "completed",
        "allow_test": split == "test",
        "completed_splits": [split],
        "run_id": rid,
        "run_fingerprint": fp,
        "git_commit": git_commit,
        "turbo_kernels": False,
        "code_tree_sha256": code_sha,
        "dataset_hashes": dh,
    }), encoding="utf8")
    return res_p


def test_bug1_single_seed_p1_only_withholds_all_p1_p4_and_std_none(tmp_path: Path) -> None:
    ms_root = tmp_path / "supp" / "multiseed"
    cell_dir = ms_root / "dmd" / "seed_11" / "clip_b16_same_bank" / "clip_b16_p1"
    _write_locked_result(cell_dir, ds="dmd", bb="clip_b16", pr="P1", seed=11, val=0.70, split="test")

    m, sd = mean_std([75.0])
    assert m == 75.0 and sd is None

    res = summarize_piece1(ms_root, tmp_path / "supp")
    assert res["balanced"] is False
    assert res["std_estimated"] is False
    assert res["std_status"] == "unestimated_single_seed"
    assert res["is_complete_4_protocols"] is False
    assert res["protocol_coverage"] == {"dmd:clip_b16": "1/4 protocol (P1)"}
    assert "insufficient_groups:1<2" in res["unbalanced_methods"]
    assert "incomplete_protocols:dmd:clip_b16:1/4" in res["unbalanced_methods"]
    assert "all_css" not in res["arms"]["tsvm"]
    assert res["arms"]["tsvm"]["per_protocol"]["P1"]["zero_mnar"]["std"] is None
    assert "dmd:clip_b16:P1" in res["cell_provenance_ledger"]["11"]

    md_txt = (tmp_path / "supp" / "ICCV_SUPP_PIECE1_MULTISEED.md").read_text(encoding="utf8")
    assert "$" not in md_txt
    assert "| `tsvm` | -- | -- | -- | **--** | **--** | -- | -- | **--** |" in md_txt
    assert "1/4 protocol (P1)" in md_txt


def test_bug2_restore_checkpoint_zips_safe_blocks_colliding_run_locks(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    nb_script = (repo_root / "scripts" / "build_iccv_supplementary_colab.py").read_text(encoding="utf8")
    assert "restore_checkpoint_zips_safe" in nb_script
    assert "zin.extractall(" not in nb_script

    z1, z2, z_same = tmp_path / "drive.zip", tmp_path / "legacy.zip", tmp_path / "drive_copy.zip"
    with zipfile.ZipFile(z1, "w") as zf:
        zf.writestr("multiseed/dmd/seed_11/clip_b16_p1/RUN_LOCK.json", '{"run_id": "drive_1"}')
    with zipfile.ZipFile(z_same, "w") as zf:
        zf.writestr("multiseed/dmd/seed_11/clip_b16_p1/RUN_LOCK.json", '{"run_id": "drive_1"}')
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("multiseed/dmd/seed_11/clip_b16_p1/RUN_LOCK.json", '{"run_id": "legacy_2"}')

    dst = tmp_path / "out_ok"
    assert len(restore_checkpoint_zips_safe([z1, z_same], dst)) == 2
    assert "drive_1" in (dst / "multiseed/dmd/seed_11/clip_b16_p1/RUN_LOCK.json").read_text(encoding="utf8")

    with pytest.raises(ValueError, match="Zip conflict"):
        restore_checkpoint_zips_safe([z1, z2], tmp_path / "out_bad")


def test_bug3_subset_3arms_confirm_freeze_emits_test_suite_and_master(tmp_path: Path) -> None:
    syn_dir = tmp_path / "scienceqa_mm8"
    (syn_dir / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for c in range(8):
        for i in range(6):
            rel = f"images/{c}_{i}.png"
            Image.new("RGB", (8, 8), color=((c * 31 + i) % 255, 70, 120)).save(syn_dir / rel)
            rows.append(json.dumps({"uid": f"sq:{c}_{i}", "group_id": f"sg:{c}_{i}", "label": c, "text": f"cls {c} {i}", "image_rel": rel}))
    (syn_dir / "scienceqa_mm8.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")

    class _FullMiniVLM(_DummyVLMForV4):
        def __init__(self, dim: int = 8) -> None:
            super().__init__(dim)
            self.rank, self.alpha = 2, 4

        @torch.no_grad()
        def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
            return torch.eye(self.embed_dim)[: len(prompts)]

        @torch.no_grad()
        def encode_prompts_current(self, prompts: list[str]) -> torch.Tensor:
            return self.encode_prompts(prompts)

        def apply_dense_delta(self, delta: dict[str, torch.Tensor]) -> None:
            self.zero_lora()
            with torch.no_grad():
                for k, m in self.qv_modules.items():
                    w0 = self.base_qv_weights[k]
                    m.base.weight.copy_(w0 + delta[k] if k in delta else w0)

        def extract_lora_delta(self, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            out: dict[str, torch.Tensor] = {}
            for k, m in self.qv_modules.items():
                if f"{k}.lora_a" in state:
                    out[k] = m.scale * (state[f"{k}.lora_b"] @ state[f"{k}.lora_a"])
            return out

    vlm = _FullMiniVLM(8)
    out_dir = tmp_path / "sb_out"
    cfg = {
        "schema": "mnarm-config-v1", "experiment": "test_3arm", "dataset": "scienceqa_mm8",
        "allow_test": False, "backbone": "clip_b16", "model_id": "dummy/clip", "revision": None, "seed": 11,
        "deterministic": True, "device": "cpu", "use_amp": False, "lora_rank": 2, "lora_alpha": 4,
        "epochs": 1, "effective_batch_size": 4, "micro_batch_size": 4, "eval_batch_size": 4,
        "lr": 1e-3, "weight_decay": 0.0, "max_cached_images": 50, "workers": 0, "shrinkage": None,
        "include_mg_clip": False, "arms_subset": ["mean", "tsvm", "theta0_frozen"],
    }
    res_dev = sb_mod.run_iccv_same_bank(cfg, syn_dir, syn_dir, out_dir, protocols=["P1"], vlm=vlm, resume=True, confirm_freeze=True)
    assert res_dev["is_complete_4_protocols"] is False
    assert res_dev["protocol_coverage"] == "1/4 protocol (P1)"
    assert (out_dir / "ICCV_SAME_BANK_clip_b16_TEST_RESULTS.json").is_file()
    res_test = json.loads((out_dir / "ICCV_SAME_BANK_clip_b16_TEST_RESULTS.json").read_text(encoding="utf8"))
    assert res_test["allow_test"] is True and res_test["protocol_coverage"] == "1/4 protocol (P1)"
    assert "P1" in res_test["cell_provenance_ledger"]
    test_md = (out_dir / "ICCV_SAME_BANK_clip_b16_TEST_SUMMARY.md").read_text(encoding="utf8")
    assert "chưa đủ 4 protocol" in test_md and "-- / -- / -- / --" in test_md and "$" not in test_md

    eco_dir = tmp_path / "eco"
    _write_locked_result(eco_dir / "dmd" / "clip_same_bank" / "clip_b16_p1", ds="dmd", bb="clip_b16", pr="P1", seed=11, split="test", arms_list=("mean", "tsvm", "theta0_frozen"))
    m_md = write_ecosystem_master_summary(eco_dir)
    master = json.loads((eco_dir / "ICCV_ECOSYSTEM_MASTER_RESULTS.json").read_text(encoding="utf8"))
    assert len(master["test"]) == 1 and master["test"][0]["coverage"] == "1/4 protocol (P1)"
    assert master["test"][0]["css_ct"] is None and master["test"][0]["tsvm_css"] is None
    assert "1/4 protocol (P1)" in m_md.read_text(encoding="utf8") and "$" not in m_md.read_text(encoding="utf8")


def test_bug4_trajectory_stage1_slice_has_zero_images() -> None:
    tr_r = [
        {"uid": f"tr_{c}_{j}", "sample_id": f"tr_{c}_{j}", "group_id": f"gtr_{c}_{j}", "label": c, "text": f"tr {c}", "text_sha256": f"htr_{c}_{j}", "image": Path(f"itr_{c}_{j}.jpg")}
        for c in range(8) for j in range(6)
    ]
    dev_r = [
        {"uid": f"dv_{c}", "sample_id": f"dv_{c}", "group_id": f"gdv_{c}", "label": c, "text": f"dv {c}", "text_sha256": f"hdv_{c}", "image": Path(f"idv_{c}.jpg")}
        for c in range(8)
    ]
    test_r = [
        {"uid": f"te_{c}", "sample_id": f"te_{c}", "group_id": f"gte_{c}", "label": c, "text": f"te {c}", "text_sha256": f"hte_{c}", "image": Path(f"ite_{c}.jpg")}
        for c in range(8)
    ]
    ds = build_stages_from_splits(
        dataset_name="crisismmd", tr_rows=tr_r, dev_rows_raw=dev_r, test_rows_raw=test_r,
        class_names=CRISISMMD_CLASSES, orig_prompts=CRISISMMD_CLASSES, unseen_prompts=CRISISMMD_CLASSES,
        protocol="P1", allow_test=False, seed=11, class_order_seed=11,
    )
    assert int(ds["stages"][0]["stage"]) == 1
    assert [int(st["stage"]) for st in ds["stages"]] == [1, 2, 3, 4]
    st_i = 1
    stages_upto = [st for st in ds["stages"] if int(st["stage"]) <= st_i]
    img_obs = [r for st in stages_upto for r in st["fit"] if "image" in r["mask"]]
    assert len(stages_upto) == 1 and img_obs == []
    with pytest.raises(ValueError, match="stage_idx"):
        record_stage_dev_snapshot(
            stage_idx=5, seen_so_far=[0, 1], old_classes=[], ds=ds,
            vlm=None, store=None, exp_deltas=[], bank=None,
            seq_ft_state={}, seq_bank=None, seq_tce_state={}, seq_lmnar_state={}, seq_lmnar_bank=None,
            seq_rep_state=None, mg_state=None, mg_heads=None,
            cal_recs_t=[], protos_full=torch.zeros(8, 4),
            dev_cache={}, eff_eval_bs=4, use_amp=False, shrinkage=None,
        )


def test_bug5_factorial_audit_quarantines_spoofed_v4_and_deduplicates(tmp_path: Path) -> None:
    good_dir, dup_dir, bad_dir = tmp_path / "src_good", tmp_path / "src_dup", tmp_path / "src_bad"
    _write_locked_result(good_dir / "c1", ds="dmd", bb="clip_b16", pr="P4", seed=11, val=0.80, split="dev", arms_list=("tsvm", "mean"))
    _write_locked_result(dup_dir / "c1", ds="dmd", bb="clip_b16", pr="P4", seed=11, val=0.80, split="dev", arms_list=("tsvm", "mean"))
    bad_p = _write_locked_result(bad_dir / "c1", ds="dmd", bb="clip_b16", pr="P4", seed=22, val=0.90, split="dev", arms_list=("tsvm", "mean"))
    bad_d = json.loads(bad_p.read_text(encoding="utf8"))
    bad_d["provenance"]["run_id"] = "tampered_run_id"
    bad_p.write_text(json.dumps(bad_d), encoding="utf8")

    audit = audit_dev_factorial_sources([good_dir, dup_dir, bad_dir], raise_on_conflict=True)
    assert audit["duplicate_cells_skipped"] == 1
    assert len(audit["quarantined_unverified_v4"]) == 1
    assert audit["tiers"]["v4_verified"]["n_dev_cells"] == 1


def test_conflicting_factorial_cells_exclude_both_sources(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for src, val in ((a, 0.1), (b, 0.9)):
        _write_locked_result(src / "c1", ds="dmd", bb="clip_b16", pr="P4", seed=11, val=val, split="dev", arms_list=("mean",))
    for paths in ([a, b], [b, a]):
        with pytest.raises(ValueError, match="Conflicting duplicate"):
            audit_dev_factorial_sources(paths)
        audit = audit_dev_factorial_sources(paths, raise_on_conflict=False)
        assert audit["tiers"]["v4_verified"]["n_dev_cells"] == 0
        assert audit["conflicting_cells_excluded"] == [["a::c1", "b::c1"]]
        assert not audit["missing_diagnostics"]


def test_bug6_code_tree_sha256_tampering_rejected_by_resume_and_collect(tmp_path: Path) -> None:
    res_p = _write_locked_result(tmp_path / "clip_b16_p1", ds="dmd", bb="clip_b16", pr="P1", seed=11, val=0.75, split="test", code_sha="live_code_sha")
    lk_p = res_p.parent / "RUN_LOCK.json"
    d_loaded = json.loads(res_p.read_text(encoding="utf8"))
    cfg, prov = d_loaded["config"], d_loaded["provenance"]
    dh = json.loads(lk_p.read_text(encoding="utf8"))["dataset_hashes"]

    assert is_resume_config_and_lock_valid(cfg, cfg, dh, lk_p, cached_provenance=prov, expected_split="test", expected_git_commit="commit_v6", expected_turbo=False, expected_code_tree_sha256="live_code_sha") is True
    assert is_resume_config_and_lock_valid(cfg, cfg, dh, lk_p, cached_provenance=prov, expected_split="test", expected_git_commit="commit_v6", expected_turbo=False, expected_code_tree_sha256="tampered_sha") is False

    unv: list[str] = []
    assert collect_proto_jsons(tmp_path, split_name="test", expected_code_tree_sha256="tampered_sha", unverified_out=unv) == {}
    assert any("lock_or_provenance_invalid" in u for u in unv)


def test_bug7_fixed_order_stability_included_in_supplementary_master(tmp_path: Path) -> None:
    supp = tmp_path / "supp"
    for s in (11, 22):
        for pr in ("P1", "P2", "P3", "P4"):
            _write_locked_result(supp / "fixed_order_stability" / "dmd" / f"seed_{s}" / "clip_b16_same_bank" / f"clip_b16_{pr.lower()}", ds="dmd", bb="clip_b16", pr=pr, seed=s, class_order_seed=11, val=0.76, split="test")

    master_md = write_supplementary_suite(supp)
    master = json.loads((supp / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json").read_text(encoding="utf8"))
    assert "piece1b_fixed_order_stability" in master
    assert master["piece1b_fixed_order_stability"]["seeds"] == [11, 22]
    assert master["piece1b_fixed_order_stability"]["balanced"] is True
    assert (supp / "ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY.md").is_file()
    assert "Piece 1B: Fixed Class-Order Stability" in master_md.read_text(encoding="utf8")

    # Seed 33 with drifting class_order_seed=33 must be rejected and flagged with 0 accepted cells
    _write_locked_result(supp / "fixed_order_stability" / "dmd" / "seed_33" / "clip_b16_same_bank" / "clip_b16_p1", ds="dmd", bb="clip_b16", pr="P1", seed=33, class_order_seed=33, val=0.99, split="test")
    write_supplementary_suite(supp)
    master_bad = json.loads((supp / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json").read_text(encoding="utf8"))
    p1b_bad = master_bad["piece1b_fixed_order_stability"]
    assert p1b_bad["per_seed_counts"]["33"] == 0
    assert any("class_order_seed_mismatch:33!=11" in r for r in p1b_bad["rejected_artifacts"])
    assert p1b_bad["balanced"] is False


def test_bug8_theta0_preservation_exact_regardless_of_drifted_mean_arm() -> None:
    torch.manual_seed(42)
    e0_t = torch.nn.functional.normalize(torch.randn(16, 8), dim=-1)
    e0_i = e0_t.clone()
    unseen_p = e0_t[:8].clone()
    y = torch.arange(16) % 8
    pres = compute_theta0_preservation(e0_t, e0_i, y, unseen_p, list(range(8)), [0, 1, 2, 3], [4, 5, 6, 7], scale=20.0)
    assert pres["retrieval"]["i2t_r1"] == 1.0
    assert pres["retrieval_reanchored"]["t2i_r1"] == 1.0
    assert pres["unseen_prompt_paired_f1"] == pres["unseen_prompt_reanchored_f1"]
