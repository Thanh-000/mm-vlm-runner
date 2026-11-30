"""Round-3 audit tests: dev-default notebooks, edited-lock attack, schema/seed guards, 730 UIDs, & stage trajectory."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest
import torch
from PIL import Image

from mnarm.runners.iccv_report import SEQ_ORACLE_ARMS
from mnarm.methods import ALL_MERGE_METHODS
from mnarm.core.determinism import compute_run_fingerprint
from mnarm.data.crisismmd import CRISISMMD_CLASSES
from mnarm.data.protocol_builder import build_stages_from_splits
from mnarm.data.tensor_store import PreprocessedTensorStore
from mnarm.models.vlm import l2_normalize
from mnarm.runners.iccv_same_bank import _is_v21_valid, run_single_protocol_same_bank
from mnarm.runners.iccv_supp_fmt import collect_proto_jsons
from mnarm.runners.iccv_supplementary import _summarize_piece1
from tests.test_v4_hygiene_and_controls import _DummyVLMForV4


def test_notebooks_default_dev_only_and_no_test_image_unlink() -> None:
    repo = Path(__file__).resolve().parents[1]
    for nb_name in (
        "ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb",
        "ICCV_FullMatrix_PartA_ColabWeb.ipynb",
        "ICCV_FullMatrix_PartB_ColabWeb.ipynb",
        "ICCV_Supplementary_3Piece_ColabWeb.ipynb",
    ):
        nb = json.loads((repo / "colab" / nb_name).read_text(encoding="utf8"))
        c1 = "".join(nb["cells"][1]["source"])
        assert "CONFIRM_FREEZE_TEST = False" in c1, f"{nb_name} must default CONFIRM_FREEZE_TEST = False"
    same_nb = json.loads((repo / "colab" / "ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb").read_text(encoding="utf8"))
    c3 = "".join(same_nb["cells"][3]["source"])
    assert ".unlink()" not in c3 or "test_only" not in c3


def test_edited_lock_and_interrupted_run_resume_attacks_blocked(tmp_path: Path) -> None:
    res_p = tmp_path / "ICCV_PROTOCOL_RESULTS.json"
    lock_p = tmp_path / "RUN_LOCK.json"
    cfg = {
        "dataset": "dmd", "backbone": "clip_b16", "model_id": "openai/clip-vit-base-patch16",
        "revision": "main", "protocol": "P4", "seed": 11, "split_seed": 11, "class_order_seed": 11,
        "mnar_missing_rate": 1.0, "lora_rank": 8, "lora_alpha": 16, "epochs": 2,
        "effective_batch_size": 32, "micro_batch_size": 16, "lr": 3e-4, "weight_decay": 0.01,
        "use_amp": True, "deterministic": True,
    }
    h_old = {"dataset_manifest_sha256": "m_old", "stage_contract_sha256": "s_old"}
    h_new = {"dataset_manifest_sha256": "m_new", "stage_contract_sha256": "s_new"}
    fp_old = compute_run_fingerprint(cfg, h_old, git_commit="abc111", turbo_kernels=False)
    fp_new = compute_run_fingerprint(cfg, h_new, git_commit="abc111", turbo_kernels=False)

    res_p.write_text(json.dumps({
        "schema": "mnarm-iccv-protocol-v4", "split": "dev", "config": cfg,
        "provenance": {"run_id": "run_old", "run_fingerprint": fp_old, **h_old},
        "ablation_tsvm": {"css_raw_frame": {}},
        "arms": {**{a: {"regimes": {"raw": {"paired": {"macro_f1": 0.6}}}} for a in (*ALL_MERGE_METHODS, *SEQ_ORACLE_ARMS)}, "tsvm": {"regimes": {"raw": {"paired": {"balanced_ece": 0.1, "macro_f1": 0.6}}, "ncm": {}, "oas_lda": {}, "zero_mnar": {"diagnostics": {"towers": {"text": {"cone_scale_p": 1.0}}}}}}},
    }), encoding="utf8")
    lock_p.write_text(json.dumps({
        "schema": "mnarm-run-lock-v2", "run_id": "run_old", "run_fingerprint": fp_old,
        "status": "completed", "completed_splits": ["dev"], "git_commit": "abc111",
        "turbo_kernels": False, "dataset_hashes": h_old, "config": cfg,
    }), encoding="utf8")
    assert _is_v21_valid(res_p, cfg, h_old, lock_p, expected_split="dev", expected_git_commit="abc111", expected_turbo=False) is not None

    # Attack A: interrupted run overwrote lock with in_progress
    lock_p.write_text(json.dumps({
        "schema": "mnarm-run-lock-v2", "run_id": "run_new", "run_fingerprint": fp_new,
        "status": "in_progress", "completed_splits": [], "git_commit": "abc111",
        "turbo_kernels": False, "dataset_hashes": h_new, "config": cfg,
    }), encoding="utf8")
    assert _is_v21_valid(res_p, cfg, h_new, lock_p, expected_split="dev", expected_git_commit="abc111", expected_turbo=False) is None

    # Attack B (REVIEW_da694f8_VI.md #1): old JSON + edited lock with new hashes & status=completed
    lock_p.write_text(json.dumps({
        "schema": "mnarm-run-lock-v2", "run_id": "run_new", "run_fingerprint": fp_new,
        "status": "completed", "completed_splits": ["dev"], "git_commit": "abc111",
        "turbo_kernels": False, "dataset_hashes": h_new, "config": cfg,
    }), encoding="utf8")
    assert _is_v21_valid(res_p, cfg, h_new, lock_p, expected_split="dev", expected_git_commit="abc111", expected_turbo=False) is None

    # Attack C: change use_amp / turbo_kernels / git_commit / split
    lock_p.write_text(json.dumps({
        "schema": "mnarm-run-lock-v2", "run_id": "run_old", "run_fingerprint": fp_old,
        "status": "completed", "completed_splits": ["dev"], "git_commit": "abc111",
        "turbo_kernels": False, "dataset_hashes": h_old, "config": cfg,
    }), encoding="utf8")
    assert _is_v21_valid(res_p, {**cfg, "use_amp": False}, h_old, lock_p, expected_split="dev") is None
    assert _is_v21_valid(res_p, cfg, h_old, lock_p, expected_split="dev", expected_turbo=True) is None
    assert _is_v21_valid(res_p, cfg, h_old, lock_p, expected_split="dev", expected_git_commit="def222") is None
    assert _is_v21_valid(res_p, cfg, h_old, lock_p, expected_split="test") is None


def test_cross_schema_seed_mismatch_and_duplicate_conflict_blocked(tmp_path: Path) -> None:
    def _mk(p: Path, schema: str, seed_v: int, f1: float) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        rid = f"rid_{p.parent.parent.name}_{seed_v}"
        dh = {"dataset_manifest_sha256": "m_dmd", "stage_contract_sha256": "s_dmd_P4"}
        cfg = {"dataset": "dmd", "backbone": "clip_b16", "protocol": "P4", "seed": seed_v, "class_order_seed": seed_v}
        fp = compute_run_fingerprint(cfg, dh, git_commit="mock_commit_v4", turbo_kernels=False)
        arms = {"tsvm": {"regimes": {rg: {"paired": {"macro_f1": f1}, "summary": {"view3_mean_f1": f1}} for rg in ("raw", "ncm", "cal_bias", "zero_mnar")}}}
        p.write_text(json.dumps({
            "schema": schema, "split": "test",
            "config": cfg,
            "provenance": {"run_id": rid, "run_fingerprint": fp, "git_commit": "mock_commit_v4", **dh},
            "arms": arms,
        }), encoding="utf8")
        (p.parent / "RUN_LOCK.json").write_text(json.dumps({
            "schema": "mnarm-run-lock-v2", "status": "completed", "allow_test": True,
            "completed_splits": ["test"], "run_id": rid, "run_fingerprint": fp,
            "git_commit": "mock_commit_v4", "dataset_hashes": dh,
        }), encoding="utf8")

    # Probe A: schema v3 (10%) vs schema v4 (90%) -> MUST NOT average to 50% with balanced=True
    ms = tmp_path / "ms1" / "multiseed" / "dmd"
    _mk(ms / "seed_11/clip_b16_same_bank/clip_b16_p4/ICCV_PROTOCOL_TEST_RESULTS.json", "mnarm-iccv-protocol-v3", 11, 0.10)
    _mk(ms / "seed_22/clip_b16_same_bank/clip_b16_p4/ICCV_PROTOCOL_TEST_RESULTS.json", "mnarm-iccv-protocol-v4", 22, 0.90)
    out1 = _summarize_piece1(tmp_path / "ms1" / "multiseed", tmp_path / "ms1")
    assert out1["balanced"] is False
    assert out1["n_common_cells"] == 0
    assert out1["arms"]["tsvm"] == {}
    assert out1["rejected_artifacts"]

    # Probe B: seed_22 directory containing seed=11 JSON -> rejected
    ms2 = tmp_path / "ms2" / "multiseed" / "dmd"
    _mk(ms2 / "seed_11/clip_b16_same_bank/clip_b16_p4/ICCV_PROTOCOL_TEST_RESULTS.json", "mnarm-iccv-protocol-v4", 11, 0.70)
    _mk(ms2 / "seed_22/clip_b16_same_bank/clip_b16_p4/ICCV_PROTOCOL_TEST_RESULTS.json", "mnarm-iccv-protocol-v4", 11, 0.90)
    out2 = _summarize_piece1(tmp_path / "ms2" / "multiseed", tmp_path / "ms2")
    assert out2["balanced"] is False
    assert out2["per_seed_counts"]["22"] == 0

    # Probe C: conflicting duplicate files for same key raise ValueError
    dup = tmp_path / "dup"
    _mk(dup / "a/clip_b16_p4/ICCV_PROTOCOL_TEST_RESULTS.json", "mnarm-iccv-protocol-v4", 11, 0.70)
    _mk(dup / "b/clip_b16_p4/ICCV_PROTOCOL_TEST_RESULTS.json", "mnarm-iccv-protocol-v4", 11, 0.85)
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        collect_proto_jsons(dup, split_name="test")


def test_crisismmd_730_tower_uids_matched_tce_lmnar_and_stage_trajectory(tmp_path: Path) -> None:
    # 1. Exact CrisisMMD bank tower UID counts (730 missing-modality tower UIDs vs 11,986)
    tar_p = Path(__file__).resolve().parents[1] / "assets" / "crisismmd_contracts_json.tar.xz"
    with tarfile.open(tar_p, "r:xz") as tf:
        mf = json.loads(tf.extractfile(tf.getmember("manifest.json")).read())
    norm = lambda rs: [{"uid": r["sample_id"], "sample_id": r["sample_id"], "group_id": r["sample_id"], "label": int(r["label"]), "text": "", "text_sha256": r["text_sha256"], "image": Path(r["image"])} for r in rs]
    for pr, exp_t, exp_i in (("P1", 11986, 11986), ("P2", 11986, 11986), ("P3", 11986, 730), ("P4", 730, 11986)):
        ds = build_stages_from_splits(
            dataset_name="crisismmd", tr_rows=norm(mf["rows"]["train"]), dev_rows_raw=norm(mf["rows"]["dev"]),
            test_rows_raw=norm(mf["rows"]["test"]), class_names=CRISISMMD_CLASSES,
            orig_prompts=CRISISMMD_CLASSES, unseen_prompts=CRISISMMD_CLASSES, protocol=pr, allow_test=False, seed=11,
        )
        bm = [r for st in ds["stages"] for r in st["bank_new_mod"]]
        assert len({r["uid"] for r in bm if "text" in r["mask"]}) == exp_t
        assert len({r["uid"] for r in bm if "image" in r["mask"]}) == exp_i

    # 2. End-to-end synthetic run at rho=0.0: seq_tower_ce == seq_lmnar + stage_trajectory + RUN_LOCK completed linkage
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

    syn_dir = tmp_path / "scienceqa_mm8"
    (syn_dir / "images").mkdir(parents=True)
    rows = []
    for c in range(8):
        for i in range(6):
            rel = f"images/{c}_{i}.png"
            Image.new("RGB", (8, 8), color=((c * 31 + i) % 255, 70, 120)).save(syn_dir / rel)
            rows.append(json.dumps({"uid": f"sq:{c}_{i}", "group_id": f"sg:{c}_{i}", "label": c, "text": f"cls {c} {i}", "image_rel": rel}))
    (syn_dir / "scienceqa_mm8.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")

    vlm = _FullMiniVLM(8)
    cfg = {
        "dataset": "scienceqa_mm8", "backbone": "clip_b16", "model_id": "dummy/clip", "revision": None,
        "protocol": "P4", "seed": 11, "split_seed": 11, "class_order_seed": 11, "mnar_missing_rate": 0.0,
        "lora_rank": 2, "lora_alpha": 4, "epochs": 1, "effective_batch_size": 4, "micro_batch_size": 4,
        "eval_batch_size": 4, "lr": 1e-3, "weight_decay": 0.0, "use_amp": False, "deterministic": True,
        "include_mg_clip": False, "device": "cpu",
    }
    from mnarm.data import load_benchmark_contracts
    ds0 = load_benchmark_contracts("scienceqa_mm8", syn_dir, syn_dir, "P4", allow_test=False, seed=11, mnar_missing_rate=0.0)
    store = PreprocessedTensorStore(ds0["lookup"], vlm)
    p_out = tmp_path / "run_out"
    res = run_single_protocol_same_bank(
        cfg, syn_dir, syn_dir, p_out, vlm,
        vlm.encode_prompts(ds0["orig_prompts"]), vlm.encode_prompts(ds0["unseen_prompts"]), store, {},
    )
    f1_tce = res["arms"]["seq_tower_ce"]["regimes"]["raw"]["paired"]["macro_f1"]
    f1_lmnar = res["arms"]["seq_lmnar"]["regimes"]["raw"]["paired"]["macro_f1"]
    assert abs(f1_tce - f1_lmnar) < 1e-6
    assert len(res["stage_trajectory"]["stages"]) == 4
    assert "seq_tower_ce:raw" in res["stage_trajectory"]["summary"]
    lk = json.loads((p_out / "RUN_LOCK.json").read_text(encoding="utf8"))
    assert lk["status"] == "completed" and lk["completed_splits"] == ["dev"]
    assert res["provenance"]["run_id"] == lk["run_id"]
    assert res["provenance"]["run_fingerprint"] == lk["run_fingerprint"]
    assert _is_v21_valid(p_out / "ICCV_PROTOCOL_RESULTS.json", cfg, ds0["hashes"], p_out / "RUN_LOCK.json", expected_split="dev", expected_turbo=False) is not None
