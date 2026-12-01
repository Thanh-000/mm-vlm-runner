"""Round-4 audit verification tests covering all REVIEW_5c59f8f_VI.md findings and text_source_mode controls."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from mnarm.core.determinism import compute_run_fingerprint
from mnarm.data import (
    PreprocessedTensorStore,
    is_scienceqa_cache_complete,
    load_benchmark_contracts,
    scan_scienceqa_mm8_records,
)
from mnarm.data.dataset_inventory import write_scienceqa_inventory
from mnarm.eval import eval_classification_metrics
from mnarm.methods import StreamingClassBank, apply_reanchor, fit_canonical_reanchor
from mnarm.runners.iccv_arm_fit import fit_arm_bundle, fit_bank_head_pair
from mnarm.runners.iccv_report import write_ecosystem_master_summary
from mnarm.runners.iccv_supp_fmt import collect_proto_jsons
from mnarm.runners.iccv_supplementary import _summarize_piece1, merge_supplementary_zips, write_supplementary_suite
from mnarm.runners.iccv_trajectory import record_stage_dev_snapshot, summarize_stage_trajectory
from mnarm.runners.provenance_audit import audit_artifact_sources
from tests.test_v4_hygiene_and_controls import _DummyVLMForV4


def _write_locked_cell(cell_dir: Path, ds: str, bb: str, pr: str, seed: int, f1: float, *, sp: str = "test") -> None:
    cell_dir.mkdir(parents=True, exist_ok=True)
    rid = f"rid_{ds}_{bb}_{pr}_{seed}_{sp}"
    dh = {"dataset_manifest_sha256": f"m_{ds}", "stage_contract_sha256": f"s_{ds}_{pr}"}
    cfg = {"dataset": ds, "backbone": bb, "protocol": pr, "seed": seed, "class_order_seed": seed, "mnar_missing_rate": 1.0}
    fp = compute_run_fingerprint(cfg, dh, git_commit="mock_commit_v4", turbo_kernels=False)
    arms = {
        arm: {
            "regimes": {
                "raw": {"paired": {"macro_f1": f1, "early_recall": f1}, "summary": {"view3_mean_f1": f1}},
                **(
                    {}
                    if arm == "pal_rls"
                    else {
                        "gr_clip": {"paired": {"macro_f1": f1, "early_recall": f1}, "summary": {"view3_mean_f1": f1}},
                        "unlab_center": {"paired": {"macro_f1": f1, "early_recall": f1}, "summary": {"view3_mean_f1": f1}},
                        "ncm": {"paired": {"macro_f1": f1, "early_recall": f1}, "summary": {"view3_mean_f1": f1}},
                        "oas_lda": {"paired": {"macro_f1": f1, "early_recall": f1}, "summary": {"view3_mean_f1": f1}},
                        "cal_bias": {"paired": {"macro_f1": f1, "early_recall": f1}, "summary": {"view3_mean_f1": f1}},
                        "zero_mnar": {"paired": {"macro_f1": f1, "early_recall": f1}, "summary": {"view3_mean_f1": f1}},
                    }
                ),
            }
        }
        for arm in (
            "mean", "exposure", "ta_sum", "ties20", "magmax", "magmax_s1", "knots", "tsvm",
            "iso_c", "iso_cts", "wudi", "opcm", "dop", "dc_lora",
            "seq_ft", "seq_magmax", "seq_lmnar", "seq_replay256", "mg_clip", "pal_rls", "joint_oracle",
        )
    }
    fname = "ICCV_PROTOCOL_TEST_RESULTS.json" if sp == "test" else "ICCV_PROTOCOL_RESULTS.json"
    (cell_dir / fname).write_text(json.dumps({
        "schema": "mnarm-iccv-protocol-v4", "split": sp,
        "config": cfg,
        "provenance": {"run_id": rid, "run_fingerprint": fp, "git_commit": "mock_commit_v4", **dh},
        "arms": arms,
    }), encoding="utf8")
    (cell_dir / "RUN_LOCK.json").write_text(json.dumps({
        "schema": "mnarm-run-lock-v2", "status": "completed", "allow_test": (sp == "test"),
        "completed_splits": [sp], "run_id": rid, "run_fingerprint": fp,
        "git_commit": "mock_commit_v4", "dataset_hashes": dh,
    }), encoding="utf8")


def _zip_dir(src: Path, zp: Path) -> Path:
    with zipfile.ZipFile(zp, "w") as zf:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(src).as_posix())
    return zp


def test_zip_collision_pre_extraction_gate_and_derived_exclusions(tmp_path: Path) -> None:
    rel = Path("multiseed/dmd/seed_11/clip_b16_same_bank/clip_b16_p1")
    da, db = tmp_path / "da", tmp_path / "db"
    _write_locked_cell(da / rel, "dmd", "clip_b16", "P1", 11, 0.90)
    _write_locked_cell(db / rel, "dmd", "clip_b16", "P1", 11, 0.10)
    (da / "ICCV_SUPPLEMENTARY_MASTER_SUMMARY.md").write_text("summary A\n", encoding="utf8")
    (db / "ICCV_SUPPLEMENTARY_MASTER_SUMMARY.md").write_text("summary B\n", encoding="utf8")
    za, zb = _zip_dir(da, tmp_path / "a.zip"), _zip_dir(db, tmp_path / "b.zip")

    # Both orders (A, B) and (B, A) MUST raise before writing any cell into out_dir
    out1, out2 = tmp_path / "out1", tmp_path / "out2"
    with pytest.raises(ValueError, match="conflict"):
        merge_supplementary_zips([za, zb], out1)
    assert not (out1 / rel).exists()
    with pytest.raises(ValueError, match="conflict"):
        merge_supplementary_zips([zb, za], out2)
    assert not (out2 / rel).exists()

    # Byte-identical duplicate across zips is allowed
    out_id = tmp_path / "out_id"
    za_copy = _zip_dir(da, tmp_path / "a_copy.zip")
    merge_supplementary_zips([za, za_copy], out_id)
    assert (out_id / rel / "ICCV_PROTOCOL_TEST_RESULTS.json").is_file()

    # Pre-existing conflicting file in target out_dir is also blocked before writing
    with pytest.raises(ValueError, match="conflict"):
        merge_supplementary_zips([zb], out_id)

    # Disjoint shard ZIPs with different derived ICCV_SUPPLEMENTARY_MASTER_SUMMARY.md merge cleanly
    dc = tmp_path / "dc"
    rel_c = Path("multiseed/dmd/seed_22/clip_b16_same_bank/clip_b16_p1")
    _write_locked_cell(dc / rel_c, "dmd", "clip_b16", "P1", 22, 0.70)
    (dc / "ICCV_SUPPLEMENTARY_MASTER_SUMMARY.md").write_text("summary C\n", encoding="utf8")
    zc = _zip_dir(dc, tmp_path / "c.zip")
    out_ok = tmp_path / "out_disjoint"
    merge_supplementary_zips([za, zc], out_ok)
    res_m = json.loads((out_ok / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json").read_text(encoding="utf8"))
    assert res_m["piece1_multiseed"]["seeds"] == [11, 22]


def test_mandatory_run_lock_and_unverified_artifacts_export(tmp_path: Path) -> None:
    # Missing RUN_LOCK.json must be rejected by collect_proto_jsons, supplementary, and ecosystem master summary
    root = tmp_path / "eco"
    cell_no_lock = root / "dmd/clip_same_bank/clip_b16_p4"
    _write_locked_cell(cell_no_lock, "dmd", "clip_b16", "P4", 11, 0.85, sp="test")
    (cell_no_lock / "RUN_LOCK.json").unlink()

    unv: list[str] = []
    assert collect_proto_jsons(root, "test", unverified_out=unv) == {}
    assert any("missing_run_lock" in u for u in unv)

    write_ecosystem_master_summary(root)
    eco_m = json.loads((root / "ICCV_ECOSYSTEM_MASTER_RESULTS.json").read_text(encoding="utf8"))
    assert eco_m["test"] == [] and any("missing_run_lock" in u for u in eco_m["unverified_artifacts"])

    ms_root = tmp_path / "ms_unv" / "multiseed" / "dmd"
    _write_locked_cell(ms_root / "seed_11" / "clip_b16_same_bank" / "clip_b16_p1", "dmd", "clip_b16", "P1", 11, 0.85, sp="test")
    _write_locked_cell(ms_root / "seed_22" / "clip_b16_same_bank" / "clip_b16_p1", "dmd", "clip_b16", "P1", 22, 0.75, sp="test")
    (ms_root / "seed_11" / "clip_b16_same_bank" / "clip_b16_p1" / "RUN_LOCK.json").unlink()
    p1 = _summarize_piece1(tmp_path / "ms_unv" / "multiseed", tmp_path / "ms_unv")
    assert p1["per_seed_counts"]["11"] == 0 and p1["per_seed_counts"]["22"] == 1
    assert any("missing_run_lock" in u for u in p1["unverified_artifacts"])

    audit = audit_artifact_sources([tmp_path / "ms_unv"])
    assert audit["unverified_count"] >= 1
    assert audit["unverified_missing_lock_or_provenance"]


def test_stage_trajectory_ncm_parity_under_non_identity_rotation(tmp_path: Path) -> None:
    class _RotatedVLM(_DummyVLMForV4):
        def __init__(self, dim: int = 8) -> None:
            super().__init__(dim)
            self.rank, self.alpha = 2, 4
            # Non-identity orthonormal Givens rotations mixing axes
            self.q_rot = torch.eye(dim)
            c, s = 0.6, 0.8
            for i in range(0, dim, 2):
                self.q_rot[i, i], self.q_rot[i, i + 1] = c, -s
                self.q_rot[i + 1, i], self.q_rot[i + 1, i + 1] = s, c
            self.adapted_on = False

        @torch.no_grad()
        def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
            return torch.eye(self.embed_dim)[: len(prompts)]

        @torch.no_grad()
        def encode_prompts_current(self, prompts: list[str]) -> torch.Tensor:
            base = self.encode_prompts(prompts)
            return base @ self.q_rot.T if self.adapted_on else base

        def restore_base_weights(self) -> None:
            self.adapted_on = False

        def load_lora_state(self, state: dict[str, torch.Tensor]) -> None:
            self.adapted_on = bool(state)

        def apply_dense_delta(self, delta: dict[str, torch.Tensor]) -> None:
            self.adapted_on = bool(delta)

        def tower_digest(self, tower: str, kind: str, payload: dict[str, torch.Tensor]) -> str:
            return f"{tower}:{kind}:{len(payload)}:{int(self.adapted_on)}"

        def encode_text(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            z = super().encode_text(inp)
            return z @ self.q_rot.T if self.adapted_on else z

        def encode_image(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            z = super().encode_image(inp)
            return z @ self.q_rot.T if self.adapted_on else z

    img_dir = tmp_path / "rot_sqa"
    (img_dir / "images").mkdir(parents=True)
    sq_rows = []
    for c in range(8):
        for i in range(6):
            rel = f"images/{c}_{i}.png"
            Image.new("RGB", (8, 8), color=((c * 29 + i) % 255, (c * 17) % 255, 90)).save(img_dir / rel)
            sq_rows.append(json.dumps({"uid": f"r:{c}_{i}", "group_id": f"rg:{c}_{i}", "label": c, "text": f"cls {c} idx {i}", "image_rel": rel}))
    (img_dir / "scienceqa_mm8.jsonl").write_text("\n".join(sq_rows) + "\n", encoding="utf8")

    ds = load_benchmark_contracts("scienceqa_mm8", img_dir, img_dir, "P4", allow_test=False, seed=11, mnar_missing_rate=1.0)
    vlm = _RotatedVLM(8)
    store = PreprocessedTensorStore(ds["lookup"], vlm)
    seen = list(range(8))
    protos_full = vlm.encode_prompts(ds["orig_prompts"])
    bank = StreamingClassBank()
    with torch.no_grad():
        for st in ds["stages"]:
            for rec in st["bank_new_mod"]:
                ut = vlm.encode_text(store.collate_chunk(("text",), [rec]) | {}) if "text" in rec["mask"] else None
                ui = vlm.encode_image(store.collate_chunk(("image",), [rec]) | {}) if "image" in rec["mask"] else None
                bt = ut
                bi = ui
                pt = bt if (bt is not None and bi is not None) else None
                pi = bi if (bt is not None and bi is not None) else None
                y = torch.tensor([int(rec["label"])], dtype=torch.long)
                bank.update_stage(u_expert_t=ut, u_base_t=bt, y_t=y if ut is not None else None, u_expert_i=ui, u_base_i=bi, y_i=y if ui is not None else None, paired_base_t=pt, paired_base_i=pi)

    non_id_delta = {"v.0": torch.ones(8, 8)}
    cal_recs = ds["stages"][-1]["calibration_latest_views"]
    # Compare direct fit_bank_head_pair vs fit_arm_bundle NCM logits under non-identity rotation Q != I
    pair = fit_bank_head_pair(
        vlm=vlm, kind="delta", payload=non_id_delta, streaming_bank=bank, store=store,
        orig_prompts=ds["orig_prompts"], protos_full=protos_full, seen_classes=seen,
        eval_batch_size=8, use_amp=False, shrinkage=None, cal_recs=cal_recs,
    )
    from mnarm.runners.stage_ops import collect_masked_cal_bundle, extract_paired_features_cached
    from mnarm.eval import Profiler
    _, _, c0_fx = collect_masked_cal_bundle(vlm=vlm, kind="lora", payload={}, cal_recs=cal_recs, store=store, protos_full=protos_full, seen_classes=seen, batch_size=8, use_amp=False)
    vlm.apply_dense_delta(non_id_delta)
    bundle = fit_arm_bundle(
        arm_name="tsvm", kind="delta", payload=non_id_delta, vlm=vlm, orig_prompts=ds["orig_prompts"],
        protos_full=protos_full, seen_classes=seen, cal_recs=cal_recs, train_recs=[],
        streaming_bank=bank, cal0_fx=c0_fx, store=store, eval_batch_size=8, use_amp=False,
        shrinkage=None, profiler=Profiler(), already_loaded=True,
    )
    dt, di, _ = extract_paired_features_cached(vlm=vlm, kind="delta", payload=non_id_delta, records=ds["dev"], tensor_store=store, batch_size=8, cache={}, use_amp=False)
    diff_logits = (pair["ncm_head"].predict_views(dt, di)["paired"] - bundle["ncm_head"].predict_views(dt, di)["paired"]).abs().max().item()
    assert diff_logits < 1e-5

    snap = record_stage_dev_snapshot(
        stage_idx=4, ds=ds, seen_so_far=seen, old_classes=ds["early_classes"], cal_recs_t=cal_recs,
        exp_deltas=[non_id_delta], bank=bank, seq_ft_state=None, seq_bank=bank, seq_tce_state=None,
        seq_lmnar_state=None, seq_lmnar_bank=bank, seq_rep_state=None, mg_state=None, mg_heads=None,
        vlm=vlm, protos_full=protos_full, store=store, dev_cache={}, eff_eval_bs=8, use_amp=False, shrinkage=None,
    )
    m_snap_f1 = snap["tracks"]["tsvm:ncm"]["seen_paired_f1"]
    dy = torch.tensor([int(r["label"]) for r in ds["dev"]], dtype=torch.long)
    m_fin_f1 = eval_classification_metrics(bundle["ncm_head"].predict_views(dt, di)["paired"], dy, seen)["macro_f1"]
    assert abs(m_snap_f1 - m_fin_f1) < 1e-6


def test_missing_mod_separation_and_forgetting_peak_drop() -> None:
    # 1. eval_classification_metrics must NEVER fall back to early_classes when missing_mod_classes is empty/None
    logits = torch.tensor([[5.0, 0.0], [0.0, 5.0]])
    y = torch.tensor([0, 1])
    m_none = eval_classification_metrics(logits, y, [0, 1], early_classes=[0], late_classes=[1])
    assert m_none["early_recall"] == 1.0 and m_none["missing_mod_recall"] is None and m_none["missing_mod_f1"] is None

    # 2. Forgetting metrics: G1 40% -> 80% -> 50% gives +10 signed delta from Stage 1 and 30 non-negative peak drop
    snaps = [
        {"stage": 0, "tracks": {"tsvm:zero_mnar": {"seen_paired_f1": 0.40, "g1_anchor_f1": 0.40, "g1_anchor_recall": 0.40, "per_class_f1": {"0": 0.40}}}},
        {"stage": 1, "tracks": {"tsvm:zero_mnar": {"seen_paired_f1": 0.75, "g1_anchor_f1": 0.80, "g1_anchor_recall": 0.80, "per_class_f1": {"0": 0.80, "2": 0.70}}}},
        {"stage": 2, "tracks": {"tsvm:zero_mnar": {"seen_paired_f1": 0.45, "g1_anchor_f1": 0.50, "g1_anchor_recall": 0.50, "per_class_f1": {"0": 0.50, "2": 0.20}}}},
    ]
    tr_sum = summarize_stage_trajectory(snaps)["summary"]["tsvm:zero_mnar"]
    assert abs(tr_sum["g1_delta_from_stage1_f1"] - 0.10) < 1e-6
    assert abs(tr_sum["max_g1_peak_drop_f1"] - 0.30) < 1e-6
    assert abs(tr_sum["max_g1_forgetting_f1"] - 0.30) < 1e-6
    assert abs(tr_sum["all_cohorts_max_peak_drop_f1"] - 0.50) < 1e-6


def test_scienceqa_inventory_gate_and_pre_annotation_text_source_mode(tmp_path: Path) -> None:
    # 1. Partial ScienceQA-MM8 manifest (2 rows, only 1 PNG on disk) MUST fail loudly
    sq_dir = tmp_path / "sqa_partial"
    (sq_dir / "images").mkdir(parents=True)
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(sq_dir / "images/a.png")
    rows = [
        json.dumps({"uid": "sq:1", "group_id": "g1", "label": 0, "text": "q1", "image_rel": "images/a.png"}),
        json.dumps({"uid": "sq:2", "group_id": "g2", "label": 1, "text": "q2", "image_rel": "images/missing.png"}),
    ]
    (sq_dir / "scienceqa_mm8.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")
    assert is_scienceqa_cache_complete(sq_dir) is False
    with pytest.raises(RuntimeError, match="Incomplete ScienceQA-MM8"):
        scan_scienceqa_mm8_records(sq_dir)

    Image.new("RGB", (8, 8), color=(40, 50, 60)).save(sq_dir / "images/missing.png")
    assert not is_scienceqa_cache_complete(sq_dir)  # no complete extraction receipt
    write_scienceqa_inventory(sq_dir, 2, {"0": 1, "1": 1})
    assert is_scienceqa_cache_complete(sq_dir) is True
    assert len(scan_scienceqa_mm8_records(sq_dir)) == 2

    write_scienceqa_inventory(sq_dir, 3, {"0": 1, "1": 1})
    with pytest.raises(RuntimeError, match="Incomplete ScienceQA-MM8"):
        scan_scienceqa_mm8_records(sq_dir)

    # 2. Observation-privilege control: pre_annotation_only on incidents_vqa & disaster_m3
    inc_dir = tmp_path / "inc_vqa"
    inc_rows = []
    for c_i, dt in enumerate(("earthquake", "fire", "accidents", "flood", "storm", "other")):
        for i in range(6):
            iid = f"iv_{c_i}_{i}"
            rel = f"imgs/{iid}.jpg"
            p = inc_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (24, 24), color=(20 * c_i, 15 * i, 100)).save(p)
            inc_rows.append({
                "dataset_source": "incidents1m", "image_id": iid, "image_path": rel,
                "disaster_type": dt, "crisis_info_code": "SA-2",
                "question": f"Is bridge collapse visible at site {c_i}_{i}?",
                "groundtruth_answer": [f"SecretAnswer_{c_i}_{i}"], "choices": None,
            })
    inc_rows[1]["question"] = inc_rows[0]["question"]  # same pre-annotation text, different answers
    (inc_dir / "disastervqa_annotations.jsonl").write_text("\n".join(json.dumps(r) for r in inc_rows), encoding="utf8")
    ds_ann = load_benchmark_contracts("incidents_vqa", inc_dir, inc_dir, "P4", seed=11, text_source_mode="annotated_report")
    ds_pre = load_benchmark_contracts("incidents_vqa", inc_dir, inc_dir, "P4", seed=11, text_source_mode="pre_annotation_only")
    for a, b in zip(ds_ann["stages"], ds_pre["stages"]):
        for key in ("fit", "calibration_latest_views"):
            uids = {r["uid"] for r in a[key]}
            assert uids == {r["uid"] for r in b[key]}
            assert ("incvqa:iv_0_0" in uids) == ("incvqa:iv_0_1" in uids)
    assert {r["uid"] for r in ds_ann["dev"]} == {r["uid"] for r in ds_pre["dev"]}
    assert set(ds_ann["lookup"]) == set(ds_pre["lookup"])
    assert any("SecretAnswer" in v["text"] for v in ds_ann["lookup"].values())
    assert all("SecretAnswer" not in v["text"] for v in ds_pre["lookup"].values())
    assert ds_ann["hashes"]["stage_contract_sha256"] != ds_pre["hashes"]["stage_contract_sha256"]
    assert compute_run_fingerprint({"dataset": "incidents_vqa", "protocol": "P4", "text_source_mode": "annotated_report"}, ds_ann["hashes"]) != compute_run_fingerprint({"dataset": "incidents_vqa", "protocol": "P4", "text_source_mode": "pre_annotation_only"}, ds_pre["hashes"])

    m3_dir = tmp_path / "m3_ctrl" / "DisasterM3_Bench"
    m3_rows = []
    for c_i, haz in enumerate(("earthquake", "wildfire", "tornado", "hurricane", "flood", "tsunami", "explosion", "volcano")):
        for i in range(4):
            rel = f"tiles/{haz}_{i}.png"
            p = m3_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (24, 24), color=(15 * c_i, 20 * i, 80)).save(p)
            m3_rows.append({
                "pre_image_path": f"{haz}_{i}_pre.png", "post_image_path": rel, "pre_caption": f"Prior observation at site {c_i}-{i}",
                "task": "Disaster Report", "ground_truth": f"DISASTER: {haz}\nDAMAGE: SecretPostReport_{c_i}_{i}.",
            })
    (m3_dir / "benchmark_release.json").write_text(json.dumps(m3_rows), encoding="utf8")
    m3_ann = load_benchmark_contracts("disaster_m3", m3_dir, m3_dir, "P4", seed=11, text_source_mode="annotated_report")
    m3_pre = load_benchmark_contracts("disaster_m3", m3_dir, m3_dir, "P4", seed=11, text_source_mode="pre_annotation_only")
    assert set(m3_ann["lookup"]) == set(m3_pre["lookup"])
    assert any("SecretPostReport" in v["text"] for v in m3_ann["lookup"].values())
    assert all("SecretPostReport" not in v["text"] for v in m3_pre["lookup"].values())
    assert m3_ann["hashes"]["stage_contract_sha256"] != m3_pre["hashes"]["stage_contract_sha256"]


    # Erasing a pre-caption must never substitute a file-specific pseudo-token.
    del m3_rows[0]["pre_caption"]
    (m3_dir / "benchmark_release.json").write_text(json.dumps(m3_rows), encoding="utf8")
    with pytest.raises(ValueError, match="requires a pre_caption"):
        load_benchmark_contracts("disaster_m3", m3_dir, m3_dir, "P4", text_source_mode="pre_annotation_only")
