"""Round-2 adversarial regression tests: resume, per-method aggregation, sample-weighted GA, and full hashes."""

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
from mnarm.data.protocol_builder import build_p1_p4_contracts, build_stages_from_splits
from mnarm.data.replay_and_hashes import compute_contract_hashes
from mnarm.data.tensor_store import PreprocessedTensorStore
from mnarm.methods import train_mg_clip_stage
from mnarm.models.vlm import l2_normalize
from mnarm.runners.iccv_same_bank import _is_v21_valid
from mnarm.runners.iccv_supplementary import _summarize_piece1, _summarize_piece2, _summarize_piece3
from mnarm.runners.stage_ops import train_lora_stage
from tests.test_v4_hygiene_and_controls import _DummyVLMForV4


def test_strict_resume_rejects_revision_weight_decay_hparams_and_stage_hash(tmp_path: Path) -> None:

    valid_j = tmp_path / "ICCV_PROTOCOL_RESULTS.json"
    lock_j = tmp_path / "RUN_LOCK.json"
    cfg = {
        "dataset": "dmd", "backbone": "clip_b16", "model_id": "openai/clip-vit-base-patch16",
        "revision": "revA", "protocol": "P4", "seed": 11, "split_seed": 11, "class_order_seed": 11,
        "mnar_missing_rate": 1.0, "lora_rank": 8, "lora_alpha": 16, "epochs": 3,
        "effective_batch_size": 32, "micro_batch_size": 16, "lr": 3e-4, "weight_decay": 0.01,
        "shrinkage": "oas", "include_mg_clip": True, "mg_clip_lr": 5e-4, "deterministic": True, "use_amp": True,
    }
    hashes = {"dataset_manifest_sha256": "m_hash", "stage_contract_sha256": "s_hash_p4"}
    fp = compute_run_fingerprint(cfg, hashes, git_commit=None, turbo_kernels=False)
    valid_j.write_text(
        json.dumps(
            {
                "schema": "mnarm-iccv-protocol-v4", "split": "dev", "config": cfg,
                "provenance": {"run_id": "rid_r2", "run_fingerprint": fp, **hashes},
                "ablation_tsvm": {"css_raw_frame": {}},
                "arms": {
                    **{a: {"regimes": {"raw": {"paired": {"macro_f1": 0.6}}}} for a in (*ALL_MERGE_METHODS, *SEQ_ORACLE_ARMS)},
                    "tsvm": {"regimes": {"raw": {"paired": {"balanced_ece": 0.1, "macro_f1": 0.6}}, "ncm": {}, "oas_lda": {}, "zero_mnar": {"diagnostics": {"towers": {"text": {"cone_scale_p": 1.0}}}}}},
                },
            }
        ),
        encoding="utf8",
    )
    lock_j.write_text(json.dumps({"run_id": "rid_r2", "run_fingerprint": fp, "status": "completed", "completed_splits": ["dev"], "git_commit": None, "turbo_kernels": False, "config": cfg, "dataset_hashes": hashes}), encoding="utf8")

    assert _is_v21_valid(valid_j, cfg, hashes, lock_j, expected_split="dev", expected_git_commit=None, expected_turbo=False) is not None
    for mut in (
        {"revision": "revB"}, {"model_id": "openai/clip-vit-large-patch14"}, {"weight_decay": 0.05},
        {"micro_batch_size": 8}, {"shrinkage": 0.1}, {"include_mg_clip": False}, {"mg_clip_lr": 1e-3},
        {"deterministic": False}, {"use_amp": False},
    ):
        assert _is_v21_valid(valid_j, {**cfg, **mut}, hashes, lock_j, expected_split="dev") is None
    assert _is_v21_valid(valid_j, cfg, {**hashes, "stage_contract_sha256": "s_hash_p1"}, lock_j, expected_split="dev") is None


def test_supplementary_rejects_disjoint_per_method_cells_across_pieces(tmp_path: Path) -> None:
    def _mk_json(path: Path, ds: str, bb: str, pr: str, tsvm_f1: float, mg_f1: float | None, *, seed_v: int = 11, mnar_r: float = 1.0) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arms: dict[str, dict] = {
            "tsvm": {
                "regimes": {
                    "raw": {"paired": {"macro_f1": tsvm_f1, "early_recall": 0.4}, "summary": {"view3_mean_f1": tsvm_f1}},
                    "ncm": {"paired": {"macro_f1": tsvm_f1, "early_recall": 0.4}, "summary": {"view3_mean_f1": tsvm_f1}},
                    "cal_bias": {"paired": {"macro_f1": tsvm_f1, "early_recall": 0.4}, "summary": {"view3_mean_f1": tsvm_f1}},
                    "zero_mnar": {"paired": {"macro_f1": tsvm_f1, "early_recall": 0.4}, "summary": {"view3_mean_f1": tsvm_f1}},
                }
            }
        }
        if mg_f1 is not None:
            arms["mg_clip"] = {"regimes": {"raw": {"paired": {"macro_f1": mg_f1, "early_recall": 0.4}, "summary": {"view3_mean_f1": mg_f1}}}}
        rid = f"rid_{ds}_{bb}_{pr}_{seed_v}_{int(round(mnar_r * 100))}"
        dh = {"dataset_manifest_sha256": f"m_{ds}", "stage_contract_sha256": f"s_{ds}_{pr}_{int(round(mnar_r * 100))}"}
        cfg = {"dataset": ds, "backbone": bb, "protocol": pr, "seed": seed_v, "split_seed": 11, "class_order_seed": seed_v, "mnar_missing_rate": mnar_r}
        fp = compute_run_fingerprint(cfg, dh, git_commit="mock_commit_v4", turbo_kernels=False)
        path.write_text(json.dumps({
            "schema": "mnarm-iccv-protocol-v4", "split": "test",
            "config": cfg,
            "provenance": {"run_id": rid, "run_fingerprint": fp, "git_commit": "mock_commit_v4", **dh},
            "arms": arms,
        }), encoding="utf8")
        (path.parent / "RUN_LOCK.json").write_text(json.dumps({
            "schema": "mnarm-run-lock-v2", "status": "completed", "allow_test": True,
            "completed_splits": ["test"], "run_id": rid, "run_fingerprint": fp,
            "git_commit": "mock_commit_v4", "dataset_hashes": dh,
        }), encoding="utf8")

    # Piece 1: Both seeds have P1 & P2 files, but mg_clip exists ONLY on P1 in seed 11 (90%) and ONLY on P2 in seed 22 (10%)
    ms = tmp_path / "supp" / "multiseed" / "dmd"
    _mk_json(ms / "seed_11/clip_b16_same_bank/clip_b16_p1/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b16", "P1", 0.70, 0.90, seed_v=11)
    _mk_json(ms / "seed_11/clip_b16_same_bank/clip_b16_p2/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b16", "P2", 0.70, None, seed_v=11)
    _mk_json(ms / "seed_22/clip_b16_same_bank/clip_b16_p1/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b16", "P1", 0.72, None, seed_v=22)
    _mk_json(ms / "seed_22/clip_b16_same_bank/clip_b16_p2/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b16", "P2", 0.72, 0.10, seed_v=22)

    p1 = _summarize_piece1(tmp_path / "supp" / "multiseed", tmp_path / "supp")
    assert p1["balanced"] is False
    assert "mg_clip:raw" in p1["unbalanced_methods"]
    assert p1["arms"]["mg_clip"] == {}
    assert abs(p1["arms"]["tsvm"]["p12_css"]["mean"] - 71.0) < 1e-6

    # Piece 2A: clip_b32 has mg_clip only on P1, clip_l14 has mg_clip only on P2
    _mk_json(tmp_path / "supp" / "scaling_b32/dmd/clip_b32_same_bank/clip_b32_p1/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b32", "P1", 0.65, 0.80, seed_v=11)
    _mk_json(tmp_path / "supp" / "scaling_b32/dmd/clip_b32_same_bank/clip_b32_p2/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b32", "P2", 0.65, None, seed_v=11)
    _mk_json(tmp_path / "supp" / "scaling_l14/dmd/clip_l14_same_bank/clip_l14_p1/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_l14", "P1", 0.75, None, seed_v=11)
    _mk_json(tmp_path / "supp" / "scaling_l14/dmd/clip_l14_same_bank/clip_l14_p2/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_l14", "P2", 0.75, 0.20, seed_v=11)
    p2 = _summarize_piece2(tmp_path / "supp", tmp_path / "supp")
    assert p2["balanced_2a"] is False
    assert "mg_clip:raw" in p2["unbalanced_methods_2a"]
    assert p2["scaling_l14"]["mg_clip"]["l14_raw"] is None

    # Piece 3: rho_000 has mg_clip only on P3, rho_100 has mg_clip only on P4
    sw = tmp_path / "supp" / "mnar_sweep" / "dmd"
    _mk_json(sw / "rho_000/clip_b16_same_bank/clip_b16_p3/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b16", "P3", 0.80, 0.90, mnar_r=0.0)
    _mk_json(sw / "rho_000/clip_b16_same_bank/clip_b16_p4/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b16", "P4", 0.80, None, mnar_r=0.0)
    _mk_json(sw / "rho_100/clip_b16_same_bank/clip_b16_p3/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b16", "P3", 0.70, None, mnar_r=1.0)
    _mk_json(sw / "rho_100/clip_b16_same_bank/clip_b16_p4/ICCV_PROTOCOL_TEST_RESULTS.json", "dmd", "clip_b16", "P4", 0.70, 0.10, mnar_r=1.0)
    p3 = _summarize_piece3(tmp_path / "supp" / "mnar_sweep", tmp_path / "supp")
    assert p3["balanced"] is False
    assert "mg_clip:raw" in p3["unbalanced_methods"]
    assert p3["series"]["MG-CLIP (ICCV'25)"]["f1"] == [None, None]


def test_sample_weighted_gradient_accumulation_exact_1_vs_1_5(tmp_path: Path, monkeypatch) -> None:
    p_img = tmp_path / "ga.jpg"
    Image.new("RGB", (8, 8), color=(64, 128, 32)).save(p_img)
    lookup = {f"u{i}": {"uid": f"u{i}", "label": i % 2, "text": f"t{i}", "image": p_img} for i in range(3)}
    vlm = _DummyVLMForV4(8)
    store = PreprocessedTensorStore(lookup, vlm)
    protos = l2_normalize(torch.randn(2, 8))
    recs = [{"uid": f"u{i}", "label": i % 2, "mask": ["text", "image"]} for i in range(3)]

    # Direct controlled [2, 1] probe: chunk of size 2 has grad 0, chunk of size 1 has grad 3 -> exact sample mean = 1.0 (NOT 1.5)
    from mnarm.runners import stage_ops as so_mod

    captured: list[float] = []

    class _SpyAdamW(torch.optim.AdamW):
        def step(self, closure=None):
            captured.append(float(vlm.lora_parameters()[0].grad.flatten()[0].item()))
            return super().step(closure)

    def _spy_adamw(params, lr, weight_decay, use_fused):
        del use_fused
        return _SpyAdamW(params, lr=lr, weight_decay=weight_decay)

    def _probe_loss_param0(feats, _protos, _scale, _y, _seen):
        bsz = feats["text"].shape[0]
        target_g = 0.0 if bsz == 2 else 3.0
        return feats["text"].sum() * 0.0 + vlm.lora_parameters()[0].flatten()[0] * target_g

    monkeypatch.setattr(so_mod, "compute_standard_ce_loss", _probe_loss_param0)
    monkeypatch.setattr(so_mod, "_make_adamw", _spy_adamw)
    train_lora_stage(
        vlm=vlm, init_lora=None, records=recs, protos_full=protos, seen_classes=[0, 1],
        objective="std_ce", stage_idx=1, epochs=1, effective_batch_size=4, micro_batch_size=2,
        lr=1e-2, weight_decay=0.0, seed=11, use_amp=False, tensor_store=store,
    )
    assert len(captured) == 1
    assert abs(captured[0] - 1.0) < 1e-6

    # Also verify real CE loss matches unsplit micro_bs=4 batch gradient and train_mg_clip_stage matches unsplit batch!
    monkeypatch.undo()
    st_split = train_lora_stage(
        vlm=vlm, init_lora=None, records=recs, protos_full=protos, seen_classes=[0, 1],
        objective="std_ce", stage_idx=1, epochs=1, effective_batch_size=4, micro_batch_size=2,
        lr=1e-2, weight_decay=0.0, seed=11, use_amp=False, tensor_store=store,
    )[0]
    st_full = train_lora_stage(
        vlm=vlm, init_lora=None, records=recs, protos_full=protos, seen_classes=[0, 1],
        objective="std_ce", stage_idx=1, epochs=1, effective_batch_size=4, micro_batch_size=4,
        lr=1e-2, weight_decay=0.0, seed=11, use_amp=False, tensor_store=store,
    )[0]
    for k in st_split:
        assert float((st_split[k] - st_full[k]).abs().max().item()) < 1e-6

    mg_split, _ = train_mg_clip_stage(
        vlm=vlm, prev_state=None, mg_heads={}, records=recs, protos_full=protos,
        old_classes=[], new_classes=[0, 1], stage_idx=1, epochs=1,
        effective_batch_size=4, micro_batch_size=2, lr=1e-2, weight_decay=0.0,
        seed=11, use_amp=False, tensor_store=store,
    )
    mg_full, _ = train_mg_clip_stage(
        vlm=vlm, prev_state=None, mg_heads={}, records=recs, protos_full=protos,
        old_classes=[], new_classes=[0, 1], stage_idx=1, epochs=1,
        effective_batch_size=4, micro_batch_size=4, lr=1e-2, weight_decay=0.0,
        seed=11, use_amp=False, tensor_store=store,
    )
    for k in mg_split:
        assert float((mg_split[k] - mg_full[k]).abs().max().item()) < 1e-6


def test_complete_hashes_and_crisismmd_exposure_stats(tmp_path: Path) -> None:
    recs = []
    for c in range(8):
        for i in range(6):
            p = tmp_path / "img" / f"{c}_{i}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), color=(c * 28, (i * 4) % 256, 100)).save(p, format="PNG")
            recs.append({"uid": f"u_{c}_{i}", "label": c, "text": f"t_{c}_{i}", "image": p})
    c0 = build_p1_p4_contracts(
        dataset_name="syn", raw_records=recs, class_names=[f"c{i}" for i in range(8)],
        orig_prompts=[f"p{i}" for i in range(8)], unseen_prompts=[f"u{i}" for i in range(8)],
        protocol="P4", allow_test=True, seed=11,
    )
    # 1. Image path change mutates dataset_manifest_sha256
    recs_img_mut = [dict(r) for r in recs]
    recs_img_mut[0]["image"] = tmp_path / "img" / "renamed_0.jpg"
    recs_img_mut[0]["image"].write_bytes(recs[0]["image"].read_bytes())
    c1 = build_p1_p4_contracts(
        dataset_name="syn", raw_records=recs_img_mut, class_names=[f"c{i}" for i in range(8)],
        orig_prompts=[f"p{i}" for i in range(8)], unseen_prompts=[f"u{i}" for i in range(8)],
        protocol="P4", allow_test=True, seed=11,
    )
    assert c0["hashes"]["dataset_manifest_sha256"] != c1["hashes"]["dataset_manifest_sha256"]

    # 2. bank_new_mod & prompt changes mutate stage_contract_sha256
    h_base = compute_contract_hashes([], [], [], c0["stages"], {}, {"orig_prompts": c0["orig_prompts"]})
    mut_stages = [dict(s) for s in c0["stages"]]
    mut_stages[0] = {**mut_stages[0], "bank_new_mod": mut_stages[0]["bank_new_mod"][:-1]}
    h_mut_bank = compute_contract_hashes([], [], [], mut_stages, {}, {"orig_prompts": c0["orig_prompts"]})
    h_mut_prompt = compute_contract_hashes([], [], [], c0["stages"], {}, {"orig_prompts": ["changed", *c0["orig_prompts"][1:]]})
    assert h_base["stage_contract_sha256"] != h_mut_bank["stage_contract_sha256"]
    assert h_base["stage_contract_sha256"] != h_mut_prompt["stage_contract_sha256"]

    # 3. Verify CrisisMMD real split counts: 11,986 unique fit UIDs across P1-P4, 21,569 obs in P1/P2 vs 11,986 in P3/P4
    tar_p = Path(__file__).resolve().parents[1] / "assets" / "crisismmd_contracts_json.tar.xz"
    with tarfile.open(tar_p, "r:xz") as tf:
        mf = json.loads(tf.extractfile(tf.getmember("manifest.json")).read())
    norm = lambda rs: [{"uid": r["sample_id"], "sample_id": r["sample_id"], "group_id": r["sample_id"], "label": int(r["label"]), "text": "", "text_sha256": r["text_sha256"], "image": Path(r["image"])} for r in rs]
    res_p = {
        pr: build_stages_from_splits(
            dataset_name="crisismmd", tr_rows=norm(mf["rows"]["train"]), dev_rows_raw=norm(mf["rows"]["dev"]),
            test_rows_raw=norm(mf["rows"]["test"]), class_names=CRISISMMD_CLASSES,
            orig_prompts=CRISISMMD_CLASSES, unseen_prompts=CRISISMMD_CLASSES, protocol=pr, allow_test=True, seed=11,
        )
        for pr in ("P1", "P2", "P3", "P4")
    }
    assert res_p["P1"]["hashes"]["dataset_manifest_sha256"] == res_p["P4"]["hashes"]["dataset_manifest_sha256"]
    assert res_p["P1"]["hashes"]["stage_contract_sha256"] != res_p["P4"]["hashes"]["stage_contract_sha256"]
    for pr, exp_obs, exp_sch in (("P1", 21569, [3, 0, 3, 2]), ("P2", 21569, [3, 0, 3, 2]), ("P3", 11986, [2, 2, 2, 2]), ("P4", 11986, [2, 2, 2, 2])):
        ds = res_p[pr]
        assert len({r["uid"] for st in ds["stages"] for r in st["fit"]}) == 11986
        assert sum(len(st["fit"]) for st in ds["stages"]) == exp_obs
        assert [len(st["new_classes"]) for st in ds["stages"]] == exp_sch
        assert len(ds["stages"][-1]["calibration_latest_views"]) == 1622


def test_mixed_masks_and_partial_batch_preserve_updates_across_microbatch_sizes(tmp_path):
    import random
    from mnarm.data.tensor_store import optimizer_batches

    lookup = {str(i): {"uid": str(i), "label": i % 2, "text": str(i),
                      "image": Image.new("RGB", (4, 4), (20+i, 40, 60))} for i in range(9)}
    rows = [{"uid": uid, "label": row["label"], "mask": ["text"] if int(uid) % 3 else ["image", "text"]}
            for uid, row in lookup.items()]
    vlm = _DummyVLMForV4(8)
    store = PreprocessedTensorStore(lookup, vlm)
    def memberships(micro):
        batches = optimizer_batches(rows, 4, micro, random.Random(11), store)
        return [sorted(row["uid"] for views, chunk in group for row in chunk) for group in batches]
    m = memberships(4)
    assert m == memberships(2) == memberships(1)
    assert list(map(len, m)) == [4, 4, 1]
    assert sorted(uid for group in m for uid in group) == sorted(lookup)
    kwargs = dict(vlm=vlm, records=rows, protos_full=torch.eye(8)[:2], stage_idx=1, epochs=2,
                  effective_batch_size=4, lr=0.001, weight_decay=.01, seed=11, tensor_store=store, use_amp=False)
    for fit in ("source", "mg_clip"):
        states = []
        for micro in (2, 4):
            if fit == "source":
                state, meta = train_lora_stage(**kwargs, init_lora=None, objective="std_ce",
                                              seen_classes=[0, 1], micro_batch_size=micro)
                assert meta["optimizer_steps"] == 6
            else:
                state, _ = train_mg_clip_stage(**kwargs, prev_state=None, mg_heads={},
                                               old_classes=[], new_classes=[0, 1], micro_batch_size=micro)
            states.append(state)
        for name in states[0]:
            torch.testing.assert_close(states[0][name], states[1][name], atol=2e-6, rtol=1e-5)


def test_active_matrix_controls_decompose_the_same_cell():
    from mnarm.runners.iccv_uid_and_ckpt import compute_factorial_contrasts

    arms = {a: {"regimes": {"zero_mnar": {"paired": {"macro_f1": v}}}}
            for a, v in (("mean", .41), ("exposure", .435), ("tsvm", .47))}
    contrasts = compute_factorial_contrasts(arms, {})
    assert contrasts["zero_support_status"] == "not_applicable_all_towers_supported"
    scales = contrasts["active_average_controls"]
    assert scales["exposure_minus_mean"]["paired_f1"] == .025
    assert scales["tsvm_minus_exposure"]["paired_f1"] == .035
    assert scales["opcm_minus_exposure"]["paired_f1"] is None


def test_backbone_comparison_allows_different_microbatches_only_with_verified_sampler():
    from mnarm.core.determinism import OPTIMIZER_BATCH_POLICY, comparison_mismatches

    rows = [{"config": {"backbone": bb, "micro_batch_size": size, "effective_batch_size": 64}, "provenance": {}}
            for bb, size in [("clip_b16", 64), ("clip_l14", 32)]]
    assert "micro_batch_size" in comparison_mismatches(rows, axis="backbone")
    for row in rows:
        row["provenance"]["optimizer_batch_policy"] = OPTIMIZER_BATCH_POLICY
    assert comparison_mismatches(rows, axis="backbone") == []
    rows[1]["config"]["effective_batch_size"] = 32
    assert "effective_batch_size" in comparison_mismatches(rows, axis="backbone")


def test_amp_retries_an_overflow_before_counting_the_optimizer_update():
    from mnarm.core.determinism import apply_scaled_update
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        weight = torch.nn.Parameter(torch.tensor(1.0, device=device))
        opt = torch.optim.SGD([weight], lr=0.25)
        scaler = torch.amp.GradScaler(device, init_scale=65536)
        def backward():
            scaler.scale(weight.half().float() * 2.0).backward()

        assert apply_scaled_update(opt, scaler, backward) == 2
        assert weight.item() == 0.5
        assert apply_scaled_update(opt, scaler, backward) == 0
        assert weight.item() == 0.0

        def invalid_backward():
            scaler.scale(weight * float("nan")).backward()

        with pytest.raises(FloatingPointError, match="overflow persisted"):
            apply_scaled_update(opt, scaler, invalid_backward)
        assert weight.item() == 0.0
