"""Comprehensive regression tests for CSS-CT v4 cluster hygiene, controls, RNG, cache, and split-pure aggregation."""

from __future__ import annotations

import csv
import io
import json
import random
import tarfile
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from mnarm.runners.iccv_report import SEQ_ORACLE_ARMS
from mnarm.methods import ALL_MERGE_METHODS
from mnarm.core.determinism import compute_run_fingerprint
from mnarm.data.crisismmd import CRISISMMD_CLASSES, load_crisismmd_contracts, uid_hash
from mnarm.data.protocol_builder import build_p1_p4_contracts, build_stages_from_splits
from mnarm.data.tensor_store import PreprocessedTensorStore
from mnarm.methods import (
    StreamingClassBank,
    analyze_co_observation_graph,
    compute_multimodal_lmnar_loss,
    compute_per_tower_ce_loss,
    compute_standard_ce_loss,
)
from mnarm.models.vlm import attach_qv_lora, l2_normalize
from mnarm.runners.iccv_arm_fit import ABLATION_SPECS
from mnarm.runners.iccv_same_bank import _is_v21_valid
from mnarm.runners.iccv_supplementary import _summarize_piece1
from mnarm.runners.stage_ops import extract_paired_features_cached, train_lora_stage


def _assets_crisismmd_tar() -> Path:
    return Path(__file__).resolve().parents[1] / "assets" / "crisismmd_contracts_json.tar.xz"


def test_real_crisismmd_cluster_fit_cal_has_zero_uid_image_text_overlap() -> None:
    with tarfile.open(_assets_crisismmd_tar(), "r:xz") as tf:
        manifest = json.loads(tf.extractfile(tf.getmember("manifest.json")).read())

    def _norm(rows: list[dict]) -> list[dict]:
        return [
            {
                "uid": r["sample_id"],
                "sample_id": r["sample_id"],
                "group_id": r["sample_id"],
                "label": int(r["label"]),
                "text": "",
                "text_sha256": r["text_sha256"],
                "image": Path(r["image"]),
            }
            for r in rows
        ]

    tr_map = {r["sample_id"]: r for r in manifest["rows"]["train"]}
    for pr in ("P1", "P2", "P3", "P4"):
        out = build_stages_from_splits(
            dataset_name="crisismmd",
            tr_rows=_norm(manifest["rows"]["train"]),
            dev_rows_raw=_norm(manifest["rows"]["dev"]),
            test_rows_raw=_norm(manifest["rows"]["test"]),
            class_names=CRISISMMD_CLASSES,
            orig_prompts=CRISISMMD_CLASSES,
            unseen_prompts=CRISISMMD_CLASSES,
            protocol=pr,
            allow_test=True,
            seed=11,
        )
        fit_uids = {r["uid"] for st in out["stages"] for r in st["fit"]}
        cal_uids = {r["uid"] for r in out["stages"][-1]["calibration_latest_views"]}
        assert not (fit_uids & cal_uids)
        assert not ({tr_map[u]["image"] for u in fit_uids} & {tr_map[u]["image"] for u in cal_uids})
        assert not ({tr_map[u]["text_sha256"] for u in fit_uids} & {tr_map[u]["text_sha256"] for u in cal_uids})
        assert sorted(out["stages"][-1]["seen_classes"]) == list(range(8))

    # Swapping one sample between train and dev MUST change dataset_manifest_sha256
    tr0, dev0 = _norm(manifest["rows"]["train"]), _norm(manifest["rows"]["dev"])
    c_a = build_stages_from_splits(
        dataset_name="crisismmd", tr_rows=tr0, dev_rows_raw=dev0, test_rows_raw=_norm(manifest["rows"]["test"]),
        class_names=CRISISMMD_CLASSES, orig_prompts=CRISISMMD_CLASSES, unseen_prompts=CRISISMMD_CLASSES,
        protocol="P4", allow_test=False, seed=11,
    )
    tr1, dev1 = tr0[:-1], dev0 + [tr0[-1]]
    c_b = build_stages_from_splits(
        dataset_name="crisismmd", tr_rows=tr1, dev_rows_raw=dev1, test_rows_raw=_norm(manifest["rows"]["test"]),
        class_names=CRISISMMD_CLASSES, orig_prompts=CRISISMMD_CLASSES, unseen_prompts=CRISISMMD_CLASSES,
        protocol="P4", allow_test=False, seed=11,
    )
    assert c_a["hashes"]["dataset_manifest_sha256"] != c_b["hashes"]["dataset_manifest_sha256"]


def test_option_a_p1_p2_bank_no_double_counting_and_online_replay_budget(tmp_path: Path) -> None:
    recs = []
    for c in range(8):
        for i in range(60):
            p = tmp_path / "imgs" / f"c{c}_{i}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            if i == 0:
                Image.new("RGB", (8, 8), color=(c * 30 % 255, 80, 120)).save(p)
            recs.append({"uid": f"u_{c}_{i}", "label": c, "text": f"class {c} item {i}", "image": p})

    for pr in ("P1", "P2"):
        c = build_p1_p4_contracts(
            dataset_name="syn", raw_records=recs, class_names=[f"c{i}" for i in range(8)],
            orig_prompts=[f"c{i}" for i in range(8)], unseen_prompts=[f"c{i}" for i in range(8)],
            protocol=pr, allow_test=True, seed=11,
        )
        assert c["stages"][1]["is_completion"] is True
        assert c["stages"][1]["new_classes"] == []
        s1_uids = [r["uid"] for r in c["stages"][0]["fit"]]
        s2_uids = [r["uid"] for r in c["stages"][1]["fit"]]
        assert s1_uids == s2_uids
        exp_new_mod = "image" if pr == "P1" else "text"
        assert all(r["mask"] == [exp_new_mod] for r in c["stages"][1]["bank_new_mod"])
        assert len(c["stages"][1]["bank_new_pair"]) == len(s1_uids)

        # Replay strictly online: B_t subseteq B_{t-1} union fit_t
        for st in c["stages"]:
            allowed = {r["uid"] for r in st["buffer_before"]} | {r["uid"] for r in st["fit"]}
            after_u = {r["uid"] for r in st["buffer_after"]}
            assert len(after_u) <= 256
            assert after_u <= allowed

        # Updating StreamingClassBank with bank_new_mod + bank_new_pair avoids Stage-2 double count
        g = torch.Generator().manual_seed(77)
        x_t = {r["uid"]: l2_normalize(torch.randn(16, generator=g)) for r in recs}
        x_i = {r["uid"]: l2_normalize(torch.randn(16, generator=g)) for r in recs}
        bank = StreamingClassBank()
        for st in c["stages"]:
            bm, bp = st["bank_new_mod"], st["bank_new_pair"]
            tx = [x_t[r["uid"]] for r in bm if "text" in r["mask"]]
            ty = [r["label"] for r in bm if "text" in r["mask"]]
            ix = [x_i[r["uid"]] for r in bm if "image" in r["mask"]]
            iy = [r["label"] for r in bm if "image" in r["mask"]]
            pt = [x_t[r["uid"]] for r in bp]
            pi = [x_i[r["uid"]] for r in bp]
            bank.update_stage(
                u_expert_t=torch.stack(tx) if tx else None, u_base_t=torch.stack(tx) if tx else None, y_t=torch.tensor(ty) if ty else None,
                u_expert_i=torch.stack(ix) if ix else None, u_base_i=torch.stack(ix) if ix else None, y_i=torch.tensor(iy) if iy else None,
                paired_base_t=torch.stack(pt) if pt else None, paired_base_i=torch.stack(pi) if pi else None,
            )
        stats_t = bank.canonical_stats(list(range(8)))["towers"]["text"]
        fit_unique = {r["uid"]: r["label"] for st in c["stages"] for r in st["fit"]}
        assert stats_t["total_samples"] == len(fit_unique)


def test_tower_ce_matches_lmnar_under_full_support_and_bipartite_graph() -> None:
    torch.manual_seed(9)
    seen = [0, 1, 2, 3]
    full_recs = [{"uid": f"u{c}_{k}", "label": c, "mask": ["text", "image"]} for c in seen for k in range(4)]
    g_full = analyze_co_observation_graph(full_recs, seen)
    assert g_full["num_components"] == 1 and g_full["bipartite_components"] == [seen]

    p4_recs = [{"uid": f"e{c}", "label": c, "mask": ["image"]} for c in (0, 1)] + [{"uid": f"l{c}", "label": c, "mask": ["text", "image"]} for c in (2, 3)]
    g_p4 = analyze_co_observation_graph(p4_recs, seen)
    assert g_p4["components"] == [[0, 1], [2, 3]]
    assert g_p4["bipartite_components"] == [[0, 1, 2, 3]]
    assert g_p4["zero_support_by_tower"] == {"text": [0, 1], "image": []}

    p = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1).requires_grad_(True)
    ft, fi = torch.randn(8, 16, requires_grad=True), torch.randn(8, 16, requires_grad=True)
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)

    l_tce = compute_per_tower_ce_loss({"text": ft, "image": fi}, p, 10.0, y, seen)
    g_tce = torch.autograd.grad(l_tce, (p, ft, fi), retain_graph=True)
    l_lm = compute_multimodal_lmnar_loss({"text": ft, "image": fi}, p, 10.0, y, seen, g_full)
    g_lm = torch.autograd.grad(l_lm, (p, ft, fi), retain_graph=True)
    l_std = compute_standard_ce_loss({"text": ft, "image": fi}, p, 10.0, y, seen)

    assert abs(float(l_tce.item() - l_lm.item())) < 1e-6
    for gt, gl in zip(g_tce, g_lm):
        assert float((gt - gl).abs().max().item()) < 1e-6
    assert abs(float(l_tce.item() - l_std.item())) > 1e-3


class _MiniClipForV4(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.text_model = nn.Module()
        self.text_model.q_proj = nn.Linear(dim, dim, bias=False)
        self.text_model.v_proj = nn.Linear(dim, dim, bias=False)
        self.vision_model = nn.Module()
        self.vision_model.q_proj = nn.Linear(dim, dim, bias=False)
        self.vision_model.v_proj = nn.Linear(dim, dim, bias=False)


class _DummyVLMForV4:
    def __init__(self, dim: int = 8) -> None:
        self.device, self.embed_dim, self.logit_scale, self.clip = "cpu", dim, 10.0, _MiniClipForV4(dim)
        self.qv_modules = attach_qv_lora(self.clip, rank=2, alpha=4, init_seed=11)
        self.base_qv_weights = {k: m.base.weight.detach().clone() for k, m in self.qv_modules.items()}

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for m in self.qv_modules.values() for p in (m.lora_a, m.lora_b)]

    def lora_state(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, m in self.qv_modules.items():
            out[f"{k}.lora_a"] = m.lora_a.detach().cpu().clone()
            out[f"{k}.lora_b"] = m.lora_b.detach().cpu().clone()
        return out

    def load_lora_state(self, st: dict[str, torch.Tensor]) -> None:
        if not st:
            self.zero_lora(); return
        with torch.no_grad():
            for k, m in self.qv_modules.items():
                m.lora_a.copy_(st[f"{k}.lora_a"]); m.lora_b.copy_(st[f"{k}.lora_b"])

    def zero_lora(self) -> None:
        with torch.no_grad():
            for m in self.qv_modules.values():
                m.lora_b.zero_()

    def reset_lora(self, seed: int = 11) -> None:
        from mnarm.models.vlm import _fork_seeded_rng
        with _fork_seeded_rng(seed), torch.no_grad():
            for m in self.qv_modules.values():
                nn.init.kaiming_uniform_(m.lora_a, a=2.236)
                m.lora_b.zero_()

    def restore_base_weights(self) -> None:
        with torch.no_grad():
            for k, w in self.base_qv_weights.items():
                self.qv_modules[k].base.weight.copy_(w)

    def encode_text(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
        return l2_normalize(self.clip.text_model.v_proj(self.clip.text_model.q_proj(inp["input_ids"])))

    def encode_image(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
        return l2_normalize(self.clip.vision_model.v_proj(self.clip.vision_model.q_proj(inp["pixel_values"].float())))

    def tokenize_texts(self, texts: list[str]) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(17)
        return {"input_ids": torch.randn(len(texts), self.embed_dim, generator=g)}

    def processor(self, images: list[Image.Image], return_tensors: str = "pt", **_kw) -> dict[str, torch.Tensor]:
        del return_tensors
        return {"pixel_values": torch.stack([self.preprocess_image(im) for im in images], dim=0)}

    def preprocess_image(self, img: Image.Image) -> torch.Tensor:
        v = float(img.getpixel((0, 0))[0]) / 255.0
        return torch.full((self.embed_dim,), v + 0.25)

    def tower_digest(self, tw: str, kind: str, payload: dict[str, torch.Tensor]) -> str:
        from mnarm.models.vlm import tower_digest
        return tower_digest(tw, kind, payload)


def test_rng_isolation_mask_cache_ablation_and_strict_resume(tmp_path: Path) -> None:
    p_img = tmp_path / "img.jpg"
    Image.new("RGB", (8, 8), color=(90, 40, 20)).save(p_img)
    lookup = {
        f"u{i}": {"uid": f"u{i}", "label": i % 4, "text": f"t{i}", "image": p_img}
        for i in range(6)
    }
    vlm = _DummyVLMForV4(8)
    store = PreprocessedTensorStore(lookup, vlm)
    protos = l2_normalize(torch.randn(4, 8))
    recs_txt = [{"uid": "u0", "label": 0, "mask": ["text"]}, {"uid": "u1", "label": 1, "mask": ["text"]}]
    recs_pair = [{"uid": "u0", "label": 0, "mask": ["text", "image"]}, {"uid": "u1", "label": 1, "mask": ["text", "image"]}]

    # 1. RNG isolation across train_lora_stage
    random.seed(999); torch.manual_seed(999)
    exp_rand = random.random(); exp_torch = torch.rand(3).clone()
    random.seed(999); torch.manual_seed(999)
    train_lora_stage(
        vlm=vlm, init_lora=None, records=recs_pair, protos_full=protos, seen_classes=[0, 1],
        objective="tower_ce", stage_idx=1, epochs=1, effective_batch_size=2, micro_batch_size=2,
        lr=1e-2, weight_decay=0.0, seed=11, use_amp=False, tensor_store=store,
    )
    assert random.random() == exp_rand
    assert torch.equal(torch.rand(3), exp_torch)

    # 2. Mask-aware cache key must not reuse empty Stage-1 image cache when Stage 2 becomes paired!
    cache: dict[tuple[str, ...], torch.Tensor] = {}
    t1, i1, _ = extract_paired_features_cached(vlm=vlm, kind="lora", payload={}, records=recs_txt, tensor_store=store, batch_size=2, cache=cache, use_amp=False)
    t2, i2, _ = extract_paired_features_cached(vlm=vlm, kind="lora", payload={}, records=recs_pair, tensor_store=store, batch_size=2, cache=cache, use_amp=False)
    assert t1.shape[0] == 2 and i1.shape[0] == 0
    assert t2.shape[0] == 2 and i2.shape[0] == 2

    # 3. Unconfounded ablation spec & strict v4 resume validation
    ab_map = {n: (b, p, u) for n, b, p, u in ABLATION_SPECS}
    assert ab_map["css_raw_frame"] == ("conjugate_bayes", "marginal_epistemic", False)
    assert ab_map["none_vmf"][2] is True and ab_map["hybrid_vmf"][2] is True

    valid_j = tmp_path / "ICCV_PROTOCOL_RESULTS.json"
    lock_j = tmp_path / "RUN_LOCK.json"
    cfg = {"dataset": "dmd", "backbone": "clip_b16", "protocol": "P4", "seed": 11, "split_seed": 11, "class_order_seed": 11, "mnar_missing_rate": 1.0, "lora_rank": 8, "lora_alpha": 16, "epochs": 3, "effective_batch_size": 32, "lr": 3e-4, "use_amp": True}
    valid_h = {"dataset_manifest_sha256": "abc123", "stage_contract_sha256": "stg456"}
    fp = compute_run_fingerprint(cfg, valid_h, git_commit=None, turbo_kernels=False)
    valid_j.write_text(json.dumps({
        "schema": "mnarm-iccv-protocol-v4", "split": "dev", "config": cfg,
        "provenance": {"run_id": "rid_1", "run_fingerprint": fp, **valid_h},
        "ablation_tsvm": {"css_raw_frame": {}},
        "arms": {**{a: {"regimes": {"raw": {"paired": {"macro_f1": 0.6}}}} for a in (*ALL_MERGE_METHODS, *SEQ_ORACLE_ARMS)}, "tsvm": {"regimes": {"raw": {"paired": {"balanced_ece": 0.1, "macro_f1": 0.6}}, "ncm": {}, "oas_lda": {}, "zero_mnar": {"diagnostics": {"towers": {"text": {"cone_scale_p": 1.0}}}}}}},
    }), encoding="utf8")
    lock_j.write_text(json.dumps({"run_id": "rid_1", "run_fingerprint": fp, "status": "completed", "completed_splits": ["dev"], "git_commit": None, "turbo_kernels": False, "dataset_hashes": valid_h}), encoding="utf8")
    assert _is_v21_valid(valid_j, cfg, valid_h, lock_j, expected_split="dev", expected_git_commit=None, expected_turbo=False) is not None
    assert _is_v21_valid(valid_j, {**cfg, "lr": 3e-5}, valid_h, lock_j, expected_split="dev") is None
    assert _is_v21_valid(valid_j, cfg, {"dataset_manifest_sha256": "tampered", "stage_contract_sha256": "stg456"}, lock_j) is None
    assert _is_v21_valid(valid_j, cfg, {"dataset_manifest_sha256": "abc123", "stage_contract_sha256": "tampered_stg"}, lock_j) is None


def test_supplementary_piece1_never_mixes_dev_and_test(tmp_path: Path) -> None:
    def _write_cell(cell_dir: Path, f1: float, sp: str, seed_v: int) -> None:
        cell_dir.mkdir(parents=True, exist_ok=True)
        rid = f"rid_dmd_{seed_v}_{sp}"
        dh = {"dataset_manifest_sha256": "m_dmd", "stage_contract_sha256": "s_dmd_P4"}
        cfg = {"dataset": "dmd", "backbone": "clip_b16", "protocol": "P4", "seed": seed_v, "class_order_seed": seed_v}
        fp = compute_run_fingerprint(cfg, dh, git_commit="mock_commit_v4", turbo_kernels=False)
        rec = {
            "schema": "mnarm-iccv-protocol-v4", "split": sp,
            "config": cfg,
            "provenance": {"run_id": rid, "run_fingerprint": fp, "git_commit": "mock_commit_v4", **dh},
            "arms": {"tsvm": {"regimes": {"raw": {"paired": {"macro_f1": f1}}, "ncm": {"paired": {"macro_f1": f1}}, "cal_bias": {"paired": {"macro_f1": f1}}, "zero_mnar": {"paired": {"macro_f1": f1}}}}},
        }
        fname = "ICCV_PROTOCOL_TEST_RESULTS.json" if sp == "test" else "ICCV_PROTOCOL_RESULTS.json"
        (cell_dir / fname).write_text(json.dumps(rec), encoding="utf8")
        (cell_dir / "RUN_LOCK.json").write_text(json.dumps({
            "schema": "mnarm-run-lock-v2", "status": "completed", "allow_test": (sp == "test"),
            "completed_splits": [sp], "run_id": rid, "run_fingerprint": fp,
            "git_commit": "mock_commit_v4", "dataset_hashes": dh,
        }), encoding="utf8")

    ms = tmp_path / "multiseed" / "dmd"
    _write_cell(ms / "seed_11" / "clip_b16_same_bank" / "clip_b16_p4", 0.90, "test", 11)
    _write_cell(ms / "seed_22" / "clip_b16_same_bank" / "clip_b16_p4", 0.10, "dev", 22)

    out = _summarize_piece1(tmp_path / "multiseed", tmp_path)
    assert out["balanced"] is False
    assert out["n_common_cells"] == 0
    assert out["arms"]["tsvm"] == {}


def test_l4_t4_optimizations_lossless_parity(tmp_path: Path, monkeypatch) -> None:
    from mnarm.data import tensor_store as ts_mod
    from mnarm.eval.metrics import _macro_f1_from_cm, paired_bootstrap_diff
    from mnarm.runners.stage_ops import encode_prompts_under_payload

    # 1. Vectorized paired_bootstrap_diff exact parity against scalar confusion-matrix draws
    torch.manual_seed(42)
    la, lb = torch.randn(320, 6), torch.randn(320, 6)
    y = torch.randint(0, 6, (320,))
    got = paired_bootstrap_diff(la, lb, y, list(range(6)), n_resamples=300, seed=19)
    pa, pb, k = la.argmax(dim=-1), lb.argmax(dim=-1), 6
    gen = torch.Generator().manual_seed(19)
    ref_diffs = []
    for _ in range(300):
        idx = torch.randint(0, 320, (320,), generator=gen)
        ys = y[idx]
        cma = torch.bincount(k * ys + pa[idx], minlength=k * k).reshape(k, k)
        cmb = torch.bincount(k * ys + pb[idx], minlength=k * k).reshape(k, k)
        ref_diffs.append(_macro_f1_from_cm(cma, list(range(k))) - _macro_f1_from_cm(cmb, list(range(k))))
    ref_t = torch.tensor(ref_diffs, dtype=torch.float64).sort().values
    assert abs(got["ci95_low"] - float(torch.quantile(ref_t, 0.025).item())) < 1e-12
    assert abs(got["ci95_high"] - float(torch.quantile(ref_t, 0.975).item())) < 1e-12

    # 2. Dynamic _auto_gpu_cache + System RAM cap prevents T4 Standard 12.7 GB OOM
    fake_vlm = _DummyVLMForV4(8)
    fake_vlm.device = "cuda"
    fake_vlm.backbone_key = "clip_b16"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (14 * (1024 ** 3), 15 * (1024 ** 3)))
    monkeypatch.setenv("MNARM_ACTIVE_SLOTS", "1")
    assert ts_mod._auto_gpu_cache(fake_vlm, est_images=1000) is True
    monkeypatch.setenv("MNARM_ACTIVE_SLOTS", "2")
    assert ts_mod._auto_gpu_cache(fake_vlm, est_images=1000) is False
    monkeypatch.setattr(ts_mod, "_system_avail_ram_bytes", lambda: 7 * (1024 ** 3))
    p_img = tmp_path / "t4_cap.jpg"
    Image.new("RGB", (8, 8), color=(40, 80, 120)).save(p_img)
    st = PreprocessedTensorStore({"u0": {"uid": "u0", "label": 0, "text": "x", "image": p_img}}, fake_vlm, max_cached_images=25000)
    assert st.gpu_cache is False
    assert st.max_cached_images < 10000

    # 3. Single-load precomputed_sigs + already_loaded=True gives exact same embeddings & prompts
    vlm_cpu = _DummyVLMForV4(8)
    vlm_cpu.encode_prompts_current = lambda ps: l2_normalize(vlm_cpu.encode_text(vlm_cpu.tokenize_texts(ps)))
    recs = [{"uid": "u0", "label": 0, "mask": ["text", "image"]}]
    store_cpu = PreprocessedTensorStore({"u0": {"uid": "u0", "label": 0, "text": "x", "image": p_img}}, vlm_cpu)
    pl = vlm_cpu.lora_state()
    sigs = (vlm_cpu.tower_digest("text", "lora", pl), vlm_cpu.tower_digest("image", "lora", pl))
    t_a, i_a, _ = extract_paired_features_cached(vlm=vlm_cpu, kind="lora", payload=pl, records=recs, tensor_store=store_cpu, batch_size=2, cache={}, use_amp=False)
    vlm_cpu.restore_base_weights(); vlm_cpu.load_lora_state(pl)
    t_b, i_b, _ = extract_paired_features_cached(vlm=vlm_cpu, kind="lora", payload=pl, records=recs, tensor_store=store_cpu, batch_size=2, cache={}, use_amp=False, precomputed_sigs=sigs, already_loaded=True)
    assert torch.equal(t_a, t_b) and torch.equal(i_a, i_b)
    assert torch.equal(
        encode_prompts_under_payload(vlm=vlm_cpu, kind="lora", payload=pl, prompts=["a", "b"], already_loaded=False),
        encode_prompts_under_payload(vlm=vlm_cpu, kind="lora", payload=pl, prompts=["a", "b"], already_loaded=True),
    )
