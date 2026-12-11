"""Unit and end-to-end tests for V6 Closed-Loop Second-Order Continual Multimodal Learning (CS2-CL)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from mnarm.core import load_yaml
from mnarm.methods.bayes_transport import SelfNormalizedBayesTransportHead
from mnarm.methods.closed_loop_v6 import (
    GramFisherConsolidator,
    build_stage_posterior_targets,
    train_closed_loop_v6_stage,
)
from mnarm.methods.merging import merge_task_deltas
from mnarm.methods.reanchor import fit_canonical_reanchor
from mnarm.methods.streaming_bank import StreamingClassBank
from mnarm.models.vlm import attach_qv_lora, l2_normalize, tower_digest
from mnarm.runners.iccv_resume import _is_v21_valid, _requested_arms
from mnarm.runners.iccv_same_bank import run_single_protocol_same_bank


class _MiniTower(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.q_proj = nn.Linear(d, d, bias=False)
        self.attn.v_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.attn.q_proj(x) + self.attn.v_proj(x)).mean(dim=1)


class _MiniClip(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.text_model = _MiniTower(d)
        self.vision_model = _MiniTower(d)


class _MiniVLM:
    def __init__(self, d: int = 16, seed: int = 7) -> None:
        torch.manual_seed(seed)
        self.device = "cpu"
        self.backbone_key = "clip_b16"
        self.rank = 4
        self.alpha = 8
        self.embed_dim = d
        self.logit_scale = 20.0
        self.clip = _MiniClip(d)
        for p in self.clip.parameters():
            p.requires_grad_(False)
        self.qv_modules = attach_qv_lora(self.clip, rank=self.rank, alpha=self.alpha, init_seed=seed)
        self.base_qv_weights = {n: m.base.weight.detach().clone() for n, m in self.qv_modules.items()}

    def encode_text(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.clip.text_model(inp["input_ids"])

    def encode_image(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.clip.vision_model(inp["pixel_values"])

    @torch.no_grad()
    def encode_prompts_current(self, prompts: list[str]) -> torch.Tensor:
        g = torch.Generator().manual_seed(123)
        x = torch.randn(len(prompts), 2, self.embed_dim, generator=g)
        return l2_normalize(self.clip.text_model(x))

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for m in self.qv_modules.values() for p in (m.lora_a, m.lora_b)]

    def lora_state(self) -> dict[str, torch.Tensor]:
        return {f"{n}.{k}": getattr(m, k).detach().cpu().clone() for n, m in self.qv_modules.items() for k in ("lora_a", "lora_b")}

    def load_lora_state(self, state: dict[str, torch.Tensor]) -> None:
        if not state:
            self.zero_lora()
            return
        with torch.no_grad():
            for n, m in self.qv_modules.items():
                m.lora_a.data.copy_(state[f"{n}.lora_a"])
                m.lora_b.data.copy_(state[f"{n}.lora_b"])

    def zero_lora(self) -> None:
        with torch.no_grad():
            for m in self.qv_modules.values():
                m.lora_b.zero_()

    def reset_lora(self, seed: int = 11) -> None:
        self.restore_base_weights()
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for m in self.qv_modules.values():
                m.lora_a.data.normal_(0.0, 0.2, generator=g)
                m.lora_b.zero_()

    def restore_base_weights(self) -> None:
        with torch.no_grad():
            for n, m in self.qv_modules.items():
                m.base.weight.data.copy_(self.base_qv_weights[n])

    def apply_dense_delta(self, delta: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.zero_lora()
            for n, m in self.qv_modules.items():
                m.base.weight.data.copy_(self.base_qv_weights[n] + delta.get(n, torch.zeros_like(self.base_qv_weights[n])))

    def extract_lora_delta(self, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sc = float(self.alpha) / float(self.rank)
        return {n: sc * (state[f"{n}.lora_b"].float() @ state[f"{n}.lora_a"].float()).cpu() for n in self.qv_modules}

    def tower_digest(self, tower: str, kind: str, payload: dict[str, torch.Tensor]) -> str:
        return tower_digest(tower, kind, payload)


class _MiniStore:
    def __init__(self, tensors: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.tensors = tensors

    def make_batch_specs(self, records: list[dict[str, Any]], batch_size: int, shuffle: bool = False):
        by_v: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for r in records:
            by_v.setdefault(tuple(sorted(set(r["mask"]))), []).append(r)
        out = []
        for views, rs in sorted(by_v.items()):
            for i in range(0, len(rs), batch_size):
                out.append((views, rs[i : i + batch_size]))
        return out

    def collate_chunk(self, views: tuple[str, ...], chunk: list[dict[str, Any]]) -> dict[str, Any]:
        b: dict[str, Any] = {
            "label": torch.tensor([int(r["label"]) for r in chunk], dtype=torch.long),
            "sample_id": [str(r["uid"]) for r in chunk],
        }
        if "text" in views:
            b["input_ids"] = torch.stack([self.tensors[str(r["uid"])][0] for r in chunk], dim=0)
            b["attention_mask"] = torch.ones((len(chunk), int(b["input_ids"].shape[1])), dtype=torch.long)
        if "image" in views:
            b["pixel_values"] = torch.stack([self.tensors[str(r["uid"])][1] for r in chunk], dim=0)
        return b

    def iter_batches(self, records: list[dict[str, Any]], batch_size: int, shuffle: bool = False):
        for views, chunk in self.make_batch_specs(records, batch_size=batch_size, shuffle=shuffle):
            yield views, self.collate_chunk(views, chunk)


def test_gram_fisher_consolidation_beats_mergers_and_is_mnar_immune() -> None:
    vlm = _MiniVLM(d=16, seed=3)
    cons = GramFisherConsolidator(vlm)
    g = torch.Generator().manual_seed(42)
    q_orth, _ = torch.linalg.qr(torch.randn(16, 16, generator=g).double())
    stage_xs, deltas = [], []
    for t in range(4):
        sub = q_orth[:, 4 * t : 4 * (t + 1)]
        x_t = (torch.randn(32, 4, generator=g).double() @ sub.T)
        g_t = (x_t.T @ x_t) / 32.0
        stage_xs.append(x_t)
        d_map: dict[str, torch.Tensor] = {}
        for blk, (_, qk, vk) in cons.blocks.items():
            w_t = torch.randn(16, 4, generator=g).double() @ sub.T
            d_map[qk] = w_t.float()
            d_map[vk] = (0.5 * w_t).float()
        deltas.append(d_map)
        cons.stages_info.append({
            "stage": t + 1, "is_completion": False, "gamma": {"text": 2.0, "image": 2.0},
            "fit_grams": {blk: g_t for blk in cons.blocks},
        })
    for blk in cons.blocks:
        cons.prior_gram_sum[blk] = sum(e["fit_grams"][blk] for e in cons.stages_info)
    cons.prior_weight_sum = {"text": 4.0, "image": 4.0}

    d_gf = cons.consolidate(deltas, prior_alpha=0.10, ridge_frac=0.01)
    d_mean = merge_task_deltas(deltas, "mean", rank_per_task=4)
    d_opcm = merge_task_deltas(deltas, "opcm", rank_per_task=4)
    d_tsvm = merge_task_deltas(deltas, "tsvm", rank_per_task=4)

    def _func_mse(dm: dict[str, torch.Tensor]) -> float:
        err = 0.0
        for t, x_t in enumerate(stage_xs):
            for k in dm:
                err += float(((dm[k].double() - deltas[t][k].double()) @ x_t.T).square().mean().item())
        return err

    mse_gf = _func_mse(d_gf)
    assert mse_gf < _func_mse(d_mean) * 0.5
    assert mse_gf < _func_mse(d_opcm) * 0.7
    assert mse_gf < _func_mse(d_tsvm) * 0.7

    # Zero-support MNAR dead stage (gamma = 0) leaves d_gf bit-identical
    zero_d = {k: torch.zeros_like(v) for k, v in deltas[0].items()}
    cons.stages_info.append({"stage": 5, "is_completion": False, "gamma": {"text": 0.0, "image": 0.0}, "fit_grams": {blk: torch.eye(16, dtype=torch.float64) for blk in cons.blocks}})
    d_gf_mnar = cons.consolidate([*deltas, zero_d], prior_alpha=0.10, ridge_frac=0.01)
    for k in d_gf:
        assert torch.allclose(d_gf[k], d_gf_mnar[k], atol=1e-6)

    # Completion stage replaces previous stage cleanly without double counting
    cons2 = GramFisherConsolidator(vlm)
    cons2.stages_info = [
        {"stage": 1, "is_completion": False, "gamma": {"text": 2.0, "image": 2.0}, "fit_grams": {blk: cons.stages_info[0]["fit_grams"][blk] for blk in cons.blocks}},
        {"stage": 2, "is_completion": True, "gamma": {"text": 3.0, "image": 3.0}, "fit_grams": {blk: cons.stages_info[1]["fit_grams"][blk] for blk in cons.blocks}},
    ]
    cons2.prior_gram_sum = {blk: cons.stages_info[1]["fit_grams"][blk] for blk in cons.blocks}
    cons2.prior_weight_sum = {"text": 1.0, "image": 1.0}
    d_comp = cons2.consolidate([deltas[0], deltas[1]], prior_alpha=0.10, ridge_frac=0.01)
    cons_only1 = GramFisherConsolidator(vlm)
    cons_only1.stages_info = [{"stage": 2, "is_completion": False, "gamma": {"text": 3.0, "image": 3.0}, "fit_grams": {blk: cons.stages_info[1]["fit_grams"][blk] for blk in cons.blocks}}]
    cons_only1.prior_gram_sum = cons2.prior_gram_sum
    cons_only1.prior_weight_sum = cons2.prior_weight_sum
    d_ref = cons_only1.consolidate([deltas[1]], prior_alpha=0.10, ridge_frac=0.01)
    for k in d_comp:
        assert torch.allclose(d_comp[k], d_ref[k], atol=1e-6)


def test_loo_guarded_reanchor_and_conjugate_bayes_v6() -> None:
    g = torch.Generator().manual_seed(9)
    n, d = 40, 32
    u0 = l2_normalize(torch.randn(n, d, generator=g))
    # Pure zero-drift small finite-sample noise -> loo_guard should stay inactive (exact identity)
    um_noise = l2_normalize(u0 + 0.03 * torch.randn(n, d, generator=g))
    res_noise = fit_canonical_reanchor(u0, um_noise, anchor_weight=0.05, loo_guard=True)
    assert res_noise["active"] is False
    assert torch.allclose(res_noise["q_mat"], torch.eye(d), atol=1e-6)

    # Genuine 25-degree orthogonal rotation -> loo_guard activates and recovers alignment
    theta = math.radians(25.0)
    rot = torch.eye(d)
    for k in range(0, 8, 2):
        rot[k, k] = math.cos(theta); rot[k, k + 1] = -math.sin(theta)
        rot[k + 1, k] = math.sin(theta); rot[k + 1, k + 1] = math.cos(theta)
    um_rot = l2_normalize(u0 @ rot.T + 0.01 * torch.randn(n, d, generator=g))
    res_rot = fit_canonical_reanchor(u0, um_rot, anchor_weight=0.05, loo_guard=True)
    assert res_rot["active"] is True
    assert res_rot["cos_after"] > res_rot["cos_before"] + 0.02

    # conjugate_bayes stays backward-compatible while conjugate_bayes_v6 fits cleanly with adaptive n0_eb
    bank = StreamingClassBank()
    protos = l2_normalize(torch.randn(4, d, generator=g))
    tx = l2_normalize(torch.cat([protos[c].unsqueeze(0) + 0.1 * torch.randn(12, d, generator=g) for c in range(4)], 0))
    ty = torch.tensor([c for c in range(4) for _ in range(12)], dtype=torch.long)
    ix = l2_normalize(torch.cat([protos[c].unsqueeze(0) + 0.1 * torch.randn(12, d, generator=g) for c in range(2)], 0))
    iy = torch.tensor([c for c in range(2) for _ in range(12)], dtype=torch.long)
    bank.update_stage(u_expert_t=tx, u_base_t=tx, y_t=ty, u_expert_i=ix, u_base_i=ix, y_i=iy, paired_base_t=tx[:24], paired_base_i=ix)
    st = bank.canonical_stats([0, 1, 2, 3])
    h_v5a = SelfNormalizedBayesTransportHead(bridge_mode="conjugate_bayes").fit_from_sufficient_stats(st["towers"], None, None, protos, [0, 1, 2, 3], paired_moments=st["paired_moments"])
    h_v5b = SelfNormalizedBayesTransportHead(bridge_mode="conjugate_bayes").fit_from_sufficient_stats(st["towers"], None, None, protos, [0, 1, 2, 3], paired_moments=st["paired_moments"])
    h_v6 = SelfNormalizedBayesTransportHead(bridge_mode="conjugate_bayes_v6").fit_from_sufficient_stats(st["towers"], None, None, protos, [0, 1, 2, 3], paired_moments=st["paired_moments"])
    assert torch.allclose(h_v5a.weights["image"], h_v5b.weights["image"], atol=1e-7)
    assert h_v6.weights["image"].shape == (4, d) and torch.isfinite(h_v6.weights["image"]).all()


def test_inactive_tower_exact_zero_delta_and_e2e_v6_same_bank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = 16
    vlm = _MiniVLM(d=d, seed=11)
    g = torch.Generator().manual_seed(77)
    class_mu_t = l2_normalize(torch.randn(4, d, generator=g))
    class_mu_i = l2_normalize(torch.randn(4, d, generator=g))
    protos_full = l2_normalize(torch.randn(4, d, generator=g))  # intentionally misaligned static prompts
    unseen_protos = l2_normalize(torch.randn(4, d, generator=g))

    tensors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    recs_s1, recs_s2, dev_rows, cal_rows = [], [], [], []
    for c in range(4):
        for j in range(10):
            uid = f"tr_{c}_{j}"
            tensors[uid] = (class_mu_t[c].unsqueeze(0).repeat(2, 1) + 0.12 * torch.randn(2, d, generator=g),
                            class_mu_i[c].unsqueeze(0).repeat(2, 1) + 0.12 * torch.randn(2, d, generator=g))
            if c in (0, 1):
                # Stage 1: class 0 paired, class 1 text-only -> image has ONLY 1 class (must freeze!)
                recs_s1.append({"uid": uid, "label": c, "mask": ["text", "image"] if c == 0 else ["text"], "group_id": uid})
            else:
                recs_s2.append({"uid": uid, "label": c, "mask": ["text", "image"], "group_id": uid})
        for j in range(4):
            duid = f"dv_{c}_{j}"
            tensors[duid] = (class_mu_t[c].unsqueeze(0).repeat(2, 1) + 0.12 * torch.randn(2, d, generator=g),
                             class_mu_i[c].unsqueeze(0).repeat(2, 1) + 0.12 * torch.randn(2, d, generator=g))
            dev_rows.append({"uid": duid, "label": c, "mask": ["text", "image"], "group_id": duid})
            cal_rows.append({"uid": duid, "label": c, "mask": ["text", "image"], "group_id": duid})

    store = _MiniStore(tensors)
    b0_cache = {"text": {}, "image": {}}
    with torch.inference_mode():
        for uid, (xt, xi) in tensors.items():
            b0_cache["text"][uid] = vlm.encode_text({"input_ids": xt.unsqueeze(0)})[0]
            b0_cache["image"][uid] = vlm.encode_image({"pixel_values": xi.unsqueeze(0)})[0]

    # Verify Stage-1 inactive image tower freezes bit-exact to 0.0
    tx1 = torch.stack([b0_cache["text"][r["uid"]] for r in recs_s1], 0)
    ty1 = torch.tensor([r["label"] for r in recs_s1], dtype=torch.long)
    ix1 = torch.stack([b0_cache["image"][r["uid"]] for r in recs_s1 if "image" in r["mask"]], 0)
    iy1 = torch.tensor([r["label"] for r in recs_s1 if "image" in r["mask"]], dtype=torch.long)
    tf1 = {"text_x": tx1, "text_y": ty1, "image_x": ix1, "image_y": iy1, "paired_t": tx1[:10], "paired_i": ix1}
    targets1 = build_stage_posterior_targets(
        prev_bank=StreamingClassBank(), tf_b0_mod=tf1, tf_b0_pair=tf1,
        records=recs_s1, protos_full=protos_full, seen_so_far=[0, 1], fallback_scale=20.0,
    )
    assert targets1["towers"]["text"]["active"] is True
    assert targets1["towers"]["image"]["active"] is False
    s1_state, meta1 = train_closed_loop_v6_stage(
        vlm=vlm, records=recs_s1, posterior_targets=targets1, base0_cache=b0_cache,
        stage_idx=1, epochs=2, effective_batch_size=8, micro_batch_size=8, lr=5e-3,
        weight_decay=1e-4, seed=11, use_amp=False, tensor_store=store,
    )
    assert meta1["active_towers"] == ["text"]
    s1_delta = vlm.extract_lora_delta(s1_state)
    for k, v in s1_delta.items():
        if k.startswith("vision_model."):
            assert float(v.abs().max().item()) == 0.0

    # End-to-end run_single_protocol_same_bank with V6 arms_subset
    fake_ds = {
        "name": "disaster_m3", "protocol": "P4", "orig_prompts": [f"p{i}" for i in range(4)],
        "unseen_prompts": [f"u{i}" for i in range(4)], "early_classes": [0, 1], "late_classes": [2, 3],
        "stages": [
            {"stage": 1, "new_classes": [0, 1], "seen_classes": [0, 1], "fit": recs_s1, "bank_new_mod": recs_s1, "bank_new_pair": recs_s1[:10], "buffer_before": [], "joint_before": [], "calibration_latest_views": cal_rows[:8]},
            {"stage": 2, "new_classes": [2, 3], "seen_classes": [0, 1, 2, 3], "fit": recs_s2, "bank_new_mod": recs_s2, "bank_new_pair": recs_s2, "buffer_before": [], "joint_before": recs_s1, "calibration_latest_views": cal_rows},
        ],
        "dev": dev_rows, "test": [], "lookup": {},
        "hashes": {"dataset_manifest_sha256": "m_sha", "stage_contract_sha256": "s_sha", "observed_schedule_sha256": "o_sha", "exposure_schedule_sha256": "e_sha"},
    }
    monkeypatch.setattr("mnarm.runners.iccv_same_bank.load_benchmark_contracts", lambda *a, **k: fake_ds)
    cfg = {
        "dataset": "disaster_m3", "protocol": "P4", "backbone": "clip_b16", "model_id": "mini",
        "recipe_version": "v6", "include_cs2_cl_v6": True, "include_author_sota_v5": True,
        "val_scale_mergers": False, "include_mg_clip": False, "ranpac_m_dim": 32,
        "seed": 11, "deterministic": True, "use_amp": False, "lora_rank": 4, "lora_alpha": 8,
        "epochs": 1, "effective_batch_size": 8, "micro_batch_size": 8, "eval_batch_size": 16,
        "lr": 1e-3, "weight_decay": 1e-4, "shrinkage": None,
        "arms_subset": ["theta0_frozen", "mean", "tsvm", "opcm", "ranpac", "fecam", "cs2_cl", "cs2_cl_em_opcm", "cs2_cl_gram_only"],
    }
    assert set(cfg["arms_subset"]) == _requested_arms(cfg)
    out_dir = tmp_path / "v6_e2e"
    res = run_single_protocol_same_bank(cfg, tmp_path, tmp_path, out_dir, vlm, protos_full, unseen_protos, store, {}, base0_cache=b0_cache)  # type: ignore[arg-type]
    for arm in cfg["arms_subset"]:
        assert arm in res["arms"], f"Missing arm {arm}"
    assert "v6_bootstrap" in res["arms"]["cs2_cl"]
    assert "cs2_cl_vs_theta0_frozen" in res["arms"]["cs2_cl"]["v6_bootstrap"]
    assert "cs2_cl_vs_opcm" in res["arms"]["cs2_cl"]["v6_bootstrap"]
    valid_cached = _is_v21_valid(out_dir / "ICCV_PROTOCOL_RESULTS.json", cfg, fake_ds["hashes"], out_dir / "RUN_LOCK.json", expected_split="dev")
    assert valid_cached is not None

    # Verify COLAB_FREE_TURBO 5-arm subset skips V5 stage_expert completely and renders cleanly without tsvm
    cfg_turbo = {**cfg, "arms_subset": ["theta0_frozen", "ranpac", "fecam", "cs2_cl", "cs2_cl_em_opcm"]}
    out_turbo = tmp_path / "v6_turbo"
    res_turbo = run_single_protocol_same_bank(cfg_turbo, tmp_path, tmp_path, out_turbo, vlm, protos_full, unseen_protos, store, {}, base0_cache=b0_cache)  # type: ignore[arg-type]
    assert set(res_turbo["arms"].keys()) == set(cfg_turbo["arms_subset"])
    assert not any(u.get("arm") == "stage_expert" for u in res_turbo.get("training_updates", []))
    assert _is_v21_valid(out_turbo / "ICCV_PROTOCOL_RESULTS.json", cfg_turbo, fake_ds["hashes"], out_turbo / "RUN_LOCK.json", expected_split="dev") is not None


def test_v6_configs_and_fast_pilot_notebook() -> None:
    repo = Path(__file__).resolve().parents[1]
    for ds in ("crisismmd", "disaster_m3", "dmd", "incidents_vqa", "scienceqa_mm8"):
        c = load_yaml(repo / "configs" / f"iccv_{ds}_clip_v6.yaml")
        assert c["recipe_version"] == "v6" and c["include_cs2_cl_v6"] is True and c["backbone"] == "clip_b16"
    nb_p = repo / "colab" / "ICCV_V6_ClosedLoop_FastPilot_ColabWeb.ipynb"
    raw = nb_p.read_text(encoding="utf8")
    assert "$" not in raw
    nb = json.loads(raw)
    c1 = "".join(nb["cells"][1]["source"])
    c4 = "".join(nb["cells"][4]["source"])
    assert 'REPO_BRANCH = "feat/closed-loop-v6"' in c1
    assert "COLAB_FREE_TURBO = True" in c1
    assert "V5_REF_B16" in c4 and "per-protocol checkpoint" in c4
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            compile("".join(cell["source"]), f"{nb_p.name}:cell_{idx}", "exec")


def test_hw_bf16_excludes_sm75_t4_emulation(monkeypatch: pytest.MonkeyPatch) -> None:
    from mnarm.core.determinism import current_hardware_signature, hw_bf16_supported

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _i=0: type("P", (), {"total_memory": 15 * 1024**3})())

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (7, 5))
    assert hw_bf16_supported() is False
    assert current_hardware_signature(use_amp=True)["amp_dtype"] == "float16"

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: (8, 0))
    assert hw_bf16_supported() is True
    assert current_hardware_signature(use_amp=True)["amp_dtype"] == "bfloat16"


def test_gram_hook_no_fp16_autocast_overflow() -> None:
    d = 8
    vlm = _MiniVLM(d=d, seed=5)
    cons = GramFisherConsolidator(vlm)
    # 100,000 tokens of ~1.0 magnitude -> diagonal sum ~100,000 > FP16_MAX (65,504); must not overflow under autocast!
    x_big = torch.ones((500, 200, d), dtype=torch.float32)
    store = _MiniStore({"u0": (x_big[0], x_big[0])})

    class _BigStore:
        def iter_batches(self, records, batch_size, shuffle=False):
            yield ("image",), {"pixel_values": x_big, "label": torch.zeros(500, dtype=torch.long), "sample_id": ["u0"] * 500}

    with torch.amp.autocast(device_type="cpu", dtype=torch.float16, enabled=True):
        grams = cons._capture_records_grams(vlm, _BigStore(), [{"uid": "u0", "label": 0, "mask": ["image"]}], batch_size=500, use_amp=False)  # type: ignore[arg-type]
    assert grams
    for blk, g_mat in grams.items():
        assert torch.isfinite(g_mat).all(), f"Non-finite Gram on {blk}"
        chol = torch.linalg.cholesky(0.5 * (g_mat + g_mat.T) + 1e-2 * torch.eye(d, dtype=torch.float64))
        assert torch.isfinite(chol).all()
    del store
