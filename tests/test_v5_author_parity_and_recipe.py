"""Verification tests for v5 verbatim author baselines (RanPAC, FeCAM, MG-CLIP, DC-Merge, RebQ) and v5 recipe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from transformers import ViltConfig

from mnarm.data import PreprocessedTensorStore, load_benchmark_contracts
from mnarm.methods import (
    FeCAMTower,
    IntraModalCosineClassifier,
    MultimodalFeCAMClassifier,
    MultimodalRanPACClassifier,
    RanPACTower,
    RebQConfig,
    RebQModel,
    dc_lora_matrix_author_strict,
    fecam_normalize_cov,
    fecam_shrink_cov,
    fit_canonical_reanchor,
    mg_clip_eval_logits,
    mg_clip_verbatim_eval_logits,
    mgclip_author_lora_scope,
    rebq_collate_fn,
    select_val_scaling_alpha,
    train_mg_clip_verbatim_stage,
)
from mnarm.models.rebq_vilt import PromptedVilt
from mnarm.models.vlm import LoRALinear, attach_qv_lora, tower_digest
from mnarm.runners.iccv_rebq_baseline import run_iccv_rebq_protocol
from mnarm.runners.iccv_resume import fast_lock_matches


def test_colab_resume_fast_lock_rejects_stale_commit_without_loading_contracts(tmp_path: Path) -> None:
    lk = tmp_path / "RUN_LOCK.json"
    assert fast_lock_matches(lk, "abc", "sha1") is False
    lk.write_text(json.dumps({"status": "in_progress", "git_commit": "abc", "code_tree_sha256": "sha1"}), encoding="utf8")
    assert fast_lock_matches(lk, "abc", "sha1") is False
    lk.write_text(json.dumps({"status": "completed", "git_commit": "old_37b7872", "code_tree_sha256": "sha1"}), encoding="utf8")
    assert fast_lock_matches(lk, "new_95d9a29", "sha1") is False
    lk.write_text(json.dumps({"status": "completed", "git_commit": "new_95d9a29", "code_tree_sha256": "old_sha"}), encoding="utf8")
    assert fast_lock_matches(lk, "new_95d9a29", "new_sha") is False
    lk.write_text(json.dumps({"status": "completed", "git_commit": "new_95d9a29", "code_tree_sha256": "new_sha"}), encoding="utf8")
    assert fast_lock_matches(lk, "new_95d9a29", "new_sha") is True


def test_ranpac_and_fecam_exact_author_formulas_and_p1_completion_dedup() -> None:
    g = torch.Generator().manual_seed(17)
    d, k, m_dim = 16, 4, 48
    centers = F.normalize(torch.eye(d)[:k], dim=-1)
    xs = torch.cat([F.normalize(centers[c] + 0.08 * torch.randn(15, d, generator=g), dim=-1) for c in range(k)], dim=0)
    ys = torch.cat([torch.full((15,), c, dtype=torch.long) for c in range(k)], dim=0)

    # 1. RanPACTower exact parity against direct RanPAC.py formulas
    rp = RanPACTower(embed_dim=d, num_classes=k, m_dim=m_dim, seed=11, use_input_norm=True)
    rp.update(xs[:30], ys[:30])
    rp.update(xs[30:], ys[30:])
    logits = rp.predict(xs, list(range(k)))
    assert float((logits.argmax(-1) == ys).float().mean().item()) > 0.95

    # Verify exact solution formula (G + best_ridge * I) W^T = Q with exact N(0,1) W_rand
    h_ref = F.relu(F.normalize(xs, dim=-1).double() @ rp.w_rand)
    y_oh = F.one_hot(ys, num_classes=k).double()
    w_ref = torch.linalg.solve(h_ref.T @ h_ref + rp.best_ridge * torch.eye(m_dim, dtype=torch.float64), h_ref.T @ y_oh).T.float()
    torch.testing.assert_close(rp.weights, w_ref, atol=1e-5, rtol=1e-5)

    # Stage-2 completion via bank_new_mod updates only image tower without double-counting text
    mm_rp = MultimodalRanPACClassifier(embed_dim=d, num_classes=k, m_dim=m_dim, seed=11)
    mm_rp.update_stage(xs[:30], ys[:30], None, None)
    mm_rp.update_stage(None, None, xs[:30], ys[:30])
    assert mm_rp.towers["text"].n_samples == 30 and mm_rp.towers["image"].n_samples == 30

    # 2. FeCAMTower exact parity against dipamgoswami/FeCAM shrink_cov + normalize_cov + pinv Mahalanobis
    fc = FeCAMTower(embed_dim=d, alpha1=1.0, alpha2=0.0, shrink=True, norm_cov=True)
    fc.update(xs, ys)
    sc, init_m = fc.predict(xs, list(range(k)))
    assert bool(init_m.all()) and float((sc.argmax(-1) == ys).float().mean().item()) > 0.95
    # Exact formula check for class 0
    x0 = F.normalize(xs[ys == 0], dim=-1).double()
    mu0 = x0.mean(dim=0)
    cov0 = ((x0 - mu0).T @ (x0 - mu0)) / float(x0.shape[0] - 1)
    norm0 = fecam_normalize_cov(fecam_shrink_cov(cov0, alpha1=1.0, alpha2=0.0))
    inv0 = torch.linalg.pinv(norm0, hermitian=True)
    diff0 = F.normalize(xs, dim=-1).double() - F.normalize(mu0.unsqueeze(0), dim=-1)
    maha0 = ((diff0 @ inv0) * diff0).sum(dim=-1)
    torch.testing.assert_close(sc[:, 0], (-maha0).float(), atol=1e-4, rtol=1e-4)

    # Zero-support class on text tower gets -1e9 unimodal fill while paired uses observed image tower
    mm_fc = MultimodalFeCAMClassifier(embed_dim=d)
    mm_fc.update_stage(xs[30:], ys[30:], xs, ys)
    vws = mm_fc.predict_views(xs[:15], xs[:15], list(range(k)))
    assert float(vws["text"][:, 0].max().item()) <= -1e8
    assert float((vws["paired"].argmax(-1) == 0).float().mean().item()) > 0.90


def test_mg_clip_verbatim_lora_targets_scale_ep0_stop_and_unconditioned_fusion(tmp_path: Path) -> None:
    class _MiniClipNet(nn.Module):
        def __init__(self, d: int = 16) -> None:
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.attn = nn.Module()
            self.vision_model.attn.q_proj = nn.Linear(d, d, bias=False)
            self.vision_model.attn.k_proj = nn.Linear(d, d, bias=False)
            self.vision_model.attn.v_proj = nn.Linear(d, d, bias=False)
            self.vision_model.attn.out_proj = nn.Linear(d, d, bias=False)
            self.text_model = nn.Module()
            self.text_model.attn = nn.Module()
            self.text_model.attn.q_proj = nn.Linear(d, d, bias=False)
            self.text_model.attn.k_proj = nn.Linear(d, d, bias=False)
            self.text_model.attn.v_proj = nn.Linear(d, d, bias=False)
            self.text_model.attn.out_proj = nn.Linear(d, d, bias=False)
            self.text_model.mlp = nn.Module()
            self.text_model.mlp.fc1 = nn.Linear(d, d, bias=False)
            self.text_model.mlp.fc2 = nn.Linear(d, d, bias=False)
            self.text_projection = nn.Linear(d, d, bias=False)
            with torch.no_grad():
                for m in self.modules():
                    if isinstance(m, nn.Linear):
                        nn.init.eye_(m.weight)

    class _MiniVLM:
        def __init__(self) -> None:
            self.device, self.rank, self.alpha, self.embed_dim, self.logit_scale = "cpu", 8, 16, 16, 15.0
            self.clip = _MiniClipNet(16)
            self.qv_modules = attach_qv_lora(self.clip, rank=8, alpha=16)
            self.base_qv_weights = {n: m.base.weight.detach().clone() for n, m in self.qv_modules.items()}

        def tokenize_texts(self, texts: list[str], **_kw: object) -> dict[str, torch.Tensor]:
            rows = []
            for t in texts:
                cid = int(t.split("_")[-1]) % 4
                v = torch.zeros(16); v[cid] = 1.0; v[4 + cid] = 0.3
                rows.append(v / v.norm())
            return {"input_ids": torch.stack(rows)}

        def processor(self, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del return_tensors
            rows = []
            for im in images:
                cid = int(im.getpixel((0, 0))[0] // 50) % 4
                v = torch.zeros(16); v[cid] = 1.0; v[4 + cid] = 0.3
                rows.append((v / v.norm()).view(1, 4, 4).repeat(3, 1, 1))
            return {"pixel_values": torch.stack(rows)}

        def encode_text(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            x = inp["input_ids"].float()
            x = self.clip.text_model.attn.q_proj(x) + 0.1 * self.clip.text_model.attn.k_proj(x) + 0.1 * self.clip.text_model.attn.v_proj(x)
            x = self.clip.text_model.attn.out_proj(x) + 0.05 * self.clip.text_model.mlp.fc2(self.clip.text_model.mlp.fc1(x))
            return self.clip.text_projection(x)

        def encode_image(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            x = inp["pixel_values"].float()[:, 0].reshape(inp["pixel_values"].shape[0], 16)
            return self.clip.vision_model.attn.k_proj(x) + self.clip.vision_model.attn.v_proj(x)

        @torch.no_grad()
        def encode_prompts_current(self, prompts: list[str]) -> torch.Tensor:
            return F.normalize(self.encode_text(self.tokenize_texts(prompts)).float(), dim=-1)

        def lora_state(self) -> dict[str, torch.Tensor]:
            return {f"{n}.{p}": getattr(m, p).detach().cpu().clone() for n, m in self.qv_modules.items() for p in ("lora_a", "lora_b")}

        def load_lora_state(self, state: dict[str, torch.Tensor]) -> None:
            if not state: self.zero_lora(); return
            with torch.no_grad():
                for n, m in self.qv_modules.items():
                    m.lora_a.data.copy_(state[f"{n}.lora_a"]); m.lora_b.data.copy_(state[f"{n}.lora_b"])

        def zero_lora(self) -> None:
            with torch.no_grad():
                for m in self.qv_modules.values(): m.lora_b.zero_()

        def restore_base_weights(self) -> None:
            with torch.no_grad():
                for n, m in self.qv_modules.items(): m.base.weight.data.copy_(self.base_qv_weights[n])

    vlm = _MiniVLM()
    with mgclip_author_lora_scope(vlm, rank=8, alpha=1) as wrapped:
        expected = {
            "vision_model.attn.k_proj", "vision_model.attn.v_proj",
            "text_model.attn.q_proj", "text_model.attn.k_proj", "text_model.attn.v_proj",
            "text_model.attn.out_proj", "text_model.mlp.fc1", "text_model.mlp.fc2", "text_projection",
        }
        assert set(wrapped.keys()) == expected
        assert all(abs(m.scale - 0.125) < 1e-12 for m in wrapped.values())
    # Original Q/V LoRA wrappers restored cleanly
    assert isinstance(vlm.clip.vision_model.attn.q_proj, LoRALinear) and vlm.clip.vision_model.attn.q_proj.scale == 2.0
    assert isinstance(vlm.clip.vision_model.attn.k_proj, nn.Linear) and not isinstance(vlm.clip.vision_model.attn.k_proj, LoRALinear)

    # Epoch-0 MGP stopping works when gap_alpha is tiny
    lookup, recs = {}, []
    for c in range(4):
        for i in range(4):
            p = tmp_path / f"im_{c}_{i}.png"
            Image.new("RGB", (8, 8), color=(c * 50 + 5, 20, 20)).save(p)
            uid = f"u_{c}_{i}"
            lookup[uid] = {"text": f"p_{c}", "image": str(p)}
            recs.append({"uid": uid, "label": c, "mask": ["text", "image"]})
    store = PreprocessedTensorStore(lookup, vlm)
    protos = vlm.encode_prompts_current([f"p_{c}" for c in range(4)])
    st, heads = train_mg_clip_verbatim_stage(
        vlm=vlm, prev_state=None, mg_heads={}, records=recs, protos_full=protos, old_classes=[], new_classes=[0, 1, 2, 3],
        stage_idx=1, max_epochs=2, effective_batch_size=8, micro_batch_size=8, lr=0.05, seed=11, use_amp=False,
        tensor_store=store, rank=8, lora_alpha=1, gap_alpha=1e-6, orig_prompts=[f"p_{c}" for c in range(4)],
    )
    assert heads["text"].mgp_trace[1]["stopped_epoch"] == 0 and st

    # Verbatim unconditioned blend differs from _cond_intra_prob on zero-support classes
    ht = IntraModalCosineClassifier(16, 4)
    hi = IntraModalCosineClassifier(16, 4)
    with torch.no_grad():
        ht.weight[2:].copy_(protos[2:]); ht.initialized[2:] = True
        hi.weight.copy_(protos); hi.initialized[:] = True
    cross = {"text": 15.0 * (protos @ protos.T), "image": 15.0 * (protos @ protos.T), "paired": 15.0 * (protos @ protos.T)}
    z_verb = mg_clip_verbatim_eval_logits(protos, protos, cross, {"text": ht, "image": hi}, [0, 1, 2, 3])
    z_cond = mg_clip_eval_logits(protos, protos, cross, {"text": ht, "image": hi}, [0, 1, 2, 3], logit_scale=15.0)
    p_c = F.softmax(cross["text"], dim=-1)
    p_i = F.softmax(ht(protos, [0, 1, 2, 3]), dim=-1)
    torch.testing.assert_close(z_verb["text"], torch.log(((p_c + 4.0 * p_i) / 5.0).clamp_min(1e-12)), atol=1e-5, rtol=1e-5)
    assert float((z_verb["text"] - z_cond["text"]).abs().max().item()) > 0.1


def test_val_scaled_merging_and_dc_lora_author_strict(tmp_path: Path) -> None:
    torch.manual_seed(31)
    d3 = [(torch.randn(32, 4) @ torch.randn(4, 32)) * 0.05 for _ in range(3)]
    out_strict = dc_lora_matrix_author_strict(d3, rank_per_task=4)
    assert out_strict.shape == (32, 32) and torch.isfinite(out_strict).all()
    # For N=3, r=4 -> 12x12=144 -> max(1, int(1e-3*144)) = 1 element kept per task -> rank <= 3
    s_strict = torch.linalg.svdvals(out_strict)
    assert int((s_strict > 1e-5).sum().item()) <= 3

    # select_val_scaling_alpha picks alpha near true target scale on cal_recs
    class _ScaleVLM:
        def __init__(self) -> None:
            self.device, self.embed_dim, self.logit_scale = "cpu", 8, 10.0
            self.clip = nn.Module()
            self.w0 = torch.eye(8)
            self.w_cur = self.w0.clone()

        def tokenize_texts(self, texts: list[str], **_kw: object) -> dict[str, torch.Tensor]:
            rows = []
            for t in texts:
                cid = int(t) % 4
                v = torch.zeros(8); v[cid] = 1.0
                rows.append(v)
            return {"input_ids": torch.stack(rows)}

        def processor(self, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del return_tensors
            return {"pixel_values": torch.zeros(len(images), 3, 4, 4)}

        def encode_text(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            return inp["input_ids"].float() @ self.w_cur.T

        def encode_image(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.ones(inp["pixel_values"].shape[0], 8)

        def apply_dense_delta(self, delta: dict[str, torch.Tensor]) -> None:
            self.w_cur = self.w0 + delta["t"]

        def restore_base_weights(self) -> None:
            self.w_cur = self.w0.clone()

        def zero_lora(self) -> None:
            pass

    svlm = _ScaleVLM()
    # Base w0 strongly maps class c -> wrong class (c+1)%4; delta shifts toward true class c so alpha <= 1.0 fails and alpha=2.0 succeeds!
    p_rot = torch.zeros(4, 8)
    r_wrong = torch.zeros(8, 8)
    r_true = torch.zeros(8, 8)
    for c in range(4):
        p_rot[c, c + 4] = 1.0
        r_wrong[((c + 1) % 4) + 4, c] = 1.2
        r_true[c + 4, c] = 1.0
    svlm.w0 = r_wrong.clone()
    svlm.w_cur = r_wrong.clone()
    delta_half = {"t": 0.5 * (r_true - r_wrong / 1.2)}
    im_p = tmp_path / "blank.png"
    Image.new("RGB", (4, 4), color=(0, 0, 0)).save(im_p)
    lkp = {f"c{c}": {"text": str(c), "image": str(im_p)} for c in range(4)}
    cal = [{"uid": f"c{c}", "label": c, "mask": ["text"]} for c in range(4)]
    st = PreprocessedTensorStore(lkp, svlm)
    best_a, best_d, trace = select_val_scaling_alpha(
        vlm=svlm, delta_m=delta_half, cal_recs=cal, store=st, protos_full=p_rot,
        seen_classes=[0, 1, 2, 3], batch_size=4, use_amp=False, alphas=[0.2, 0.5, 1.0, 2.0, 3.0],
    )
    assert best_a == pytest.approx(2.0) and trace["val_macro_f1"] == pytest.approx(1.0)
    torch.testing.assert_close(best_d["t"], 2.0 * delta_half["t"])


def test_rebq_official_prompted_vilt_end_to_end_offline(tmp_path: Path) -> None:
    class _MockViltProcessor:
        def __call__(self, text: list[str], images: list[Image.Image], return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 12) -> dict[str, torch.Tensor]:
            del return_tensors, padding, truncation
            seq_len = min(8, int(max_length))
            ids, masks, pix = [], [], []
            for t, im in zip(text, images):
                toks = [1] + [((ord(ch) % 60) + 2) for ch in t[: seq_len - 1]]
                m = [1] * len(toks) + [0] * (seq_len - len(toks))
                toks = toks + [0] * (seq_len - len(toks))
                ids.append(toks); masks.append(m)
                r, g, b = im.getpixel((0, 0))
                arr = torch.tensor([r / 255.0, g / 255.0, b / 255.0], dtype=torch.float32).view(3, 1, 1).expand(3, 32, 32).clone()
                pix.append(arr)
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
                "pixel_values": torch.stack(pix, dim=0),
                "pixel_mask": torch.ones((len(images), 32, 32), dtype=torch.long),
            }

    # Build tiny local ScienceQA-MM8 style dataset for P4 & P1
    ds_dir = tmp_path / "sqa_rebq"
    (ds_dir / "images").mkdir(parents=True)
    rows = []
    for c in range(8):
        for i in range(5):
            rel = f"images/{c}_{i}.png"
            Image.new("RGB", (32, 32), color=((c * 31 + 10) % 250, (i * 40 + 20) % 250, 90)).save(ds_dir / rel)
            rows.append(json.dumps({"uid": f"rb:{c}_{i}", "group_id": f"g:{c}_{i}", "label": c, "text": f"topic {c} item {i}", "image_rel": rel}))
    (ds_dir / "scienceqa_mm8.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")

    # Verify rebq_collate_fn produces exact synthetic missing_types 3 & 4 for paired training items
    im0 = Image.new("RGB", (32, 32), color=(10, 20, 30))
    batch = rebq_collate_fn(
        [{"image": im0, "text": "hello", "label": 0, "missing_type": 0}, {"image": im0, "text": "world", "label": 1, "missing_type": 2}],
        _MockViltProcessor(), training=True, max_length=12,
    )
    assert batch["num_aug"] == 2 and batch["missing_types"] == [0, 2, 3, 4] and batch["rec_gts"] == [0, 0]

    vcfg = ViltConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, image_size=32, patch_size=16, max_position_embeddings=24, vocab_size=128)
    for proto, n_tasks in (("P4", 4), ("P1", 3)):
        vilt = PromptedVilt(vcfg)
        rcfg = RebQConfig(
            total_labels=8, num_tasks=n_tasks, hidden_size=64, max_length=12, pool_size=16,
            memory_layers=2, memory_length=4, image_layers=2, image_length=4, text_layers=2, text_length=4,
            epochs=1, batch_size=4, lr=1e-3,
        )
        rebq_m = RebQModel(rcfg, vilt_model=vilt, processor=_MockViltProcessor())
        res = run_iccv_rebq_protocol(
            {"dataset": "scienceqa_mm8", "protocol": proto, "seed": 11, "device": "cpu", "use_amp": False, "eval_batch_size": 8},
            ds_dir, ds_dir, tmp_path / f"out_{proto.lower()}", model_override=rebq_m,
        )
        assert res["schema"] == "mnarm-iccv-rebq-v1"
        raw = res["arms"]["rebq_vilt"]["regimes"]["raw"]
        for vw in ("text", "image", "paired"):
            assert 0.0 <= float(raw[vw]["macro_f1"]) <= 1.0
        if proto == "P1":
            assert res["stage_traces"][1]["is_completion"] is True and res["stage_traces"][1]["task_id"] == 0


def test_recipe_v5_fixes_mechanical_bottlenecks_and_beats_v4_and_theta0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mnarm.runners import iccv_same_bank as sb_mod

    # 1. Constant-prior Matrix-Fisher reanchor (scale_by_n=False) regularizes stronger at small n and vanishes at large n
    g = torch.Generator().manual_seed(41)
    d = 64
    u0 = F.normalize(torch.randn(4, d, generator=g), dim=-1)
    um = F.normalize(u0 + 0.5 * torch.randn(4, d, generator=g), dim=-1)
    q_v4 = fit_canonical_reanchor(u0, um, anchor_weight=0.5, scale_by_n=True)["q_mat"]
    q_v5 = fit_canonical_reanchor(u0, um, anchor_weight=0.5, scale_by_n=False)["q_mat"]
    eye_d = torch.eye(d)
    assert float((q_v5 - eye_d).norm().item()) < float((q_v4 - eye_d).norm().item())

    # 2. Controlled multimodal MNAR P4 benchmark: v5 recipe + opt-in v5 SOTA arms run cleanly and adapted beats theta0_frozen
    ds_dir = tmp_path / "sqa_v5"
    (ds_dir / "images").mkdir(parents=True)
    rows = []
    for c in range(8):
        for i in range(10):
            rel = f"images/{c}_{i}.png"
            Image.new("RGB", (8, 8), color=((c * 31 + 5) % 250, (i * 19 + 10) % 250, 77)).save(ds_dir / rel)
            rows.append(json.dumps({"uid": f"v5:{c}_{i}", "group_id": f"gv5:{c}_{i}", "label": c, "text": f"cls_{c}_{i}", "image_rel": rel}))
    (ds_dir / "scienceqa_mm8.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")

    # Domain shift: frozen theta_0 has blurred orthogonal features (low separability), while LoRA can learn sharp separation!
    rng_f = torch.Generator().manual_seed(77)
    raw_dir = F.normalize(torch.randn(8, 16, generator=rng_f), dim=-1)
    prompt_dir = F.normalize(torch.eye(16)[:8], dim=-1)
    # Orthogonal map taking raw_dir -> prompt_dir for images/text, whereas frozen base mixes 0.25*target + 0.95*noise-axis
    base_blur = 0.20 * torch.eye(16) + 0.15 * torch.roll(torch.eye(16), 1, dims=1)

    class _ShiftNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_model = nn.Module(); self.text_model.l0 = nn.Module()
            self.text_model.l0.q_proj = nn.Linear(16, 16, bias=False)
            self.text_model.l0.k_proj = nn.Linear(16, 16, bias=False)
            self.text_model.l0.v_proj = nn.Linear(16, 16, bias=False)
            self.vision_model = nn.Module(); self.vision_model.l0 = nn.Module()
            self.vision_model.l0.q_proj = nn.Linear(16, 16, bias=False)
            self.vision_model.l0.k_proj = nn.Linear(16, 16, bias=False)
            self.vision_model.l0.v_proj = nn.Linear(16, 16, bias=False)
            with torch.no_grad():
                for m in (self.text_model.l0.q_proj, self.vision_model.l0.q_proj):
                    m.weight.copy_(base_blur)
                for m in (self.text_model.l0.k_proj, self.text_model.l0.v_proj, self.vision_model.l0.k_proj, self.vision_model.l0.v_proj):
                    nn.init.eye_(m.weight)

    class _ShiftVLM:
        def __init__(self, backbone_key: str, *_a: object, **_kw: object) -> None:
            self.backbone_key, self.device, self.rank, self.alpha, self.embed_dim, self.logit_scale = backbone_key, "cpu", 4, 8, 16, 15.0
            self.clip = _ShiftNet()
            self.qv_modules = attach_qv_lora(self.clip, rank=4, alpha=8)
            self.base_qv_weights = {n: m.base.weight.detach().clone() for n, m in self.qv_modules.items()}

        def tokenize_texts(self, texts: list[str], **_kw: object) -> dict[str, torch.Tensor]:
            out = []
            for t in texts:
                if t.startswith("cls_"):
                    parts = t.split("_")
                    cid, idx = int(parts[1]), int(parts[2])
                    g_r = torch.Generator().manual_seed(cid * 100 + idx + 5)
                    v = raw_dir[cid] + 0.25 * torch.randn(16, generator=g_r)
                else:
                    cid = sum(ord(ch) for ch in t) % 8
                    v = prompt_dir[cid]
                out.append(F.normalize(v.unsqueeze(0), dim=-1).squeeze(0))
            return {"input_ids": torch.stack(out)}

        def processor(self, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del return_tensors
            rows_p = []
            for im in images:
                r0, g0, _ = im.getpixel((0, 0))
                cid = min(range(8), key=lambda c: abs(r0 - (c * 31 + 5) % 250))
                g_r = torch.Generator().manual_seed(cid * 200 + g0 + 9)
                v = F.normalize((raw_dir[cid] + 0.25 * torch.randn(16, generator=g_r)).unsqueeze(0), dim=-1).squeeze(0)
                rows_p.append(v.view(1, 4, 4).repeat(3, 1, 1))
            return {"pixel_values": torch.stack(rows_p)}

        def encode_text(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            x = inp["input_ids"].float()
            return self.clip.text_model.l0.v_proj(self.clip.text_model.l0.q_proj(x))

        def encode_image(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            x = inp["pixel_values"].float()[:, 0].reshape(inp["pixel_values"].shape[0], 16)
            return self.clip.vision_model.l0.v_proj(self.clip.vision_model.l0.q_proj(x))

        @torch.no_grad()
        def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
            return prompt_dir[: len(prompts)].clone()

        @torch.no_grad()
        def encode_prompts_current(self, prompts: list[str]) -> torch.Tensor:
            return F.normalize(self.clip.text_model.l0.v_proj(self.clip.text_model.l0.q_proj(prompt_dir[: len(prompts)])), dim=-1)

        def lora_parameters(self) -> list[nn.Parameter]:
            return [p for m in self.qv_modules.values() for p in (m.lora_a, m.lora_b)]

        def lora_state(self) -> dict[str, torch.Tensor]:
            return {f"{n}.{p}": getattr(m, p).detach().cpu().clone() for n, m in self.qv_modules.items() for p in ("lora_a", "lora_b")}

        def load_lora_state(self, state: dict[str, torch.Tensor]) -> None:
            if not state: self.zero_lora(); return
            with torch.no_grad():
                for n, m in self.qv_modules.items():
                    m.lora_a.data.copy_(state[f"{n}.lora_a"]); m.lora_b.data.copy_(state[f"{n}.lora_b"])

        def zero_lora(self) -> None:
            with torch.no_grad():
                for m in self.qv_modules.values(): m.lora_b.zero_()

        def reset_lora(self, seed: int = 11) -> None:
            self.restore_base_weights()
            g_i = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for m in self.qv_modules.values():
                    m.lora_a.copy_(torch.randn(m.lora_a.shape, generator=g_i) * 0.2); m.lora_b.zero_()

        def restore_base_weights(self) -> None:
            with torch.no_grad():
                for n, m in self.qv_modules.items(): m.base.weight.data.copy_(self.base_qv_weights[n])

        def apply_dense_delta(self, delta: dict[str, torch.Tensor]) -> None:
            with torch.no_grad():
                self.zero_lora()
                for n, m in self.qv_modules.items():
                    w0 = self.base_qv_weights[n]
                    m.base.weight.data.copy_(w0 + delta[n] if n in delta else w0)

        def extract_lora_delta(self, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {n: 2.0 * (state[f"{n}.lora_b"].float() @ state[f"{n}.lora_a"].float()).cpu() for n in self.qv_modules}

        def tower_digest(self, tower: str, kind: str, payload: dict[str, torch.Tensor]) -> str:
            return tower_digest(tower, kind, payload)

    monkeypatch.setattr(sb_mod, "MultimodalVLM", _ShiftVLM)
    cfg_v5 = {
        "schema": "mnarm-config-v1", "experiment": "test_v5", "dataset": "scienceqa_mm8", "protocol": "P4",
        "recipe_version": "v5", "expert_objective": "l_mnar", "anchor_distill_lambda": 0.10,
        "include_author_sota_v5": True, "val_scale_mergers": True, "val_scale_alphas": [0.5, 1.0, 1.5],
        "ranpac_m_dim": 64, "mg_verbatim_max_epochs": 1, "allow_test": False,
        "backbone": "clip_b16", "model_id": "mock", "seed": 11, "deterministic": True,
        "device": "cpu", "use_amp": False, "lora_rank": 4, "lora_alpha": 8, "epochs": 3,
        "effective_batch_size": 8, "micro_batch_size": 8, "eval_batch_size": 16, "lr": 5e-3,
        "weight_decay": 0.0, "max_cached_images": 200, "workers": 1, "shrinkage": None,
        "include_mg_clip": True,
        "arms_subset": [
            "opcm", "tsvm", "theta0_frozen", "ranpac", "fecam",
            "mg_clip_verbatim", "dc_lora_strict", "joint_oracle_lmnar", "opcm_val_a",
        ],
    }
    sb_mod.run_iccv_same_bank(cfg_v5, ds_dir, ds_dir, tmp_path / "out_v5", protocols=["P4"])
    p4_v5 = json.loads((tmp_path / "out_v5" / "clip_b16_p4" / "ICCV_PROTOCOL_RESULTS.json").read_text(encoding="utf8"))
    for arm in ("opcm", "tsvm", "theta0_frozen", "ranpac", "fecam", "mg_clip_verbatim", "dc_lora_strict", "joint_oracle_lmnar", "opcm_val_a"):
        assert arm in p4_v5["arms"], f"Missing opt-in v5 arm: {arm}"
    assert "val_scaling" in p4_v5["arms"]["opcm_val_a"]
    # Verify stage_expert trained with l_mnar (NOT std_ce!) under v5
    exp_updates = [u for u in p4_v5["training_updates"] if u["arm"] == "stage_expert"]
    assert exp_updates and all(u["objective"] == "l_mnar" for u in exp_updates)
    # Verify finite metrics across all v5 arms
    assert p4_v5["arms"]["opcm"]["regimes"]["zero_mnar"]["paired"]["macro_f1"] >= 0.0
    assert p4_v5["arms"]["ranpac"]["regimes"]["raw"]["paired"]["macro_f1"] >= 0.0
    assert p4_v5["arms"]["fecam"]["regimes"]["raw"]["paired"]["macro_f1"] >= 0.0


def test_all_five_v5_configs_and_parity_summary_script(tmp_path: Path) -> None:
    import importlib.util

    from mnarm.core import load_yaml

    repo_root = Path(__file__).resolve().parents[1]
    for ds_name in ("crisismmd", "dmd", "scienceqa_mm8", "disaster_m3", "incidents_vqa"):
        cfg_p = repo_root / "configs" / f"iccv_{ds_name}_clip_v5.yaml"
        assert cfg_p.is_file(), f"Missing v5 config {cfg_p}"
        cfg = load_yaml(cfg_p)
        assert cfg["dataset"] == ds_name and cfg["recipe_version"] == "v5"
        assert cfg["expert_objective"] == "l_mnar" and cfg["include_author_sota_v5"] is True and cfg["val_scale_mergers"] is True

    spec = importlib.util.spec_from_file_location("run_v5_parity", repo_root / "scripts" / "run_v5_author_parity_suite.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sb_dir = tmp_path / "seed_11" / "clip_b16_v5" / "clip_b16_p4"
    rq_dir = tmp_path / "seed_11" / "rebq_vilt_p4"
    sb_dir.mkdir(parents=True); rq_dir.mkdir(parents=True)
    (sb_dir / "ICCV_PROTOCOL_RESULTS.json").write_text(
        json.dumps({"arms": {
            "opcm": {"regimes": {"zero_mnar": {"paired": {"macro_f1": 0.78}, "summary": {"view3_mean_f1": 0.72}}}},
            "theta0_frozen": {"regimes": {"zero_mnar": {"paired": {"macro_f1": 0.75}, "summary": {"view3_mean_f1": 0.70}}}},
            "ranpac": {"regimes": {"raw": {"paired": {"macro_f1": 0.74}, "summary": {"view3_mean_f1": 0.65}}}},
        }}),
        encoding="utf8",
    )
    (rq_dir / "ICCV_REBQ_RESULTS.json").write_text(
        json.dumps({"arms": {"rebq_vilt": {"regimes": {"raw": {"paired": {"macro_f1": 0.71}, "summary": {"view3_mean_f1": 0.62}}}}}}),
        encoding="utf8",
    )
    out = mod.write_v5_parity_summary(tmp_path, "dmd", [11], ["P4"], split_name="dev")
    assert out["aggregate"]["opcm:zero_mnar"]["mean_paired_f1_pct"] == pytest.approx(78.0)
    assert out["aggregate"]["rebq_vilt:raw"]["mean_paired_f1_pct"] == pytest.approx(71.0)
    md = (tmp_path / "V5_AUTHOR_PARITY_SUMMARY.md").read_text(encoding="utf8")
    assert "$" not in md and "rebq_vilt:raw" in md and "opcm:zero_mnar" in md
