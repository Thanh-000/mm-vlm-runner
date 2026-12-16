"""Tests for Full-Matrix v5 configs, provenance fingerprints, SigLIP parity, cal caching, and RebQ Piece 4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch import nn
from transformers import ViltConfig

from mnarm.core import compute_run_fingerprint, load_yaml
from mnarm.core.determinism import _run_identity_fields
from mnarm.data import PreprocessedTensorStore
from mnarm.methods import RebQConfig, RebQModel, mgclip_author_lora_scope, select_val_scaling_alpha
from mnarm.methods.val_scaled_merging import precollate_cal_batches
from mnarm.models.rebq_vilt import PromptedVilt
from mnarm.models.vlm import LoRALinear, attach_qv_lora
from mnarm.runners.iccv_rebq_baseline import run_iccv_rebq_suite
from mnarm.runners.iccv_supplementary import write_supplementary_suite
from mnarm.runners.provenance_audit import audit_artifact_sources


def test_all_20_v5_configs_and_v5_fingerprint_isolation() -> None:
    repo = Path(__file__).resolve().parents[1]
    datasets = ("crisismmd", "dmd", "scienceqa_mm8", "disaster_m3", "incidents_vqa")
    bb_specs = (
        ("clip_b32", "clip_b32", 64),
        ("clip", "clip_b16", 64),
        ("clip_l14", "clip_l14", 32),
        ("siglip", "siglip_b16", 64),
    )
    for ds in datasets:
        for suf, bb_id, exp_mbs in bb_specs:
            p_v5 = repo / "configs" / f"iccv_{ds}_{suf}_v5.yaml"
            assert p_v5.is_file(), f"Missing v5 config {p_v5.name}"
            c5 = load_yaml(p_v5)
            c4 = {k: v for k, v in c5.items() if k not in ("recipe_version", "expert_objective", "anchor_distill_lambda", "include_author_sota_v5", "val_scale_mergers")}
            assert c5["dataset"] == ds and c5["backbone"] == bb_id and int(c5["micro_batch_size"]) == exp_mbs
            assert c5["recipe_version"] == "v5" and c5["expert_objective"] == "l_mnar"
            assert float(c5["anchor_distill_lambda"]) == pytest.approx(0.25)
            assert c5["include_author_sota_v5"] is True and c5["val_scale_mergers"] is True
            assert "recipe_version" not in _run_identity_fields(c4, {}, git_commit="abc")
            assert _run_identity_fields(c5, {}, git_commit="abc")["recipe_version"] == "v5"
            assert compute_run_fingerprint(c4, {}, git_commit="abc") != compute_run_fingerprint(c5, {}, git_commit="abc")


def test_mgclip_author_lora_scope_covers_siglip_text_head() -> None:
    class _MiniSiglip(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.attn = nn.Module()
            self.vision_model.attn.q_proj = nn.Linear(d, d, bias=False)
            self.vision_model.attn.k_proj = nn.Linear(d, d, bias=False)
            self.vision_model.attn.v_proj = nn.Linear(d, d, bias=False)
            self.text_model = nn.Module()
            self.text_model.attn = nn.Module()
            self.text_model.attn.q_proj = nn.Linear(d, d, bias=False)
            self.text_model.attn.k_proj = nn.Linear(d, d, bias=False)
            self.text_model.attn.v_proj = nn.Linear(d, d, bias=False)
            self.text_model.attn.out_proj = nn.Linear(d, d, bias=False)
            self.text_model.mlp = nn.Module()
            self.text_model.mlp.fc1 = nn.Linear(d, d, bias=False)
            self.text_model.mlp.fc2 = nn.Linear(d, d, bias=False)
            self.text_model.head = nn.Linear(d, d, bias=False)

    class _MiniWrap:
        def __init__(self) -> None:
            self.clip = _MiniSiglip(8)
            self.qv_modules = attach_qv_lora(self.clip, rank=4, alpha=8)
            self.base_qv_weights = {n: m.base.weight.detach().clone() for n, m in self.qv_modules.items()}

        def lora_state(self) -> dict[str, torch.Tensor]:
            return {f"{n}.{p}": getattr(m, p).detach().cpu().clone() for n, m in self.qv_modules.items() for p in ("lora_a", "lora_b")}

        def load_lora_state(self, state: dict[str, torch.Tensor]) -> None:
            with torch.no_grad():
                for n, m in self.qv_modules.items():
                    m.lora_a.data.copy_(state[f"{n}.lora_a"]); m.lora_b.data.copy_(state[f"{n}.lora_b"])

        def zero_lora(self) -> None:
            with torch.no_grad():
                for m in self.qv_modules.values():
                    m.lora_b.zero_()

        def restore_base_weights(self) -> None:
            with torch.no_grad():
                for n, m in self.qv_modules.items():
                    m.base.weight.data.copy_(self.base_qv_weights[n])

    w = _MiniWrap()
    with mgclip_author_lora_scope(w, rank=4, alpha=1) as wrapped:
        assert "text_model.head" in wrapped and isinstance(w.clip.text_model.head, LoRALinear)
    assert not isinstance(w.clip.text_model.head, LoRALinear)


def test_select_val_scaling_alpha_precollated_matches_uncached_exact(tmp_path: Path) -> None:
    class _VLM:
        def __init__(self) -> None:
            self.device, self.embed_dim, self.logit_scale = "cpu", 8, 10.0
            self.clip = nn.Module()
            self.w0 = torch.zeros(8, 8)
            for c in range(4):
                self.w0[((c + 1) % 4) + 4, c] = 1.2
            self.w_cur = self.w0.clone()

        def tokenize_texts(self, texts: list[str], **_kw: object) -> dict[str, torch.Tensor]:
            rows = []
            for t in texts:
                v = torch.zeros(8); v[int(t) % 4] = 1.0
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

    sv = _VLM()
    p_rot, r_true = torch.zeros(4, 8), torch.zeros(8, 8)
    for c in range(4):
        p_rot[c, c + 4] = 1.0
        r_true[c + 4, c] = 1.0
    delta_m = {"t": 0.5 * (r_true - sv.w0 / 1.2)}
    im_p = tmp_path / "b.png"
    Image.new("RGB", (4, 4), color=(0, 0, 0)).save(im_p)
    lkp = {f"c{c}": {"text": str(c), "image": str(im_p)} for c in range(4)}
    cal = [{"uid": f"c{c}", "label": c, "mask": ["text"]} for c in range(4)]
    store = PreprocessedTensorStore(lkp, sv)
    a1, d1, tr1 = select_val_scaling_alpha(vlm=sv, delta_m=delta_m, cal_recs=cal, store=store, protos_full=p_rot, seen_classes=[0, 1, 2, 3], batch_size=2, use_amp=False)
    pre = precollate_cal_batches(cal, store, 2, sv.device)
    a2, d2, tr2 = select_val_scaling_alpha(vlm=sv, delta_m=delta_m, cal_recs=cal, store=store, protos_full=p_rot, seen_classes=[0, 1, 2, 3], batch_size=2, use_amp=False, precollated_cal=pre)
    assert a1 == pytest.approx(a2) and tr1["grid_size"] == 30 and tr1["curve"] == tr2["curve"]
    torch.testing.assert_close(d1["t"], d2["t"])


def test_rebq_suite_resume_provenance_audit_and_piece4_summary(tmp_path: Path) -> None:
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
                pix.append(torch.tensor([r / 255.0, g / 255.0, b / 255.0], dtype=torch.float32).view(3, 1, 1).expand(3, 32, 32).clone())
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
                "pixel_values": torch.stack(pix, dim=0),
                "pixel_mask": torch.ones((len(images), 32, 32), dtype=torch.long),
            }

    ds_dir = tmp_path / "sqa_ds"
    (ds_dir / "images").mkdir(parents=True)
    rows = []
    for c in range(8):
        for i in range(5):
            rel = f"images/{c}_{i}.png"
            Image.new("RGB", (32, 32), color=((c * 31 + 10) % 250, (i * 40 + 20) % 250, 90)).save(ds_dir / rel)
            rows.append(json.dumps({"uid": f"rb:{c}_{i}", "group_id": f"g:{c}_{i}", "label": c, "text": f"topic {c} item {i}", "image_rel": rel}))
    (ds_dir / "scienceqa_mm8.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")

    vcfg = ViltConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, image_size=32, patch_size=16, max_position_embeddings=24, vocab_size=128)
    calls = [0]

    def _factory(pcfg: dict[str, Any]) -> RebQModel:
        calls[0] += 1
        n_tasks = 3 if str(pcfg["protocol"]).upper() in ("P1", "P2") else 4
        rcfg = RebQConfig(
            total_labels=8, num_tasks=n_tasks, hidden_size=64, max_length=12, pool_size=16,
            memory_layers=2, memory_length=4, image_layers=2, image_length=4, text_layers=2, text_length=4,
            epochs=1, batch_size=4, lr=1e-3,
        )
        return RebQModel(rcfg, vilt_model=PromptedVilt(vcfg), processor=_MockViltProcessor())

    supp_root = tmp_path / "supp"
    out_native = supp_root / "multiseed" / "scienceqa_mm8" / "seed_11" / "vilt_b32_rebq_native"
    cfg_base = {"dataset": "scienceqa_mm8", "seed": 11, "split_seed": 11, "class_order_seed": 11, "device": "cpu", "use_amp": False, "eval_batch_size": 8}

    res1 = run_iccv_rebq_suite(cfg_base, ds_dir, ds_dir, out_native, protocols=("P4", "P3", "P2", "P1"), resume=False, model_factory=_factory)
    assert calls[0] == 4 and res1["protocols"] == ["P4", "P3", "P2", "P1"]

    # Instant resume skips all 4 completed protocols without creating any new model
    calls[0] = 0
    res2 = run_iccv_rebq_suite(cfg_base, ds_dir, ds_dir, out_native, protocols=("P4", "P3", "P2", "P1"), resume=True, model_factory=_factory)
    assert calls[0] == 0 and res2["protocols"] == ["P4", "P3", "P2", "P1"]

    # Provenance audit verifies all 4 RebQ cells cleanly with 0 unverified / orphan errors
    aud = audit_artifact_sources([supp_root])
    assert aud["total_counts"].get("rebq_v1_verified") == 4
    assert aud["unverified_count"] == 0

    # Supplementary master summary writes Piece 4 cleanly with zero '$'
    master_md = write_supplementary_suite(supp_root, split_mode="dev")
    p4_md = supp_root / "ICCV_SUPP_PIECE4_REBQ_NATIVE.md"
    p4_tex = supp_root / "ICCV_SUPP_PIECE4_REBQ_NATIVE.tex"
    master_json = json.loads((supp_root / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json").read_text(encoding="utf8"))
    assert p4_md.is_file() and p4_tex.is_file()
    assert "$" not in p4_md.read_text(encoding="utf8") and "$" not in p4_tex.read_text(encoding="utf8")
    assert "piece4_rebq_native" in master_json and master_json["piece4_rebq_native"]["n_cells"] == 4
    assert "Piece 4: Native-Architecture Official RebQ" in master_md.read_text(encoding="utf8")


def test_v5_part_a_and_part_b_notebooks_dry_run_and_530_cell_partition(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    repo_root = Path(__file__).resolve().parents[1]
    fake_prop = MagicMock()
    fake_prop.total_memory = 80 * (1024 ** 3)
    part_groups: dict[str, set[str]] = {}
    part_cells: dict[str, int] = {}
    seen_mods: set[str] = set()
    seen_cfgs: set[str] = set()

    class _FakeProc:
        def __init__(self, cmd: list[str], **kw: object) -> None:
            del kw
            mod_name = cmd[cmd.index("-m") + 1]
            cfg_p = Path(cmd[cmd.index("--config") + 1])
            assert cfg_p.is_file(), f"Missing config: {cfg_p}"
            seen_mods.add(mod_name)
            seen_cfgs.add(cfg_p.name)
            self.stdout = iter([])

        def wait(self) -> int:
            return 0

    for nb_name in ("ICCV_FullMatrix_V5_PartA_ColabWeb.ipynb", "ICCV_FullMatrix_V5_PartB_ColabWeb.ipynb"):
        nb = json.loads((repo_root / "colab" / nb_name).read_text(encoding="utf8"))
        c1, c4 = "".join(nb["cells"][1]["source"]), "".join(nb["cells"][4]["source"])
        td = tmp_path / nb_name.split(".")[0]
        ns: dict[str, Any] = {
            "WS": td / "ws",
            "CODE_DIR": repo_root,
            "DATASET_PATHS": {
                ds: (td / ds, td / ds)
                for ds in ("crisismmd", "dmd", "scienceqa_mm8", "disaster_m3", "incidents_vqa")
            },
        }
        exec(compile(c1, f"{nb_name}:c1", "exec"), ns)
        assert ns["REPO_BRANCH"] == "main"
        assert ns["RECIPE_MODE"] == "v5"
        assert ns["RUN_REBQ_VILT"] is True
        assert ns["SAVE_CHECKPOINT_TO_GDRIVE"] is True
        assert ns["MAX_PARALLEL_JOBS"] == 5
        assert ns["QUIET_CONSOLE_HEARTBEAT"] is True
        ns["SAVE_CHECKPOINT_TO_GDRIVE"] = False
        ns["AUTO_DOWNLOAD"] = False
        c4_safe = c4.replace('Path("/content/', f'Path(r"{td.as_posix()}/').replace('Path(f"/content/', f'Path(f"{td.as_posix()}/')
        with (
            patch("torch.cuda.get_device_properties", return_value=fake_prop),
            patch("torch.cuda.get_device_name", return_value="Mock A100"),
            patch("subprocess.Popen", side_effect=_FakeProc),
            patch("IPython.display.display"),
        ):
            exec(compile(c4_safe, f"{nb_name}:c4", "exec"), ns)
        part_groups[nb_name] = {t["group"] for t in ns["tasks"]}
        part_cells[nb_name] = sum(len(t["args"][5]) for t in ns["tasks"])

    ga = part_groups["ICCV_FullMatrix_V5_PartA_ColabWeb.ipynb"]
    gb = part_groups["ICCV_FullMatrix_V5_PartB_ColabWeb.ipynb"]
    assert len(ga) == 70 and len(gb) == 70 and ga.isdisjoint(gb)
    assert part_cells["ICCV_FullMatrix_V5_PartA_ColabWeb.ipynb"] == 266
    assert part_cells["ICCV_FullMatrix_V5_PartB_ColabWeb.ipynb"] == 264
    assert part_cells["ICCV_FullMatrix_V5_PartA_ColabWeb.ipynb"] + part_cells["ICCV_FullMatrix_V5_PartB_ColabWeb.ipynb"] == 530
    assert seen_mods == {"mnarm.runners.iccv_same_bank", "mnarm.runners.iccv_rebq_baseline"}
    assert all(nm.endswith("_v5.yaml") for nm in seen_cfgs) and len(seen_cfgs) == 20

    # Verify upfront Cell-2 Drive write-probe and Cell-4 fail-fast guard against silent /content/-only fallback
    for nb_name in ("ICCV_FullMatrix_V5_PartA_ColabWeb.ipynb", "ICCV_FullMatrix_V5_PartB_ColabWeb.ipynb"):
        nb = json.loads((repo_root / "colab" / nb_name).read_text(encoding="utf8"))
        c2 = "".join(nb["cells"][2]["source"])
        assert "DRIVE_MOUNT_VERIFIED_" in c2 and "_early_drive.mount" in c2

    nb_a = json.loads((repo_root / "colab" / "ICCV_FullMatrix_V5_PartA_ColabWeb.ipynb").read_text(encoding="utf8"))
    c1_a, c4_a = "".join(nb_a["cells"][1]["source"]), "".join(nb_a["cells"][4]["source"])
    td_fail = tmp_path / "drive_fail_guard"
    ns_fail: dict[str, Any] = {"WS": td_fail / "ws", "CODE_DIR": repo_root, "DATASET_PATHS": {}}
    exec(compile(c1_a, "v5_a:c1", "exec"), ns_fail)
    ns_fail["SAVE_CHECKPOINT_TO_GDRIVE"] = True

    class _FailDrive:
        @staticmethod
        def mount(*_a: object, **_kw: object) -> None:
            raise ValueError("mount failed")

    c4_fail = (
        c4_a.replace("colab_drive, colab_files = None, None", "colab_drive, colab_files = _FailDrive, None")
        .replace('Path("/content/drive/MyDrive")', f'Path(r"{(td_fail / "no_drive" / "MyDrive").as_posix()}")')
    )
    ns_fail["_FailDrive"] = _FailDrive
    with pytest.raises(RuntimeError, match="Refusing to run into ephemeral /content/"):
        exec(compile(c4_fail, "v5_a:c4_fail", "exec"), ns_fail)


def test_v5_part_b_rebq_vilt_image_cache_hook_bit_exact_and_zero_src_mutation(tmp_path: Path) -> None:
    import numpy as np
    from transformers import ViltImageProcessor
    from mnarm.methods.rebq_trainer import make_rebq_dummy_image

    repo_root = Path(__file__).resolve().parents[1]
    nb_b = json.loads((repo_root / "colab" / "ICCV_FullMatrix_V5_PartB_ColabWeb.ipynb").read_text(encoding="utf8"))
    c4_b = "".join(nb_b["cells"][4]["source"])
    assert "[PREWARM-HASH]" in c4_b and "rebq_fast_hook" in c4_b and "rebq_big_active" in c4_b and "lf.flush()" in c4_b

    # Extract and execute the exact sitecustomize.py writer snippet from Cell 4 into tmp_path
    start_tok = 'REBQ_HOOK_DIR = WS / "rebq_fast_hook"'
    end_tok = "run_env = {"
    i0, i1 = c4_b.index(start_tok), c4_b.index(end_tok)
    hook_ns: dict[str, Any] = {"WS": tmp_path / "ws"}
    exec(compile(c4_b[i0:i1], "part_b:hook_writer", "exec"), hook_ns)
    site_py = hook_ns["REBQ_HOOK_DIR"] / "sitecustomize.py"
    assert site_py.is_file()

    orig_pre = ViltImageProcessor.preprocess
    rng = np.random.default_rng(123)
    base_imgs = [
        Image.fromarray(rng.integers(0, 256, size=(640 - i * 29, 800 - i * 37, 3), dtype=np.uint8))
        for i in range(4)
    ]
    batch_imgs = [*base_imgs, *base_imgs, *(make_rebq_dummy_image(im) for im in base_imgs)]
    proc = ViltImageProcessor()
    ref_out = orig_pre(proc, batch_imgs, return_tensors="pt")
    ref_nopad = orig_pre(proc, base_imgs[:2], do_pad=False, return_tensors=None)
    try:
        exec(compile(site_py.read_text(encoding="utf8"), str(site_py), "exec"), {})
        assert getattr(ViltImageProcessor.preprocess, "_mnarm_cached", False) is True
        got_miss = proc(images=batch_imgs, return_tensors="pt")
        got_hit = proc(images=batch_imgs, return_tensors="pt")
        assert float((ref_out["pixel_values"] - got_miss["pixel_values"]).abs().max().item()) == 0.0
        assert float((ref_out["pixel_values"] - got_hit["pixel_values"]).abs().max().item()) == 0.0
        assert torch.equal(ref_out["pixel_mask"], got_miss["pixel_mask"])
        assert torch.equal(ref_out["pixel_mask"], got_hit["pixel_mask"])
        # Non-default kwargs must fall back cleanly to original preprocess
        got_nopad = proc(images=base_imgs[:2], do_pad=False, return_tensors=None)
        assert len(got_nopad["pixel_values"]) == len(ref_nopad["pixel_values"])
        for a, b in zip(ref_nopad["pixel_values"], got_nopad["pixel_values"]):
            assert np.array_equal(a, b)
    finally:
        ViltImageProcessor.preprocess = orig_pre


def test_v5_part_b_cell5_auto_chains_part_a_and_covers_all_530_cells(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    repo_root = Path(__file__).resolve().parents[1]
    nb_b = json.loads((repo_root / "colab" / "ICCV_FullMatrix_V5_PartB_ColabWeb.ipynb").read_text(encoding="utf8"))
    assert len(nb_b["cells"]) == 6
    c1 = "".join(nb_b["cells"][1]["source"])
    c4 = "".join(nb_b["cells"][4]["source"])
    c5 = "".join(nb_b["cells"][5]["source"])
    fake_prop = MagicMock()
    fake_prop.total_memory = 95 * (1024 ** 3)

    class _FakeProc:
        def __init__(self, cmd: list[str], **kw: object) -> None:
            del cmd, kw
            self.stdout = iter([])

        def wait(self) -> int:
            return 0

    td = tmp_path / "chain_b_to_a"
    ns: dict[str, Any] = {
        "WS": td / "ws",
        "CODE_DIR": repo_root,
        "DATASET_PATHS": {
            ds: (td / ds, td / ds)
            for ds in ("crisismmd", "dmd", "scienceqa_mm8", "disaster_m3", "incidents_vqa")
        },
    }
    exec(compile(c1, "v5_b:c1", "exec"), ns)
    assert ns["AUTO_CHAIN_PART_A_TAIL"] is True
    ns["SAVE_CHECKPOINT_TO_GDRIVE"] = False
    ns["AUTO_DOWNLOAD"] = False

    def _redir(src: str) -> str:
        return src.replace('Path("/content/', f'Path(r"{td.as_posix()}/').replace('Path(f"/content/', f'Path(f"{td.as_posix()}/')

    with (
        patch("torch.cuda.get_device_properties", return_value=fake_prop),
        patch("torch.cuda.get_device_name", return_value="Mock G4"),
        patch("subprocess.Popen", side_effect=_FakeProc),
        patch("IPython.display.display"),
    ):
        exec(compile(_redir(c4), "v5_b:c4", "exec"), ns)
        groups_b = {t["group"] for t in ns["tasks"]}
        cells_b = sum(len(t["args"][5]) for t in ns["tasks"])
        exec(compile(_redir(c5), "v5_b:c5", "exec"), ns)
        groups_a = {t["group"] for t in ns["tasks"]}
        cells_a = sum(len(t["args"][5]) for t in ns["tasks"])

    assert ns["PART_TAG"] == "PART_A" and ns["SHARD_SPLIT"] == "1/2"
    assert len(groups_b) == 70 and cells_b == 264
    assert len(groups_a) == 70 and cells_a == 266
    assert groups_a.isdisjoint(groups_b) and len(groups_a | groups_b) == 140
    assert cells_a + cells_b == 530




