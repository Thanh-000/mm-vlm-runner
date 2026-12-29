"""End-to-end PGM arms on the mock Same-Bank pipeline (toy VLM, synthetic CrisisMMD-shaped data, CPU)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch import nn

from mnarm.core import sha256_bytes
from mnarm.data import uid_hash
from mnarm.models.vlm import attach_qv_lora, tower_digest


def build_mock_pipeline(tmp_path: Path) -> tuple[Path, Path, type, list[int]]:
    seq_dir, img_dir = tmp_path / "seq", tmp_path / "imgs"
    seq_dir.mkdir(); img_dir.mkdir()

    def _mk_row(idx: int, label: int, prefix: str, write_img: bool = True) -> dict[str, object]:
        tw, im_id, txt = f"tw{idx}", f"im{idx}", f"cls_{label} {prefix} {idx}"
        uid = uid_hash(tw, im_id)
        rel = f"data_image/{prefix}_{label}_{idx}.png"
        if write_img:
            p = img_dir / rel; p.parent.mkdir(parents=True, exist_ok=True)
            color = ((label * 31 + idx) % 250, (label * 67 + 43) % 250, (label * 97 + 71) % 250)
            Image.new("RGB", (8, 8), color=color).save(p)
        return {"sample_id": uid, "label": label, "image": rel, "text_sha256": sha256_bytes(txt.encode("utf8")), "tweet_id": tw, "image_id": im_id, "tweet_text": txt}

    train_rows, dev_rows, test_rows = [], [], []
    by_cls_tr: dict[int, list[str]] = {c: [] for c in range(8)}
    seq_id = 0
    for c in range(8):
        for _ in range(4):
            r = _mk_row(seq_id, c, "tr"); train_rows.append(r); by_cls_tr[c].append(str(r["sample_id"])); seq_id += 1
        for _ in range(2):
            dev_rows.append(_mk_row(seq_id, c, "dv")); seq_id += 1
        test_rows.append(_mk_row(seq_id, c, "te", write_img=False)); seq_id += 1

    (seq_dir / "manifest.json").write_text(json.dumps({"rows": {"train": train_rows, "dev": dev_rows, "test": test_rows}}), encoding="utf8")
    stages_cls = [([0, 1], ["image"]), ([4, 5], ["image"]), ([2, 3], ["text", "image"]), ([6, 7], ["text", "image"])]
    seen_acc: list[int] = []
    plans_p4, pc_p4 = [], []
    for st_i, (new_c, mods) in enumerate(stages_cls, 1):
        seen_acc = sorted(seen_acc + new_c)
        t_ids = [uid for c in new_c for uid in by_cls_tr[c]]
        buf_rows = [{"uid": by_cls_tr[c][0], "label": c, "mask": ["image"] if c in (0, 1, 4, 5) else ["text", "image"]} for c in seen_acc]
        cal_rows = [{"uid": by_cls_tr[c][1], "label": c, "mask": ["image"] if c in (0, 1, 4, 5) else ["text", "image"]} for c in seen_acc]
        plans_p4.append({"stage": st_i, "seen_classes": list(seen_acc), "buffer": buf_rows, "calibration_latest_views": cal_rows})
        pc_p4.append({"stage": st_i, "modalities": mods, "train_ids": t_ids})
    plans_p3 = [{**pl, "calibration_latest_views": [{"uid": r["uid"], "label": r["label"], "mask": ["text"] if r["label"] in (0, 1, 4, 5) else ["text", "image"]} for r in pl["calibration_latest_views"]]} for pl in plans_p4]
    pc_p3 = [{**s, "modalities": ["text"] if s["modalities"] == ["image"] else s["modalities"]} for s in pc_p4]
    (seq_dir / "PLANS.json").write_text(json.dumps({"P4": plans_p4, "P3": plans_p3}), encoding="utf8")
    (seq_dir / "partition_contract.json").write_text(json.dumps({"protocols": {"P4": pc_p4, "P3": pc_p3}}), encoding="utf8")
    with zipfile.ZipFile(seq_dir / "splits.zip", "w") as zf:
        for sp, rlist in (("train", train_rows), ("dev", dev_rows)):
            zf.writestr(f"task_humanitarian_text_img_{sp}.tsv", "\n".join(["tweet_id\timage_id\ttweet_text"] + [f"{r['tweet_id']}\t{r['image_id']}\t{r['tweet_text']}" for r in rlist]))

    init_calls = []

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_model = nn.Module(); self.text_model.l0 = nn.Module(); self.text_model.l0.q_proj = nn.Linear(16, 16, bias=False)
            self.vision_model = nn.Module(); self.vision_model.l0 = nn.Module(); self.vision_model.l0.q_proj = nn.Linear(16, 16, bias=False)
            with torch.no_grad():
                nn.init.eye_(self.text_model.l0.q_proj.weight); nn.init.eye_(self.vision_model.l0.q_proj.weight)

    class _VLM:
        def __init__(self, backbone_key: str, *_a: object, **_kw: object) -> None:
            init_calls.append(1)
            self.backbone_key, self.device, self.rank, self.alpha, self.embed_dim, self.logit_scale = backbone_key, "cpu", 4, 8, 16, 12.0
            self.clip = _Net()
            self.qv_modules = attach_qv_lora(self.clip, rank=4, alpha=8)
            self.base_qv_weights = {n: m.base.weight.detach().clone() for n, m in self.qv_modules.items()}

        @staticmethod
        def _vec(c: int) -> torch.Tensor:
            v = torch.zeros(16); v[c % 8] = 1.0; v[8 + (c % 8)] = 0.5; return v / v.norm()

        def tokenize_texts(self, texts: list[str], **_kw: object) -> dict[str, torch.Tensor]:
            from mnarm.data.crisismmd import ORIGINAL_PROMPTS

            def _cid(t: str) -> int:
                if t.startswith("cls_"):
                    return int(t.split("_", 1)[1].split(" ", 1)[0])
                return ORIGINAL_PROMPTS.index(t) if t in ORIGINAL_PROMPTS else (sum(ord(c) for c in t) % 8)

            return {"input_ids": torch.stack([self._vec(_cid(t)) for t in texts])}

        def processor(self, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del return_tensors
            rows = []
            for im in images:
                r0, g0, b0 = im.getpixel((0, 0))
                cid = min(range(8), key=lambda c: abs(r0 - (c * 31 + 17) % 250) + abs(g0 - (c * 67 + 43) % 250) + abs(b0 - (c * 97 + 71) % 250))
                rows.append(self._vec(cid).view(1, 4, 4).repeat(3, 1, 1))
            return {"pixel_values": torch.stack(rows)}

        def encode_text(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            return self.clip.text_model.l0.q_proj(inp["input_ids"].float())

        def encode_image(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            return self.clip.vision_model.l0.q_proj(inp["pixel_values"].float()[:, 0].reshape(inp["pixel_values"].shape[0], 16))

        @torch.no_grad()
        def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
            return torch.stack([self._vec(i) for i in range(len(prompts))])

        @torch.no_grad()
        def encode_prompts_current(self, prompts: list[str]) -> torch.Tensor:
            tok = self.tokenize_texts(list(prompts)) if all("_" in p for p in prompts) else None
            if tok is not None:
                return torch.nn.functional.normalize(self.encode_text(tok).float(), dim=-1)
            return torch.nn.functional.normalize(self.clip.text_model.l0.q_proj(self.encode_prompts(prompts)), dim=-1)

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

        def reset_lora(self) -> None:
            self.restore_base_weights()
            with torch.no_grad():
                for m in self.qv_modules.values(): torch.nn.init.kaiming_uniform_(m.lora_a, a=2.0); m.lora_b.zero_()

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

    return seq_dir, img_dir, _VLM, init_calls
