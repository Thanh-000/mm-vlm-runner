"""Adapted RebQ training loop, data collation, and 3-view evaluation helpers."""

from __future__ import annotations

import math
import random
from typing import Any

import torch
from PIL import Image
from torch.nn import functional as F

from mnarm.core.determinism import apply_scaled_update, hw_bf16_supported


def make_rebq_dummy_image(ref_image: Image.Image | None = None) -> Image.Image:
    """Use a fixed ViLT placeholder so hidden image geometry cannot affect the pixel mask."""
    return Image.new("RGB", (384, 384), color=(255, 255, 255))


def rebq_collate_fn(items: list[dict[str, Any]], processor: Any, training: bool, max_length: int = 40) -> dict[str, Any]:
    """Adapted Tree-Shu-Zhao/RebQ.pytorch our_collate_fn with synthetic missing_types 3 & 4."""
    images, texts, labels, missing_types, rec_gts = [], [], [], [], []
    aug_imgs, aug_txts, aug_mts = [], [], []
    for idx, it in enumerate(items):
        mt = int(it["missing_type"])
        if mt not in (0, 1, 2):
            raise ValueError(f"Invalid input missing_type: {mt}")
        txt = "" if mt == 1 else str(it["text"])
        if mt == 2:
            img = make_rebq_dummy_image()
        elif "image" in it:
            img = it["image"]
        else:
            with Image.open(it["image_path"]) as original:
                img = original.convert("RGB")
        images.append(img)
        texts.append(txt)
        labels.append(int(it["label"]))
        missing_types.append(mt)
        if training and mt == 0:
            aug_imgs.append(img); aug_txts.append(""); aug_mts.append(3); rec_gts.append(idx)
            aug_imgs.append(make_rebq_dummy_image()); aug_txts.append(txt); aug_mts.append(4); rec_gts.append(idx)
    images.extend(aug_imgs); texts.extend(aug_txts); missing_types.extend(aug_mts)
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True, truncation=True, max_length=int(max_length))
    return {"inputs": inputs, "labels": torch.tensor(labels, dtype=torch.long), "missing_types": missing_types, "rec_gts": rec_gts, "num_aug": len(aug_mts)}


def _warmup_cosine_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def train_rebq_stage(
    model: Any, items: list[dict[str, Any]], *, task_id: int, valid_class_range: tuple[int, int],
    epochs: int, batch_size: int, lr: float, seed: int, use_amp: bool,
) -> dict[str, Any]:
    """Train one incremental stage using verbatim RebQ Trainer loop (FREEZE_LOGITS + ALPHA*rec_loss)."""
    model.process_task_count(task_id)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), betas=model.cfg.betas, eps=model.cfg.eps)
    n_batches = max(1, math.ceil(len(items) / max(1, int(batch_size))))
    total_steps = max(1, int(epochs) * n_batches)
    warm_steps = int(round(float(model.cfg.warmup_ratio) * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: _warmup_cosine_lambda(s, warm_steps, total_steps))
    dev = next(model.vilt_model.parameters()).device
    amp_on = bool(use_amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_on and amp_dtype == torch.float16))
    rng = random.Random(int(seed) + int(task_id) * 131 + 7)
    lo, hi = int(valid_class_range[0]), int(valid_class_range[1])
    model.train()
    steps = amp_retries = 0
    for _ in range(int(epochs)):
        order = list(range(len(items)))
        rng.shuffle(order)
        for st in range(0, len(order), max(1, int(batch_size))):
            chunk = [items[i] for i in order[st : st + max(1, int(batch_size))]]
            batch = rebq_collate_fn(chunk, model.vilt_processor, training=True, max_length=model.cfg.max_length)
            def backward() -> None:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                    out = model(batch)
                    logits = out["logits"][:, :hi].clone()
                    if model.cfg.freeze_logits and lo > 0:
                        logits[:, :lo] = -100.0
                    loss = F.cross_entropy(logits, out["labels"])
                    if out.get("reconstruction_loss") is not None:
                        loss = loss + float(model.cfg.alpha) * out["reconstruction_loss"]
                scaler.scale(loss).backward()
            amp_retries += apply_scaled_update(opt, scaler, backward)
            sched.step()
            steps += 1
    model.eval()
    return {"task_id": int(task_id), "valid_class_range": [lo, hi], "optimizer_steps": steps, "amp_overflow_retries": amp_retries, "n_items": len(items)}


@torch.inference_mode()
def eval_rebq_views(
    model: Any, items: list[dict[str, Any]], *, num_seen: int, slot_order_for_seen: list[int],
    batch_size: int, use_amp: bool,
) -> dict[str, torch.Tensor]:
    """Evaluate RebQ on paired (mt=0), image-only (mt=1, empty text), and text-only (mt=2, all-ones image)."""
    model.eval()
    dev = next(model.vilt_model.parameters()).device
    amp_on = bool(use_amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
    out: dict[str, torch.Tensor] = {}
    idx_t = torch.tensor(slot_order_for_seen, dtype=torch.long)
    for vw, mt in (("paired", 0), ("image", 1), ("text", 2)):
        chunks = []
        for st in range(0, len(items), max(1, int(batch_size))):
            sub = [{**it, "missing_type": mt} for it in items[st : st + max(1, int(batch_size))]]
            batch = rebq_collate_fn(sub, model.vilt_processor, training=False, max_length=model.cfg.max_length)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                logits = model(batch)["logits"][:, :num_seen].float().cpu()
            chunks.append(logits.index_select(1, idx_t))
        out[vw] = torch.cat(chunks, dim=0) if chunks else torch.empty((0, len(slot_order_for_seen)))
    return out
