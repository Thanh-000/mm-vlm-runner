"""Verbatim RebQ (Tree-Shu-Zhao/RebQ.pytorch): CODA PromptPool, 2-pass Reconstruction, and Trainer."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViltProcessor

from mnarm.methods.rebq_trainer import eval_rebq_views, make_rebq_dummy_image, rebq_collate_fn, train_rebq_stage
from mnarm.models.rebq_vilt import PromptedVilt


@dataclass
class RebQConfig:
    """Exact author defaults from Tree-Shu-Zhao/RebQ.pytorch configs/model/rebq.yaml & default.yaml."""

    total_labels: int
    num_tasks: int
    model_id: str = "dandelin/vilt-b32-mlm"
    hidden_size: int = 768
    max_length: int = 40
    pooler: bool = False
    mlp_classifier: bool = False
    pool_size: int = 128
    reinit: bool = False
    alpha: float = 0.01
    memory_layers: int = 8
    memory_length: int = 8
    memory_position: str = "input"
    image_layers: int = 8
    image_length: int = 8
    image_position: str = "attention"
    text_layers: int = 8
    text_length: int = 8
    text_position: str = "attention"
    epochs: int = 10
    batch_size: int = 4
    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.98)
    eps: float = 1e-8
    warmup_ratio: float = 0.1
    freeze_logits: bool = True


def tensor_prompt(a: int, b: int, c: int | None = None, ortho: bool = False) -> nn.Parameter:
    p = nn.Parameter(torch.empty(a, b) if c is None else torch.empty(a, b, c), requires_grad=True)
    if ortho:
        nn.init.orthogonal_(p)
    else:
        nn.init.uniform_(p)
    return p


class PromptPool(nn.Module):
    """Verbatim CODA-Prompt PromptPool from Tree-Shu-Zhao/RebQ.pytorch/src/model/rebq.py."""

    def __init__(
        self,
        *,
        hidden_size: int,
        key_hidden_size: int,
        num_tasks: int,
        pool_size: int,
        length: int,
        layers: int,
        position: str,
        reinit: bool = False,
    ) -> None:
        super().__init__()
        self.task_count = 0
        self.emb_d = int(hidden_size)
        self.key_d = int(key_hidden_size)
        self.n_tasks = max(1, int(num_tasks))
        self.prompt_layers = int(layers)
        self.e_pool_size = max(self.n_tasks, int(pool_size))
        self.e_p_length = int(length)
        self.position = str(position)
        self.reinit = bool(reinit)
        for e in range(self.prompt_layers):
            p = self.gram_schmidt(tensor_prompt(self.e_pool_size, self.e_p_length, self.emb_d))
            k = self.gram_schmidt(tensor_prompt(self.e_pool_size, self.key_d))
            a = self.gram_schmidt(tensor_prompt(self.e_pool_size, self.key_d))
            setattr(self, f"e_p_{e}", p)
            setattr(self, f"e_k_{e}", k)
            setattr(self, f"e_a_{e}", a)

    def process_task_count(self, task_id: int) -> None:
        self.task_count = int(task_id)
        if self.reinit and self.training:
            for e in range(self.prompt_layers):
                setattr(self, f"e_p_{e}", self.gram_schmidt(getattr(self, f"e_p_{e}")))
                setattr(self, f"e_k_{e}", self.gram_schmidt(getattr(self, f"e_k_{e}")))
                setattr(self, f"e_a_{e}", self.gram_schmidt(getattr(self, f"e_a_{e}")))

    def gram_schmidt(self, vv: torch.Tensor) -> nn.Parameter:
        is_3d = vv.ndim == 3
        shape_2d = copy.deepcopy(vv.shape) if is_3d else None
        mat = vv.detach().reshape(vv.shape[0], -1).T if is_3d else vv.detach().T
        uu = torch.zeros_like(mat, device=mat.device)
        pt = max(1, int(self.e_pool_size // self.n_tasks))
        s = min(int(self.task_count * pt), mat.shape[1])
        f = min(int((self.task_count + 1) * pt), mat.shape[1])
        if s > 0:
            uu[:, :s] = mat[:, :s].clone()
        for k in range(s, f):
            for _ in range(32):
                vk = torch.randn_like(mat[:, k], device=mat.device)
                uk = torch.zeros_like(vk)
                ok = True
                for j in range(k):
                    uj = uu[:, j]
                    denom = float((uj * uj).sum().item())
                    if denom < 1e-8:
                        ok = False
                        break
                    uk = uk + ((vk * uj).sum() / denom) * uj
                if ok and float((vk - uk).norm().item()) >= 1e-8:
                    uu[:, k] = vk - uk
                    break
            else:
                uu[:, k] = torch.randn_like(mat[:, k], device=mat.device)
        for k in range(s, f):
            uu[:, k] = uu[:, k] / uu[:, k].norm().clamp_min(1e-12)
        out = uu.T
        if is_3d and shape_2d is not None:
            out = out.reshape(shape_2d)
        return nn.Parameter(out, requires_grad=True)

    def forward(self, x_query: torch.Tensor, layer_idx: int) -> Any:
        if layer_idx not in range(self.prompt_layers):
            return None
        k_all = getattr(self, f"e_k_{layer_idx}")
        a_all = getattr(self, f"e_a_{layer_idx}")
        p_all = getattr(self, f"e_p_{layer_idx}")
        pt = max(1, int(self.e_pool_size // self.n_tasks))
        s = min(int(self.task_count * pt), self.e_pool_size)
        f = min(int((self.task_count + 1) * pt), self.e_pool_size)
        if self.training:
            if self.task_count > 0 and s > 0:
                k_sub = torch.cat((k_all[:s].detach().clone(), k_all[s:f]), dim=0)
                a_sub = torch.cat((a_all[:s].detach().clone(), a_all[s:f]), dim=0)
                p_sub = torch.cat((p_all[:s].detach().clone(), p_all[s:f]), dim=0)
            else:
                k_sub, a_sub, p_sub = k_all[s:f], a_all[s:f], p_all[s:f]
        else:
            k_sub, a_sub, p_sub = k_all[:f], a_all[:f], p_all[:f]
        a_query = torch.einsum("bd,kd->bkd", x_query, a_sub)
        n_k = F.normalize(k_sub, dim=1)
        q = F.normalize(a_query, dim=2)
        aq_k = torch.einsum("bkd,kd->bk", q, n_k)
        p_sel = torch.einsum("bk,kld->bld", aq_k, p_sub)
        half = int(self.e_p_length // 2)
        ek, ev = p_sel[:, :half, :], p_sel[:, half:, :]
        return [ek, ev] if self.position == "attention" else torch.hstack((ek, ev))


class RebQModel(nn.Module):
    """Verbatim Reconstruct-before-Query (RebQ) on native PromptedVilt."""

    def __init__(self, cfg: RebQConfig, vilt_model: PromptedVilt | None = None, processor: Any = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.vilt_model = vilt_model if vilt_model is not None else PromptedVilt.from_pretrained(cfg.model_id)
        self.vilt_processor = processor if processor is not None else ViltProcessor.from_pretrained(cfg.model_id)
        h = int(self.vilt_model.config.hidden_size)
        self.cfg.hidden_size = h
        if cfg.pooler:
            self.pooler: nn.Module | None = nn.Sequential(nn.Linear(h, h), nn.Tanh())
        else:
            self.pooler = None
        if cfg.mlp_classifier:
            self.classifier: nn.Module = nn.Sequential(nn.Linear(h, h * 2), nn.LayerNorm(h * 2), nn.GELU(), nn.Linear(h * 2, cfg.total_labels))
        else:
            self.classifier = nn.Linear(h, cfg.total_labels)

        pos_ids = self.vilt_model.embeddings.text_embeddings.position_ids
        if int(cfg.max_length) != int(pos_ids.shape[1]):
            old_len = int(pos_ids.shape[1])
            self.vilt_model.embeddings.text_embeddings.position_ids = torch.arange(int(cfg.max_length)).long().view(1, -1)
            pos_w = self.vilt_model.embeddings.text_embeddings.position_embeddings.weight.detach()
            pos_interp = F.interpolate(pos_w.view(1, 1, old_len, h), size=(int(cfg.max_length), h), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
            self.vilt_model.embeddings.text_embeddings.position_embeddings.weight = nn.Parameter(pos_interp)

        n_layers = int(self.vilt_model.config.num_hidden_layers)
        self.memory_prompt_layers = min(int(cfg.memory_layers), n_layers)
        self.image_prompt_layers = min(int(cfg.image_layers), n_layers)
        self.text_prompt_layers = min(int(cfg.text_layers), n_layers)
        self.memory_prompt_position = cfg.memory_position
        self.image_prompt_position = cfg.image_position
        self.text_prompt_position = cfg.text_position
        self.memory_prompt_generator = PromptPool(
            hidden_size=h, key_hidden_size=h, num_tasks=cfg.num_tasks, pool_size=cfg.pool_size,
            length=cfg.memory_length, layers=self.memory_prompt_layers, position=cfg.memory_position, reinit=cfg.reinit,
        )
        self.image_prompt_generator = PromptPool(
            hidden_size=h, key_hidden_size=h, num_tasks=cfg.num_tasks, pool_size=cfg.pool_size,
            length=cfg.image_length, layers=self.image_prompt_layers, position=cfg.image_position, reinit=cfg.reinit,
        )
        self.text_prompt_generator = PromptPool(
            hidden_size=h, key_hidden_size=h, num_tasks=cfg.num_tasks, pool_size=cfg.pool_size,
            length=cfg.text_length, layers=self.text_prompt_layers, position=cfg.text_position, reinit=cfg.reinit,
        )
        for name, param in self.named_parameters():
            keep = any(tok in name for tok in ("classifier", "prompt", "pooler", "memory"))
            param.requires_grad = bool(keep)

    def process_task_count(self, task_id: int) -> None:
        self.text_prompt_generator.process_task_count(task_id)
        self.image_prompt_generator.process_task_count(task_id)
        self.memory_prompt_generator.process_task_count(task_id)

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        num_aug = int(batch["num_aug"])
        orig_bs = len(batch["missing_types"]) - num_aug
        dev = next(self.vilt_model.parameters()).device
        inputs = {k: v.to(dev) for k, v in batch["inputs"].items() if isinstance(v, torch.Tensor)}
        t_len = int(inputs["input_ids"].size(-1))
        with torch.no_grad():
            queries = self.vilt_model(**inputs).last_hidden_state

        mem_prompts = []
        for layer_i in range(self.memory_prompt_layers):
            layer_p = []
            for idx in range(orig_bs + num_aug):
                mt = int(batch["missing_types"][idx])
                if mt == 0:
                    mp = self.memory_prompt_generator(queries[idx, 0, :].unsqueeze(0), layer_i) + self.memory_prompt_generator(queries[idx, t_len, :].unsqueeze(0), layer_i)
                elif mt in (1, 3):
                    mp = self.memory_prompt_generator(queries[idx, t_len, :].unsqueeze(0), layer_i)
                else:
                    mp = self.memory_prompt_generator(queries[idx, 0, :].unsqueeze(0), layer_i)
                layer_p.append(mp)
            mem_prompts.append(torch.vstack(layer_p))

        rec_out = self.vilt_model(
            **inputs, memory=mem_prompts, memory_prompt_position=self.memory_prompt_position, memory_prompt_layers=self.memory_prompt_layers,
        ).last_hidden_state
        if self.memory_prompt_position == "input":
            m_len = int(self.cfg.memory_length)
            rec_out = torch.cat((rec_out[:, :1, :], rec_out[:, 1 + m_len :, :]), dim=1)
        orig_out, aug_out = rec_out[:orig_bs], rec_out[orig_bs:]

        rec_loss: torch.Tensor | None = torch.tensor(0.0, device=rec_out.device)
        rec_cnt = 0
        for idx in range(num_aug):
            mt = int(batch["missing_types"][idx + orig_bs])
            gt_i = int(batch["rec_gts"][idx])
            if mt == 3:
                rec_loss = rec_loss + ((aug_out[idx, 0, :] - orig_out[gt_i, 0, :].detach()) ** 2).mean()  # type: ignore[operator]
                rec_cnt += 1
            elif mt == 4:
                rec_loss = rec_loss + ((aug_out[idx, t_len, :] - orig_out[gt_i, t_len, :].detach()) ** 2).mean()  # type: ignore[operator]
                rec_cnt += 1
        rec_loss = (rec_loss / float(rec_cnt)) if rec_cnt > 0 else None  # type: ignore[operator]

        t_q, i_q = [], []
        for idx in range(orig_bs):
            mt = int(batch["missing_types"][idx])
            if mt == 0:
                t_q.append(queries[idx, 0, :]); i_q.append(queries[idx, t_len, :])
            elif mt == 1:
                t_q.append(orig_out[idx, 0, :]); i_q.append(queries[idx, t_len, :])
            elif mt == 2:
                t_q.append(queries[idx, 0, :]); i_q.append(orig_out[idx, t_len, :])
            else:
                raise ValueError(f"Unexpected original missing_type={mt}")
        text_queries, image_queries = torch.vstack(t_q), torch.vstack(i_q)
        lang_p = [self.text_prompt_generator(text_queries, i) for i in range(self.text_prompt_layers)]
        vis_p = [self.image_prompt_generator(image_queries, i) for i in range(self.image_prompt_layers)]

        orig_inputs = {k: v[:orig_bs] for k, v in inputs.items()}
        final_h = self.vilt_model(
            **orig_inputs, vision_prompts=vis_p, vision_prompt_position=self.image_prompt_position, vision_prompt_layers=self.image_prompt_layers,
            language_prompts=lang_p, language_prompt_position=self.text_prompt_position, language_prompt_layers=self.text_prompt_layers,
        ).last_hidden_state
        cls_tok = self.pooler(final_h[:, 0, :]) if self.pooler is not None else final_h[:, 0, :]
        out: dict[str, Any] = {"logits": self.classifier(cls_tok), "labels": batch["labels"].to(dev)}
        if self.training:
            out["reconstruction_loss"] = rec_loss
        return out


__all__ = [
    "PromptPool",
    "RebQConfig",
    "RebQModel",
    "eval_rebq_views",
    "make_rebq_dummy_image",
    "rebq_collate_fn",
    "tensor_prompt",
    "train_rebq_stage",
]
