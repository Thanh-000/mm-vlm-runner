"""Shared effective hyperparameters for training, resume and comparison."""

from __future__ import annotations

import math
from typing import Any


V6_DEFAULTS = {
    "v6_lam_par": 0.04, "v6_lam_perp": 0.60, "v6_lam_bridge": 0.20,
    "v6_prior_alpha": 0.25, "v6_ridge_frac": 0.05,
}


def v6_enabled(config: dict[str, Any]) -> bool:
    return bool(config.get("include_cs2_cl_v6", False)) or str(config.get("recipe_version", "")).lower() == "v6"


def v6_parameters(config: dict[str, Any]) -> dict[str, float]:
    values = {key: float(config.get(key, default)) for key, default in V6_DEFAULTS.items()}
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Non-finite CS2-CL hyperparameter")
    return values


def rebq_parameters(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_id": str(config.get("rebq_model_id", "dandelin/vilt-b32-mlm")),
        "max_length": int(config.get("rebq_max_length", 40)),
        "pool_size": int(config.get("rebq_pool_size", 128)),
        "alpha": float(config.get("rebq_alpha", 0.01)),
        "epochs": int(config.get("rebq_epochs", 10)),
        "batch_size": int(config.get("rebq_batch_size", 4)),
        "lr": float(config.get("rebq_lr", 1e-4)),
        "freeze_logits": bool(config.get("rebq_freeze_logits", True)),
    }


def method_freeze(config: dict[str, Any]) -> str:
    version = str(config.get("recipe_version", "v4")).lower()
    return "CSS-CT-v4" if version == "v4" else f"same-bank-{version}"
