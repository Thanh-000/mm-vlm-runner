"""Determinism configuration and full experimental provenance locks."""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
import transformers

from mnarm.core.io import sha256_bytes
from mnarm.core.recipe import rebq_parameters, v6_enabled, v6_parameters


OPTIMIZER_BATCH_POLICY = "shuffle_rows_then_split_by_mask_amp_retry_v2"


def apply_scaled_update(
    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler, backward: Callable[[], None],
    *, clip_params: Iterable[torch.Tensor] | None = None, max_grad_norm: float | None = None,
) -> int:
    """Apply exactly one optimizer update, retrying the same rows on FP16 overflow (with optional FP16 grad clip)."""
    scale = scaler.get_scale() if scaler.is_enabled() else None
    retries = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        backward()
        if scale is not None and clip_params is not None and max_grad_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(clip_params), float(max_grad_norm))
        scaler.step(optimizer)
        scaler.update()
        if scale is None:
            return retries
        next_scale = scaler.get_scale()
        if next_scale < 1.0:
            raise FloatingPointError(f"Gradient overflow persisted (FP16 GradScaler underflow scale={next_scale}) after {retries} backoffs")
        if next_scale >= scale:
            return retries
        retries += 1
        if next_scale == 0 or retries >= 32:
            raise FloatingPointError(f"Gradient overflow persisted on one optimizer batch after {retries} backoffs")
        scale = next_scale


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Set Python, PyTorch CPU/CUDA RNGs and optionally enforce deterministic kernels."""
    seed_i = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_i)
    random.seed(seed_i)
    torch.manual_seed(seed_i)
    turbo = os.environ.get("MNARM_TURBO_KERNELS", "0") == "1"
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_i)
        prec = "tf32" if turbo else "ieee"
        try:
            if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                torch.backends.cuda.matmul.fp32_precision = prec
                torch.backends.cudnn.conv.fp32_precision = prec
            else:
                torch.backends.cuda.matmul.allow_tf32 = bool(turbo)
                torch.backends.cudnn.allow_tf32 = bool(turbo)
        except (RuntimeError, AttributeError, TypeError):
            try:
                torch.backends.cuda.matmul.allow_tf32 = bool(turbo)
                torch.backends.cudnn.allow_tf32 = bool(turbo)
            except (RuntimeError, AttributeError, TypeError):
                pass

    if deterministic and not turbo:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def make_generator(seed: int) -> torch.Generator:
    """Return a freshly seeded CPU PyTorch generator."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def _git_metadata(repo_root: Path | None) -> dict[str, Any]:
    if repo_root is None or not (repo_root / ".git").exists():
        return {"git_commit": None, "git_dirty": None}
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = head.stdout.strip() if head.returncode == 0 and head.stdout.strip() else None
        st = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}


def _run_identity_fields(
    config: dict[str, Any],
    dataset_hashes: dict[str, Any] | None = None,
    *,
    git_commit: str | None = None,
    turbo_kernels: bool | None = None,
) -> dict[str, Any]:
    """Canonical fields shared by resume fingerprints and comparison audits."""
    seed_val = config.get("seed")
    dh = dataset_hashes or {}
    eff_lr = float(config.get("lr", 0.0))
    eff_turbo = (os.environ.get("MNARM_TURBO_KERNELS", "0") == "1") if turbo_kernels is None else bool(turbo_kernels)
    rec_ver = str(config.get("recipe_version", "v4")).lower()
    v5_active = (
        rec_ver != "v4"
        or bool(config.get("include_author_sota_v5", False))
        or bool(config.get("val_scale_mergers", False))
        or float(config.get("anchor_distill_lambda", 0.0) or 0.0) != 0.0
    )
    out = {
        "dataset": str(config.get("dataset", "crisismmd")),
        "protocol": str(config.get("protocol", "")).upper(),
        "backbone": config.get("backbone"),
        "model_id": config.get("model_id"),
        "revision": config.get("revision"),
        "model_override": config.get("model_override"),
        "seed": seed_val,
        "split_seed": seed_val if config.get("split_seed") is None else config.get("split_seed"),
        "class_order_seed": 11 if config.get("class_order_seed") is None else int(config["class_order_seed"]),
        "mnar_missing_rate": round(float(config.get("mnar_missing_rate", 1.0)), 8),
        "text_source_mode": str(config.get("text_source_mode", "annotated_report")),
        "lora_rank": config.get("lora_rank"),
        "lora_alpha": config.get("lora_alpha"),
        "epochs": config.get("epochs"),
        "effective_batch_size": config.get("effective_batch_size"),
        "micro_batch_size": config.get("micro_batch_size"),
        "lr": round(eff_lr, 12),
        "weight_decay": round(float(config.get("weight_decay", 0.0)), 12),
        "shrinkage": str(config.get("shrinkage", "oas")),
        "include_mg_clip": bool(config.get("include_mg_clip", True)),
        "mg_clip_lr": round(float(config.get("mg_clip_lr", max(eff_lr, 5e-4))), 12),
        "objectives": config.get("objectives"),
        "use_amp": bool(config.get("use_amp", True)),
        "deterministic": bool(config.get("deterministic", True)),
        "turbo_kernels": eff_turbo,
        "git_commit": git_commit or "nogit",
        "dataset_manifest_sha256": dh.get("dataset_manifest_sha256"),
        "stage_contract_sha256": dh.get("stage_contract_sha256"),
        **({"arms_subset": sorted(str(a) for a in config["arms_subset"])} if config.get("arms_subset") else {}),
    }
    if v6_enabled(config):
        out.update(include_cs2_cl_v6=True, **v6_parameters(config))
    if config.get("backbone") == "vilt_b32_rebq":
        out["rebq"] = rebq_parameters(config)
    if v5_active:
        out.update(
            {
                "recipe_version": rec_ver,
                "expert_objective": str(config.get("expert_objective", "l_mnar" if rec_ver == "v5" else "std_ce")),
                "anchor_distill_lambda": round(float(config.get("anchor_distill_lambda", 0.0) or 0.0), 8),
                "include_author_sota_v5": bool(config.get("include_author_sota_v5", False)),
                "val_scale_mergers": bool(config.get("val_scale_mergers", False)),
                "ranpac_m_dim": int(config.get("ranpac_m_dim", 10000)),
                "mg_verbatim_max_epochs": int(config.get("mg_verbatim_max_epochs", 1)),
                "mg_verbatim_lr": round(float(config.get("mg_verbatim_lr", 1e-3)), 12),
            }
        )
    return out


def compute_run_fingerprint(
    config: dict[str, Any], dataset_hashes: dict[str, Any] | None = None, *,
    git_commit: str | None = None, turbo_kernels: bool | None = None,
) -> str:
    payload = _run_identity_fields(config, dataset_hashes, git_commit=git_commit, turbo_kernels=turbo_kernels)
    return sha256_bytes(json.dumps(payload, sort_keys=True).encode("utf8"))


def comparison_mismatches(records: Iterable[dict[str, Any]], *, across_rates: bool = False,
                          axis: str = "protocol") -> list[str]:
    """Compare realized recipes, allowing only the variation declared for this contrast."""
    if across_rates:
        axis = "rate"
    varying = {
        "protocol": ("stage_contract_sha256", "protocol"),
        "rate": ("stage_contract_sha256", "mnar_missing_rate"),
        "coupled_seed": ("seed", "class_order_seed", "stage_contract_sha256"),
        "fixed_order_seed": ("seed", "stage_contract_sha256"),
        "backbone": ("backbone", "model_id", "model_override", "revision"),
    }[axis]
    signatures = []
    for record in records:
        prov = record.get("provenance") or {}
        config = record.get("config", {})
        fields = _run_identity_fields(config, prov, git_commit=prov.get("git_commit"),
                                      turbo_kernels=prov.get("turbo_kernels", False))
        order = config.get("class_order_seed")
        fields["class_order_seed"] = 11 if order is None else int(order)
        if axis == "fixed_order_seed":
            # Fractional missingness can change the observed masks even at a fixed class order.
            fields["fit_cal_schedule"] = prov.get("observed_schedule_sha256") or prov.get("stage_contract_sha256")
        fields["optimizer_batch_policy"] = prov.get("optimizer_batch_policy")
        if axis == "backbone" and fields["optimizer_batch_policy"] == OPTIMIZER_BATCH_POLICY:
            fields.pop("micro_batch_size")
        for key in varying:
            fields.pop(key)
        fields.update(split=record.get("split"), code_tree_sha256=prov.get("code_tree_sha256"),
                      effective_use_amp=prov.get("effective_use_amp"),
                      amp_dtype=prov.get("amp_dtype"), gpu_name=prov.get("gpu_name"),
                      svd_device=prov.get("svd_device"), torch_version=prov.get("torch_version"))
        signatures.append(fields)
    keys = set().union(*(s.keys() for s in signatures))
    return sorted(k for k in keys if any(s.get(k) != signatures[0].get(k) for s in signatures[1:]))


def compute_code_tree_sha256(repo_root: Path | None) -> str | None:
    """Hash all Python modules under src/mnarm so uncommitted local code carries a verifiable digest."""
    if repo_root is None:
        return None
    pkg_dir = repo_root / "src" / "mnarm"
    if not pkg_dir.is_dir():
        return None
    entries = [[p.relative_to(pkg_dir).as_posix(), sha256_bytes(p.read_bytes())] for p in sorted(pkg_dir.rglob("*.py"))]
    return sha256_bytes(json.dumps(entries, separators=(",", ":")).encode("utf8"))


def hw_bf16_supported() -> bool:
    """Return True only when native hardware BF16 Tensor Cores exist (SM >= 8.0, excluding T4 emulation)."""
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        return False
    try:
        major = torch.cuda.get_device_capability(0)[0]
    except Exception:
        return True
    return (int(major) >= 8) if isinstance(major, int) else True


def current_hardware_signature(use_amp: bool = True, *, active_slots: int | None = None) -> dict[str, Any]:
    """Return realized hardware/runtime keys checked by comparison audits and cross-GPU resume."""
    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "cpu"
    vram_bytes = torch.cuda.get_device_properties(0).total_memory if cuda_avail else 0
    bf16_ok = hw_bf16_supported()
    amp_dtype_str = ("bfloat16" if bf16_ok else "float16") if (bool(use_amp) and cuda_avail) else "float32"
    slots = int(os.environ.get("MNARM_ACTIVE_SLOTS", "1")) if active_slots is None else int(active_slots)
    svd_dev_str = "cuda" if (cuda_avail and (slots <= 2 or vram_bytes >= 36 * (1024 ** 3))) else "cpu"
    return {
        "gpu_name": gpu_name,
        "amp_dtype": amp_dtype_str,
        "svd_device": svd_dev_str,
        "torch_version": torch.__version__,
    }


def build_run_lock(
    config: dict[str, Any],
    repo_root: Path | None = None,
    dataset_hashes: dict[str, Any] | None = None,
    *,
    status: str = "completed",
    run_id: str | None = None,
    completed_splits: list[str] | None = None,
) -> dict[str, Any]:
    """Capture full software, hardware, git, dataset, run_id, and fingerprint provenance."""
    cuda_avail = torch.cuda.is_available()
    vram_bytes = torch.cuda.get_device_properties(0).total_memory if cuda_avail else 0
    vram_gb = round(vram_bytes / 1e9, 2) if cuda_avail else 0.0
    bf16_ok = hw_bf16_supported()
    use_amp_cfg = bool(config.get("use_amp", True))
    active_slots = int(os.environ.get("MNARM_ACTIVE_SLOTS", "1"))
    hw = current_hardware_signature(use_amp_cfg, active_slots=active_slots)
    git_info = _git_metadata(repo_root)
    turbo = os.environ.get("MNARM_TURBO_KERNELS", "0") == "1"
    rid = str(run_id or uuid.uuid4().hex)
    fp = compute_run_fingerprint(config, dataset_hashes, git_commit=git_info["git_commit"], turbo_kernels=turbo)
    return {
        "schema": "mnarm-run-lock-v2",
        "run_id": rid,
        "optimizer_batch_policy": OPTIMIZER_BATCH_POLICY,
        "run_fingerprint": fp,
        "status": str(status),
        "completed_splits": list(completed_splits or []),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "allow_test": bool(config.get("allow_test", False)),
        "use_amp": use_amp_cfg,
        "amp_dtype": hw["amp_dtype"],
        "bf16_supported": bf16_ok,
        "mnarm_active_slots": active_slots,
        "svd_device": hw["svd_device"],
        "turbo_kernels": turbo,
        "effective_deterministic": bool(config.get("deterministic", True)) and (not turbo),
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "code_tree_sha256": compute_code_tree_sha256(repo_root),
        "python_version": sys.version.split()[0],
        "torch_version": hw["torch_version"],
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "gpu_name": hw["gpu_name"],
        "vram_gb": vram_gb,
        "dataset_hashes": dict(dataset_hashes or {}),
        "config": dict(config),
    }
