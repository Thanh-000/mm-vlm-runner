"""Validate a single protocol result against its experiment configuration, path, and run lock."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from mnarm.core.determinism import compute_run_fingerprint

KNOWN_BENCHMARK_DATASETS: frozenset[str] = frozenset({"crisismmd", "dmd", "incidents_vqa", "disaster_m3", "scienceqa_mm8"})
VALID_PROTOCOLS: frozenset[str] = frozenset({"P1", "P2", "P3", "P4"})


def class_order_seed_used(config: dict[str, Any]) -> int:
    """The stage builder uses its canonical class order for an unspecified seed or seed 11."""
    value = config.get("class_order_seed")
    return 11 if value is None else int(value)


def verify_v4_protocol_artifact(
    res_doc: dict[str, Any],
    lock_doc: dict[str, Any] | None,
    *,
    expected_split: str,
    rel_path: str | Path | None = None,
    expected_dataset: str | None = None,
    expected_backbone: str | None = None,
    expected_protocol: str | None = None,
    expected_seed: int | None = None,
    expected_class_order_seed: int | None = None,
    expected_rate_pct: int | None = None,
    expected_code_tree_sha256: str | None = None,
    require_lock_and_provenance: bool = True,
    check_fingerprint: bool = True,
) -> list[str]:
    """Return validation failure codes (empty list means valid v4 artifact for expected split)."""
    errs: list[str] = []
    if res_doc.get("schema") != "mnarm-iccv-protocol-v4":
        errs.append("schema_mismatch")
    if "split" not in res_doc or str(res_doc.get("split")) != expected_split:
        errs.append(f"split_mismatch:{res_doc.get('split')!r}!={expected_split}")
    cfg = res_doc.get("config") if isinstance(res_doc.get("config"), dict) else {}
    cfg_pr, cfg_bb, cfg_ds = str(cfg.get("protocol", "")).upper(), str(cfg.get("backbone", "")), str(cfg.get("dataset", "crisismmd"))
    if cfg_pr not in VALID_PROTOCOLS:
        errs.append(f"invalid_protocol:{cfg_pr!r}")
    if not cfg_bb:
        errs.append("missing_backbone")
    for name, val, exp, ci in (("protocol", cfg_pr, expected_protocol, True), ("backbone", cfg_bb, expected_backbone, True), ("dataset", cfg_ds, expected_dataset, True)):
        if exp is not None and (val.lower() != exp.lower() if ci else val != exp):
            errs.append(f"{name}_mismatch:{val}!={exp}")
    try:
        seed = int(cfg["seed"]) if cfg.get("seed") is not None else None
        cos_v = class_order_seed_used(cfg)
        rate = float(cfg.get("mnar_missing_rate", 1.0))
    except (TypeError, ValueError, OverflowError):
        return errs + ["invalid_seed_or_rate"]
    if not 0 <= rate <= 1:
        errs.append("invalid_missing_rate")
    if expected_seed is not None and seed != expected_seed:
        errs.append(f"seed_mismatch:{cfg.get('seed')!r}!={expected_seed}")
    if expected_class_order_seed is not None:
        if cos_v != int(expected_class_order_seed):
            errs.append(f"class_order_seed_mismatch:{cos_v!r}!={expected_class_order_seed}")
    if expected_rate_pct is not None and not math.isclose(rate, expected_rate_pct / 100, rel_tol=0, abs_tol=1e-8):
        errs.append(f"rate_mismatch!={expected_rate_pct}")
    if expected_split == "test" and "allow_test" in cfg and not bool(cfg.get("allow_test")):
        errs.append("config_test_disallowed")
    if rel_path is not None:
        rp = Path(rel_path)
        m_dir = re.match(r"^(.+)_(p[1-4])$", rp.parent.name if rp.name.endswith(".json") else rp.name, re.I)
        if m_dir and (cfg_bb.lower() != m_dir.group(1).lower() or cfg_pr.lower() != m_dir.group(2).lower()):
            errs.append("path_mismatch")
        for part in rp.parts:
            m_s, m_r = re.match(r"^seed_(\d+)$", part), re.match(r"^rho_(\d+)$", part)
            if m_s and seed != int(m_s.group(1)):
                errs.append("path_seed_mismatch")
            if m_r and not math.isclose(rate, int(m_r.group(1)) / 100, rel_tol=0, abs_tol=1e-8):
                errs.append("path_rate_mismatch")
            if part.lower() in KNOWN_BENCHMARK_DATASETS and cfg_ds.lower() != part.lower():
                errs.append("path_dataset_mismatch")
    if require_lock_and_provenance:
        if not isinstance(lock_doc, dict):
            return errs + ["missing_run_lock"]
        pv = res_doc.get("provenance")
        dh = lock_doc.get("dataset_hashes") if isinstance(lock_doc.get("dataset_hashes"), dict) else {}
        c_sp = lock_doc.get("completed_splits")
        if lock_doc.get("schema") not in (None, "mnarm-run-lock-v2"):
            errs.append("invalid_lock_schema")
        if lock_doc.get("status") != "completed":
            errs.append("lock_not_completed")
        if not (isinstance(lock_doc.get("run_id"), str) and lock_doc["run_id"] and isinstance(lock_doc.get("run_fingerprint"), str) and lock_doc["run_fingerprint"]):
            errs.append("missing_lock_run_identity")
        if not isinstance(c_sp, list) or expected_split not in c_sp:
            errs.append(f"split_not_completed:{expected_split}")
        if expected_split == "test" and not bool(lock_doc.get("allow_test")):
            errs.append("lock_test_disallowed")
        if not isinstance(pv, dict) or pv.get("run_id") != lock_doc.get("run_id") or pv.get("run_fingerprint") != lock_doc.get("run_fingerprint"):
            errs.append("lock_provenance_run_mismatch")
        if isinstance(pv, dict) and pv.get("optimizer_batch_policy") != lock_doc.get("optimizer_batch_policy"):
            errs.append("optimizer_batch_policy_mismatch")
        if isinstance(pv, dict) and pv.get("git_commit") != lock_doc.get("git_commit"):
            errs.append("git_commit_mismatch")
        if isinstance(pv, dict):
            for hw_k in ("turbo_kernels", "amp_dtype", "gpu_name", "svd_device", "torch_version"):
                if hw_k in pv and hw_k in lock_doc and pv[hw_k] != lock_doc[hw_k]:
                    errs.append(f"provenance_lock_mismatch:{hw_k}")
        lk_ct, pv_ct = lock_doc.get("code_tree_sha256"), (pv.get("code_tree_sha256") if isinstance(pv, dict) else None)
        if (lk_ct is not None or pv_ct is not None) and not (isinstance(lk_ct, str) and lk_ct and lk_ct == pv_ct):
            errs.append("code_tree_sha256_mismatch")
        if expected_code_tree_sha256 is not None and (not isinstance(pv, dict) or pv.get("code_tree_sha256") != expected_code_tree_sha256):
            errs.append("expected_code_tree_sha256_mismatch")
        for key in ("exposure_schedule_sha256", "observed_schedule_sha256"):
            if isinstance(pv, dict) and pv.get(key) != dh.get(key):
                errs.append(f"{key}_mismatch")
        if not dh.get("dataset_manifest_sha256") or not dh.get("stage_contract_sha256"):
            errs.append("missing_dataset_or_stage_sha256")
        elif not isinstance(pv, dict) or pv.get("dataset_manifest_sha256") != dh.get("dataset_manifest_sha256") or pv.get("stage_contract_sha256") != dh.get("stage_contract_sha256"):
            errs.append("dataset_or_stage_sha256_mismatch")
        elif check_fingerprint:
            try:
                fp = compute_run_fingerprint(cfg, dh, git_commit=lock_doc.get("git_commit"),
                                             turbo_kernels=bool(lock_doc.get("turbo_kernels", False)))
                if fp != lock_doc.get("run_fingerprint"):
                    errs.append("run_fingerprint_recompute_mismatch")
                locked_config = lock_doc.get("config")
                if isinstance(locked_config, dict) and class_order_seed_used(locked_config) != cos_v:
                    errs.append("lock_class_order_mismatch")
            except (TypeError, ValueError, OverflowError):
                errs.append("invalid_fingerprint_config")
    return errs
