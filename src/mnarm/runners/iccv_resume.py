"""Resume-cache and requested-arm validation helpers for ICCV Same-Bank runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mnarm.data.replay_and_hashes import is_resume_config_and_lock_valid
from mnarm.methods import ALL_MERGE_METHODS
from mnarm.runners.iccv_gda import GDA_ARMS
from mnarm.runners.iccv_report import SEQ_ORACLE_ARMS
from mnarm.runners.iccv_v6_helpers import CS2_CL_V6_ARMS, v6_enabled
from mnarm.runners.pgm_arms import pgm_variants


AUTHOR_SOTA_V5_ARMS = (*GDA_ARMS, "ranpac", "fecam", "mg_clip_verbatim", "dc_lora_strict", "joint_oracle_lmnar")
VAL_SCALED_MERGE_ARMS = ("opcm_val_a", "tsvm_val_a", "iso_cts_val_a", "dc_lora_val_a", "ta_sum_val_a")


def fast_lock_matches(
    lock_path: Path,
    expected_git_commit: str | None = None,
    expected_code_tree_sha256: str | None = None,
) -> bool:
    """Fast O(1) RUN_LOCK.json check rejecting stale commits/code trees before image hashing."""
    if not lock_path.is_file():
        return False
    try:
        lk = json.loads(lock_path.read_text(encoding="utf8"))
    except Exception:
        return False
    if lk.get("status") != "completed":
        return False
    if expected_git_commit is not None and lk.get("git_commit") != expected_git_commit:
        return False
    if expected_code_tree_sha256 is not None:
        lk_sha = lk.get("code_tree_sha256")
        if lk_sha is not None and lk_sha != expected_code_tree_sha256:
            return False
    return True


def _requested_arms(config: dict[str, Any]) -> set[str]:
    available = set(ALL_MERGE_METHODS) | set(SEQ_ORACLE_ARMS)
    if not config.get("include_mg_clip", True):
        available.remove("mg_clip")
    if bool(config.get("include_author_sota_v5", False)):
        available.update(AUTHOR_SOTA_V5_ARMS)
    if bool(config.get("val_scale_mergers", False)):
        available.update(VAL_SCALED_MERGE_ARMS)
    if v6_enabled(config):
        available.update(CS2_CL_V6_ARMS)
    available.update(pgm_variants(config))
    selected = set(config.get("arms_subset") or available)
    if selected - available:
        raise ValueError(f"Unknown or disabled arms: {sorted(selected - available)}")
    return selected


def _is_v21_valid(
    p_json: Path,
    expected_cfg: dict[str, Any] | None = None,
    expected_hashes: dict[str, Any] | None = None,
    run_lock_path: Path | None = None,
    *,
    expected_split: str | None = None,
    expected_git_commit: str | None = None,
    expected_turbo: bool | None = None,
    expected_code_tree_sha256: str | None = None,
    expected_hw: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not p_json.is_file():
        return None
    cached_p = json.loads(p_json.read_text(encoding="utf8"))
    arms, tsvm_rg = cached_p.get("arms", {}), cached_p.get("arms", {}).get("tsvm", {}).get("regimes", {})
    requested = _requested_arms(expected_cfg if expected_cfg is not None else cached_p.get("config", {}))
    raw_scores = [arms.get(a, {}).get("regimes", {}).get("raw", {}).get("paired", {}).get("macro_f1") for a in requested]
    ok = (
        cached_p.get("schema") == "mnarm-iccv-protocol-v4"
        and (expected_split is None or cached_p.get("split") == expected_split)
        and all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in raw_scores)
        and (
            "tsvm" not in arms
            or (
                "css_raw_frame" in cached_p.get("ablation_tsvm", {})
                and "ncm" in tsvm_rg
                and "oas_lda" in tsvm_rg
                and "balanced_ece" in tsvm_rg.get("raw", {}).get("paired", {})
                and "cone_scale_p" in tsvm_rg.get("zero_mnar", {}).get("diagnostics", {}).get("towers", {}).get("text", {})
            )
        )
    )
    if ok and not is_resume_config_and_lock_valid(
        cached_p.get("config", {}),
        expected_cfg,
        expected_hashes,
        run_lock_path,
        cached_provenance=cached_p.get("provenance"),
        expected_split=expected_split,
        expected_git_commit=expected_git_commit,
        expected_turbo=expected_turbo,
        expected_code_tree_sha256=expected_code_tree_sha256,
        expected_hw=expected_hw,
    ):
        return None
    return cached_p if ok else None
