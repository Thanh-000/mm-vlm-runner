"""Provenance, schema, split, contract, and interruption auditor for MNARM checkpoints and zips."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from mnarm.core.determinism import compute_run_fingerprint
from mnarm.core.io import sha256_bytes, write_json_atomic

KNOWN_BENCHMARK_DATASETS: frozenset[str] = frozenset({"crisismmd", "dmd", "incidents_vqa", "disaster_m3", "scienceqa_mm8"})
VALID_PROTOCOLS: frozenset[str] = frozenset({"P1", "P2", "P3", "P4"})
DERIVED_SUPP_FILES: frozenset[str] = frozenset({
    "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json", "ICCV_SUPPLEMENTARY_MASTER_SUMMARY.md",
    "ICCV_SUPP_PIECE1_MULTISEED.md", "ICCV_SUPP_PIECE1_MULTISEED.tex",
    "ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY.md", "ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY.tex",
    "ICCV_SUPP_PIECE2_SCALING_OOD.md", "ICCV_SUPP_PIECE2_SCALING_OOD.tex",
    "ICCV_SUPP_PIECE3_MNAR_SWEEP.md", "ICCV_SUPP_PIECE3_MNAR_SWEEP.tex",
    "ICCV_ECOSYSTEM_MASTER_RESULTS.json", "ICCV_ECOSYSTEM_MASTER_SUMMARY.md", "ICCV_ECOSYSTEM_MASTER_TABLE.tex",
    "figures/fig_mnar_severity_sweep.png", "figures/fig_mnar_severity_sweep.pdf",
})


def _is_ephemeral_log_file(rel: str) -> bool:
    return Path(rel).suffix.lower() == ".log"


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
    check_fingerprint: bool = False,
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
    if expected_seed is not None and ("seed" not in cfg or int(cfg["seed"]) != int(expected_seed)):
        errs.append(f"seed_mismatch:{cfg.get('seed')!r}!={expected_seed}")
    if expected_class_order_seed is not None:
        cos_v = cfg.get("class_order_seed", cfg.get("seed"))
        if cos_v is None or int(cos_v) != int(expected_class_order_seed):
            errs.append(f"class_order_seed_mismatch:{cos_v!r}!={expected_class_order_seed}")
    if expected_rate_pct is not None and int(round(float(cfg.get("mnar_missing_rate", 1.0)) * 100)) != int(expected_rate_pct):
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
            if m_s and ("seed" not in cfg or int(cfg["seed"]) != int(m_s.group(1))):
                errs.append("path_seed_mismatch")
            if m_r and int(round(float(cfg.get("mnar_missing_rate", 1.0)) * 100)) != int(m_r.group(1)):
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
        lk_ct, pv_ct = lock_doc.get("code_tree_sha256"), (pv.get("code_tree_sha256") if isinstance(pv, dict) else None)
        if (lk_ct is not None or pv_ct is not None) and not (isinstance(lk_ct, str) and lk_ct and lk_ct == pv_ct):
            errs.append("code_tree_sha256_mismatch")
        if expected_code_tree_sha256 is not None and (not isinstance(pv, dict) or pv.get("code_tree_sha256") != expected_code_tree_sha256):
            errs.append("expected_code_tree_sha256_mismatch")
        if not dh.get("dataset_manifest_sha256") or not dh.get("stage_contract_sha256"):
            errs.append("missing_dataset_or_stage_sha256")
        elif not isinstance(pv, dict) or pv.get("dataset_manifest_sha256") != dh.get("dataset_manifest_sha256") or pv.get("stage_contract_sha256") != dh.get("stage_contract_sha256"):
            errs.append("dataset_or_stage_sha256_mismatch")
        elif check_fingerprint and lock_doc.get("run_fingerprint") != compute_run_fingerprint(cfg, dh, git_commit=lock_doc.get("git_commit"), turbo_kernels=bool(lock_doc.get("turbo_kernels", False))):
            errs.append("run_fingerprint_recompute_mismatch")
    return errs


def _is_derived_supp_file(rel: str) -> bool:
    if rel in DERIVED_SUPP_FILES:
        return True
    p = Path(rel)
    if p.name.startswith("ICCV_SAME_BANK_") and p.name.endswith(("_SUMMARY.md", "_TABLE.tex", "_RESULTS.json", "_TEST_RESULTS.json", "_TEST_SUMMARY.md")):
        return True
    return p.parent.name in ("figures", "figures_test") and p.suffix.lower() in (".png", ".pdf")


def restore_checkpoint_zips_safe(zip_candidates: list[Path | None], dst_root: Path) -> list[Path]:
    """Safely pre-audit and restore existing checkpoint ZIPs without silent overwrites."""
    seen: set[Path] = set()
    valid: list[Path] = []
    for zp in zip_candidates:
        if zp is not None and zp.is_file() and zipfile.is_zipfile(zp):
            rz = zp.resolve()
            if rz not in seen:
                seen.add(rz)
                valid.append(zp)
    if valid:
        verify_and_extract_supplementary_zips(valid, dst_root)
    return valid


def _safe_rel(name: str) -> str:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or (len(name) > 1 and name[1] == ":"):
        raise ValueError(f"Unsafe archive entry path: {name!r}")
    return p.as_posix().lstrip("./")


def _semantic_cell_key(rel: str, raw: bytes) -> tuple[str, ...] | None:
    p = Path(rel)
    if p.name not in ("ICCV_PROTOCOL_RESULTS.json", "ICCV_PROTOCOL_TEST_RESULTS.json"):
        return None
    try:
        d = json.loads(raw.decode("utf8"))
    except Exception:
        return None
    c = d.get("config", {})
    top = p.parts[0] if len(p.parts) > 1 else ""
    sp = str(d.get("split") or ("test" if p.name.endswith("TEST_RESULTS.json") else "dev"))
    rate = str(int(round(float(c.get("mnar_missing_rate", 1.0)) * 100)))
    return (top, str(c.get("seed", "")), rate, str(c.get("dataset", "")), str(c.get("backbone", "")), str(c.get("protocol", "")), sp)


def verify_and_extract_supplementary_zips(zip_paths: list[Path], out_dir: Path) -> None:
    """Pre-audit all ZIP inventories and existing target files before extracting a single byte."""
    existing: dict[str, tuple[str, bytes]] = {}
    seen_logs: set[str] = set()
    cells: dict[tuple[str, ...], tuple[str, str, bytes]] = {}
    if out_dir.exists():
        for fp in sorted(out_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(out_dir).as_posix()
            if _is_ephemeral_log_file(rel):
                seen_logs.add(rel)
                continue
            if _is_derived_supp_file(rel):
                continue
            raw = fp.read_bytes()
            existing[rel] = (f"existing:{out_dir.name}", raw)
            ck = _semantic_cell_key(rel, raw)
            if ck is not None:
                cells[ck] = (rel, sha256_bytes(raw), raw)

    planned: dict[str, tuple[str, bytes]] = {}
    for zp in zip_paths:
        with zipfile.ZipFile(zp, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = _safe_rel(info.filename)
                if not rel or _is_derived_supp_file(rel):
                    continue
                raw = zf.read(info.filename)
                if _is_ephemeral_log_file(rel):
                    if rel not in seen_logs:
                        seen_logs.add(rel)
                        planned[rel] = (zp.name, raw)
                    continue
                digest = sha256_bytes(raw)
                prev = planned.get(rel) or existing.get(rel)
                if prev is not None and sha256_bytes(prev[1]) != digest:
                    raise ValueError(f"Zip conflict on {rel}: {prev[0]} vs {zp.name}")
                ck = _semantic_cell_key(rel, raw)
                if ck is not None and ck in cells:
                    prev_rel, prev_digest, _ = cells[ck]
                    if prev_digest != digest:
                        raise ValueError(f"Semantic cell conflict {ck} ({prev_rel} vs {rel} in {zp.name})")
                elif ck is not None:
                    cells[ck] = (rel, digest, raw)
                planned[rel] = (zp.name, raw)

    out_root = out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    for rel, (_, raw) in planned.items():
        if rel in existing:
            continue
        dst = (out_root / rel).resolve()
        dst.relative_to(out_root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)


def _iter_source_files(src: Path) -> tuple[str, dict[str, bytes]]:
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            return src.name, {
                nm: zf.read(nm)
                for nm in sorted(zf.namelist())
                if nm.endswith(("RUN_LOCK.json", "ICCV_PROTOCOL_RESULTS.json", "ICCV_PROTOCOL_TEST_RESULTS.json"))
            }
    if src.is_dir():
        return src.name, {
            p.relative_to(src).as_posix(): p.read_bytes()
            for p in sorted(src.rglob("*.json"))
            if p.name in ("RUN_LOCK.json", "ICCV_PROTOCOL_RESULTS.json", "ICCV_PROTOCOL_TEST_RESULTS.json")
        }
    raise FileNotFoundError(f"Unsupported provenance source: {src}")


def audit_artifact_sources(sources: list[Path]) -> dict[str, Any]:
    """Classify every protocol cell across directories/zips by schema, lock completeness, and contract linkage."""
    reports: list[dict[str, Any]] = []
    totals = Counter()
    for src in sources:
        label, blobs = _iter_source_files(src)
        dirs: dict[str, dict[str, Any]] = {}
        for rel, raw in blobs.items():
            p = Path(rel)
            dkey = p.parent.as_posix()
            dirs.setdefault(dkey, {})[p.name] = json.loads(raw.decode("utf8"))

        cells: list[dict[str, Any]] = []
        src_counts = Counter()
        unverified_missing: list[str] = []
        seen_split_rids: dict[tuple[str, str], str] = {}
        for dkey in sorted(dirs):
            files = dirs[dkey]
            lk = files.get("RUN_LOCK.json")
            res_dev = files.get("ICCV_PROTOCOL_RESULTS.json")
            res_tst = files.get("ICCV_PROTOCOL_TEST_RESULTS.json")
            reasons: list[str] = []
            if lk is None:
                reasons.append("missing_run_lock")
            if res_dev is None and res_tst is None:
                reasons.append("orphan_lock_no_results")
            dh = (lk or {}).get("dataset_hashes", {})
            if lk is not None and not dh.get("stage_contract_sha256"):
                reasons.append("missing_stage_contract_sha256")
            if lk is not None and not dh.get("dataset_manifest_sha256"):
                reasons.append("missing_dataset_manifest_sha256")

            schemas = {sp: r.get("schema") for sp, r in (("dev", res_dev), ("test", res_tst)) if r is not None}
            has_v4_controls = all(
                r is not None and "seq_tower_ce" in r.get("arms", {}) and "theta0_frozen" in r.get("arms", {})
                for r in (res_dev, res_tst) if r is not None
            )
            for sp, r, fn in (("dev", res_dev, "ICCV_PROTOCOL_RESULTS.json"), ("test", res_tst, "ICCV_PROTOCOL_TEST_RESULTS.json")):
                if r is None:
                    continue
                if r.get("schema") == "mnarm-iccv-protocol-v4":
                    for err in verify_v4_protocol_artifact(r, lk, expected_split=sp, rel_path=f"{dkey}/{fn}"):
                        if err not in reasons and not (err == "missing_run_lock" and "missing_run_lock" in reasons):
                            reasons.append(f"{sp}:{err}")
                else:
                    if "split" in r and str(r.get("split")) != sp:
                        reasons.append(f"{sp}:split_mismatch")
                    if sp == "test" and lk is not None and not bool(lk.get("allow_test")):
                        reasons.append("test:lock_test_disallowed")
                    m_seed = re.search(r"/seed_(\d+)/", f"/{dkey}/")
                    if m_seed and str(r.get("config", {}).get("seed")) != m_seed.group(1):
                        reasons.append(f"seed_mismatch:{sp}")
                rid = (r.get("provenance") or {}).get("run_id") if isinstance(r.get("provenance"), dict) else None
                if isinstance(rid, str) and rid:
                    if (sp, rid) in seen_split_rids and seen_split_rids[(sp, rid)] != dkey:
                        reasons.append(f"{sp}:duplicate_run_id")
                    else:
                        seen_split_rids[(sp, rid)] = dkey

            if res_dev is None and res_tst is None:
                status = "quarantined_orphan_or_interrupted"
            elif "mnarm-iccv-protocol-v4" in schemas.values():
                status = "v4_verified" if (set(schemas.values()) == {"mnarm-iccv-protocol-v4"} and not reasons) else "quarantined_incomplete_or_mismatched"
            elif lk is not None and not any("mismatch" in rs or "disallowed" in rs or "duplicate" in rs for rs in reasons) and dh.get("dataset_manifest_sha256"):
                status = "legacy_pre_v4_complete_cluster_disjoint"
            elif lk is not None and not any("mismatch" in rs or "disallowed" in rs or "duplicate" in rs for rs in reasons) and dh.get("plans_sha256"):
                status = "legacy_pre_v4_crisismmd_plans_overlap"
            else:
                status = "quarantined_incomplete_or_mismatched"

            if status != "v4_verified":
                unverified_missing.append(f"{dkey}:status={status},reasons={reasons}")
            src_counts[status] += 1
            totals[status] += 1
            cells.append({
                "dir": dkey,
                "status": status,
                "schemas": schemas,
                "git_commit": (lk or {}).get("git_commit"),
                "allow_test": (lk or {}).get("allow_test"),
                "has_v4_controls": has_v4_controls,
                "reasons": reasons,
            })
        reports.append({"source": label, "counts": dict(src_counts), "unverified_missing_lock_or_provenance": unverified_missing, "cells": cells})
    all_unverified = [f"{r['source']}::{u}" for r in reports for u in r["unverified_missing_lock_or_provenance"]]
    return {"schema": "mnarm-provenance-audit-v1", "total_counts": dict(totals), "unverified_count": len(all_unverified), "unverified_missing_lock_or_provenance": all_unverified, "sources": reports}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()
    res = audit_artifact_sources(list(args.inputs))
    write_json_atomic(args.json_out, res)
    print(f"[PROVENANCE AUDIT DONE] {res['total_counts']} -> {args.json_out}")


if __name__ == "__main__":
    main()
