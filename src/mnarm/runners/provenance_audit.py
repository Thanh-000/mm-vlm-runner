"""Provenance, schema, split, contract, and interruption auditor for MNARM checkpoints and zips."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from mnarm.runners.protocol_validation import KNOWN_BENCHMARK_DATASETS, VALID_PROTOCOLS, verify_v4_protocol_artifact
from mnarm.core.io import sha256_bytes, write_json_atomic

DERIVED_SUPP_FILES: frozenset[str] = frozenset({
    "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json", "ICCV_SUPPLEMENTARY_MASTER_SUMMARY.md",
    "ICCV_SUPP_PIECE1_MULTISEED.md", "ICCV_SUPP_PIECE1_MULTISEED.tex",
    "ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY.md", "ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY.tex",
    "ICCV_SUPP_PIECE2_SCALING_OOD.md", "ICCV_SUPP_PIECE2_SCALING_OOD.tex",
    "ICCV_SUPP_PIECE3_MNAR_SWEEP.md", "ICCV_SUPP_PIECE3_MNAR_SWEEP.tex",
    "ICCV_SUPP_PIECE4_REBQ_NATIVE.md", "ICCV_SUPP_PIECE4_REBQ_NATIVE.tex",
    "ICCV_ECOSYSTEM_MASTER_RESULTS.json", "ICCV_ECOSYSTEM_MASTER_SUMMARY.md", "ICCV_ECOSYSTEM_MASTER_TABLE.tex",
    "ICCV_ECOSYSTEM_MASTER_TABLE_DEV.tex", "ICCV_ECOSYSTEM_MASTER_TABLE_TEST.tex",
    "figures/fig_mnar_severity_sweep.png", "figures/fig_mnar_severity_sweep.pdf",
})


def _is_ephemeral_log_file(rel: str) -> bool:
    return Path(rel).suffix.lower() == ".log"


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


_RESULT_FILENAMES = (
    "ICCV_PROTOCOL_RESULTS.json",
    "ICCV_PROTOCOL_TEST_RESULTS.json",
    "ICCV_REBQ_RESULTS.json",
    "ICCV_REBQ_TEST_RESULTS.json",
)


def _semantic_cell_key(rel: str, raw: bytes) -> tuple[str, ...] | None:
    p = Path(rel)
    if p.name not in _RESULT_FILENAMES:
        return None
    try:
        d = json.loads(raw.decode("utf8"))
    except Exception:
        return None
    c = d.get("config") or ((d.get("provenance") or {}).get("config") if isinstance(d.get("provenance"), dict) else None) or {}
    top = p.parts[0] if len(p.parts) > 1 else ""
    sp = str(d.get("split") or ("test" if p.name.endswith("TEST_RESULTS.json") else "dev"))
    rate = str(int(round(float(c.get("mnar_missing_rate", 1.0)) * 100)))
    ds_k = str(c.get("dataset", d.get("dataset", "")))
    bb_k = str(c.get("backbone", d.get("backbone", "")))
    pr_k = str(c.get("protocol", d.get("protocol", "")))
    return (top, str(c.get("seed", "")), rate, ds_k, bb_k, pr_k, sp)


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
    keep = ("RUN_LOCK.json", *_RESULT_FILENAMES)
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            return src.name, {nm: zf.read(nm) for nm in sorted(zf.namelist()) if nm.endswith(keep)}
    if src.is_dir():
        return src.name, {
            p.relative_to(src).as_posix(): p.read_bytes()
            for p in sorted(src.rglob("*.json"))
            if p.name in keep
        }
    raise FileNotFoundError(f"Unsupported provenance source: {src}")


def audit_artifact_sources(sources: list[Path]) -> dict[str, Any]:
    """Classify every protocol cell across directories/zips by schema, lock completeness, and contract linkage."""
    reports: list[dict[str, Any]] = []
    totals = Counter()
    for src in sources:
        label, blobs = _iter_source_files(src)
        dirs: dict[str, dict[str, Any]] = {}
        raw_blobs: dict[str, dict[str, bytes]] = {}
        for rel, raw in blobs.items():
            p = Path(rel)
            dkey = p.parent.as_posix()
            dirs.setdefault(dkey, {})[p.name] = json.loads(raw.decode("utf8"))
            raw_blobs.setdefault(dkey, {})[p.name] = raw

        cells: list[dict[str, Any]] = []
        src_counts = Counter()
        unverified_missing: list[str] = []
        seen_split_rids: dict[tuple[str, str], str] = {}
        _is_rho100_dir = lambda dk: bool(re.search(r"(?:^|/)mnar_sweep/[^/]+/rho_100(?:/|$)", dk))
        for dkey in sorted(dirs, key=lambda dk: (_is_rho100_dir(dk), dk)):
            files = dirs[dkey]
            lk = files.get("RUN_LOCK.json")
            res_dev = files.get("ICCV_PROTOCOL_RESULTS.json")
            res_tst = files.get("ICCV_PROTOCOL_TEST_RESULTS.json")
            rebq_dev = files.get("ICCV_REBQ_RESULTS.json")
            rebq_tst = files.get("ICCV_REBQ_TEST_RESULTS.json")
            is_rebq_dir = (res_dev is None and res_tst is None) and (rebq_dev is not None or rebq_tst is not None)
            if is_rebq_dir:
                res_dev, res_tst = rebq_dev, rebq_tst
            reasons: list[str] = []
            is_mirror = False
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
            has_v4_controls = (not is_rebq_dir) and all(
                r is not None and "seq_tower_ce" in r.get("arms", {}) and "theta0_frozen" in r.get("arms", {})
                for r in (res_dev, res_tst) if r is not None
            )
            f_dev = "ICCV_REBQ_RESULTS.json" if is_rebq_dir else "ICCV_PROTOCOL_RESULTS.json"
            f_tst = "ICCV_REBQ_TEST_RESULTS.json" if is_rebq_dir else "ICCV_PROTOCOL_TEST_RESULTS.json"
            for sp, r, fn in (("dev", res_dev, f_dev), ("test", res_tst, f_tst)):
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
                    if is_rebq_dir and lk is not None:
                        if lk.get("status") != "completed" or sp not in (lk.get("completed_splits") or []):
                            reasons.append(f"{sp}:lock_not_completed")
                        if not lk.get("run_id") or (r.get("provenance") or {}).get("run_id") != lk.get("run_id"):
                            reasons.append(f"{sp}:lock_provenance_run_mismatch")
                    cfg_r = r.get("config") or ((r.get("provenance") or {}).get("config") if isinstance(r.get("provenance"), dict) else {}) or {}
                    m_seed = re.search(r"/seed_(\d+)/", f"/{dkey}/")
                    if m_seed and str(cfg_r.get("seed")) != m_seed.group(1):
                        reasons.append(f"seed_mismatch:{sp}")
                rid = (r.get("provenance") or {}).get("run_id") if isinstance(r.get("provenance"), dict) else None
                if isinstance(rid, str) and rid:
                    if (sp, rid) in seen_split_rids and seen_split_rids[(sp, rid)] != dkey:
                        prev_dkey = seen_split_rids[(sp, rid)]
                        if _is_rho100_dir(dkey) and raw_blobs.get(dkey, {}).get(fn) == raw_blobs.get(prev_dkey, {}).get(fn):
                            is_mirror = True
                        else:
                            reasons.append(f"{sp}:duplicate_run_id")
                    else:
                        seen_split_rids[(sp, rid)] = dkey

            if res_dev is None and res_tst is None:
                status = "quarantined_orphan_or_interrupted"
            elif "mnarm-iccv-protocol-v4" in schemas.values():
                if set(schemas.values()) == {"mnarm-iccv-protocol-v4"} and not reasons:
                    status = "mirror_of_seed_11" if is_mirror else "v4_verified"
                else:
                    status = "quarantined_incomplete_or_mismatched"
            elif is_rebq_dir and set(schemas.values()) == {"mnarm-iccv-rebq-v1"}:
                if not reasons:
                    status = "mirror_of_seed_11" if is_mirror else "rebq_v1_verified"
                else:
                    status = "quarantined_incomplete_or_mismatched"
            elif lk is not None and not any("mismatch" in rs or "disallowed" in rs or "duplicate" in rs for rs in reasons) and dh.get("dataset_manifest_sha256"):
                status = "legacy_with_manifest_hash"
            elif lk is not None and not any("mismatch" in rs or "disallowed" in rs or "duplicate" in rs for rs in reasons) and dh.get("plans_sha256"):
                status = "legacy_with_plan_hash"
            else:
                status = "quarantined_incomplete_or_mismatched"

            if status not in ("v4_verified", "rebq_v1_verified", "mirror_of_seed_11"):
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
        cells.sort(key=lambda c: c["dir"])
        reports.append({"source": label, "counts": dict(src_counts), "unverified_missing_lock_or_provenance": unverified_missing, "cells": cells})
    all_unverified = [f"{r['source']}::{u}" for r in reports for u in r["unverified_missing_lock_or_provenance"]]
    return {"schema": "mnarm-provenance-audit-v2", "total_counts": dict(totals), "unverified_count": len(all_unverified), "unverified_missing_lock_or_provenance": all_unverified, "sources": reports}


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
