"""Provenance, schema, split, contract, and interruption auditor for MNARM checkpoints and zips."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from mnarm.core.io import write_json_atomic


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
            lk_ok = bool(
                lk is not None
                and lk.get("schema") == "mnarm-run-lock-v2"
                and lk.get("status") == "completed"
                and lk.get("run_id")
                and lk.get("run_fingerprint")
            )
            prov_ok = lk_ok and all(
                r.get("provenance", {}).get("run_id") == lk.get("run_id")
                and r.get("provenance", {}).get("run_fingerprint") == lk.get("run_fingerprint")
                for r in (res_dev, res_tst) if r is not None
            )
            m_seed = re.search(r"/seed_(\d+)/", f"/{dkey}/")
            if m_seed:
                for sp, r in (("dev", res_dev), ("test", res_tst)):
                    if r is not None and str(r.get("config", {}).get("seed")) != m_seed.group(1):
                        reasons.append(f"seed_mismatch:{sp}")

            if res_dev is None and res_tst is None:
                status = "quarantined_orphan_or_interrupted"
            elif set(schemas.values()) == {"mnarm-iccv-protocol-v4"} and prov_ok and dh.get("stage_contract_sha256") and dh.get("dataset_manifest_sha256") and not reasons:
                status = "v4_verified"
            elif lk is not None and (res_dev is not None or res_tst is not None) and dh.get("dataset_manifest_sha256") and "seed_mismatch" not in ",".join(reasons):
                status = "legacy_pre_v4_complete_cluster_disjoint"
            elif lk is not None and dh.get("plans_sha256"):
                status = "legacy_pre_v4_crisismmd_plans_overlap"
            else:
                status = "quarantined_incomplete_or_mismatched"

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
        reports.append({"source": label, "counts": dict(src_counts), "cells": cells})
    return {"schema": "mnarm-provenance-audit-v1", "total_counts": dict(totals), "sources": reports}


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
