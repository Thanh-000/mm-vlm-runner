"""Deterministic CPU auditor for stream exposure, label disagreement, and dev-only factorial contrasts."""

from __future__ import annotations

import argparse
import json
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from mnarm.core.io import sha256_bytes, sha256_file, write_json_atomic
from mnarm.data.crisismmd import CRISISMMD_CLASSES, assert_zero_split_overlap
from mnarm.data.protocol_builder import build_stages_from_splits
from mnarm.runners.iccv_uid_and_ckpt import compute_stream_exposure_stats
from mnarm.runners.protocol_validation import class_order_seed_used, verify_v4_protocol_artifact


def _read_manifest_from_tar(tar_path: Path) -> dict[str, Any]:
    with tarfile.open(tar_path, "r:xz") as tf:
        return json.loads(tf.extractfile(tf.getmember("manifest.json")).read().decode("utf8"))


def audit_crisismmd_streams_and_labels(tar_path: Path, seeds: tuple[int, ...] = (11, 22, 33, 44, 55), *, images_dir: Path | None = None) -> dict[str, Any]:
    """Reconstruct CrisisMMD P1-P4 stream difficulty across coupled vs fixed class-order seeds plus dev disagreement."""
    mf = _read_manifest_from_tar(tar_path)
    norm = lambda rs: [
        {"uid": r["sample_id"], "sample_id": r["sample_id"], "group_id": r["sample_id"], "label": int(r["label"]),
         "text": "", "text_sha256": r["text_sha256"], "image": Path(r["image"]), "image_sha256": str(r.get("image_sha256", ""))}
        for r in rs
    ]
    tr, dv, ts = norm(mf["rows"]["train"]), norm(mf["rows"]["dev"]), norm(mf["rows"]["test"])
    if images_dir is not None:
        for r in tr + dv:
            r["image_sha256"] = sha256_file(images_dir / r["image"])
    ov = assert_zero_split_overlap({"train": tr, "dev": dv, "test": ts}, official_eval_splits=True)
    prompts = [f"cls {c}" for c in CRISISMMD_CLASSES]

    coupled_p3, fixed_p3 = [], []
    for s in seeds:
        for co_s, dst in ((s, coupled_p3), (11, fixed_p3)):
            ds = build_stages_from_splits(
                dataset_name="crisismmd", tr_rows=tr, dev_rows_raw=dv, test_rows_raw=ts,
                class_names=CRISISMMD_CLASSES, orig_prompts=prompts, unseen_prompts=prompts,
                protocol="P3", allow_test=False, seed=s, split_seed=11, class_order_seed=co_s, mnar_missing_rate=1.0,
                overlap_audit=ov, official_eval_splits=True, lookup_override={r["uid"]: {"uid": r["uid"], "label": r["label"]} for r in tr + dv},
            )
            st = compute_stream_exposure_stats(ds, list(range(8)))
            dst.append({"seed": s, "class_order_seed": co_s, **st["fit_obs_modality_counts"], "text_only_pct": round(st["fit_obs_modality_shares"]["text_only"] * 100.0, 2)})

    dev_rows = mf["rows"]["dev"]
    n_txt_dis = sum(1 for r in dev_rows if int(r["label_text"]) != int(r["label"]))
    n_img_dis = sum(1 for r in dev_rows if int(r["label_image"]) != int(r["label"]))
    n_cross = sum(1 for r in dev_rows if int(r["label_text"]) != int(r["label_image"]))
    by_cls = {str(c): 0 for c in range(8)}
    for r in dev_rows:
        by_cls[str(int(r["label"]))] += 1
    tr_ev = sorted({str(r["image"]).split("/")[1] for r in mf["rows"]["train"] if "/" in str(r["image"])})
    dv_ev = sorted({str(r["image"]).split("/")[1] for r in dev_rows if "/" in str(r["image"])})
    return {
        "partition_basis": "verified_train_dev_image_bytes" if images_dir is not None else "manifest_only_historical",
        "overlap": ov,
        "coupled_p3_streams": coupled_p3,
        "fixed_order_p3_streams": fixed_p3,
        "dev_label_disagreement": {
            "n_dev": len(dev_rows),
            "n_text_diff_joint": n_txt_dis, "pct_text_diff_joint": round(n_txt_dis * 100.0 / len(dev_rows), 2),
            "n_image_diff_joint": n_img_dis, "pct_image_diff_joint": round(n_img_dis * 100.0 / len(dev_rows), 2),
            "n_text_diff_image": n_cross, "pct_text_diff_image": round(n_cross * 100.0 / len(dev_rows), 2),
            "dev_support_by_class": by_cls,
        },
        "event_overlap": {"train_events": tr_ev, "dev_events": dv_ev, "shared_events": sorted(set(tr_ev) & set(dv_ev)), "unseen_dev_events": sorted(set(dv_ev) - set(tr_ev))},
    }


def _pf1(rec: dict[str, Any], arm: str, reg: str) -> float | None:
    v = rec.get("arms", {}).get(arm, {}).get("regimes", {}).get(reg, {}).get("paired", {}).get("macro_f1")
    return float(v) * 100.0 if v is not None else None


def audit_dev_factorial_sources(sources: list[Path], *, raise_on_conflict: bool = True) -> dict[str, Any]:
    """Extract matched within-cell dev-ONLY 2x2 factorial contrasts with deduplication and strict provenance gates."""
    tier_rows: dict[str, list[dict[str, Any]]] = {"v4_verified": [], "legacy_pre_v4_complete_cluster_disjoint": [], "legacy_pre_v4_crisismmd_plans_overlap": []}
    seen_cells: dict[tuple[Any, ...], tuple[str, str]] = {}
    quarantined_v4: list[str] = []
    dup_skipped = 0
    test_exposure: list[dict[str, Any]] = []
    missing_diag = Counter()

    for src in sources:
        dev_js: dict[str, dict[str, Any]] = {}
        locks: dict[str, dict[str, Any]] = {}
        n_test_files = 0
        uid_files = set()
        if src.is_file() and src.suffix.lower() == ".zip":
            with zipfile.ZipFile(src, "r") as zf:
                for nm in sorted(zf.namelist()):
                    p = Path(nm)
                    if p.name == "ICCV_PROTOCOL_TEST_RESULTS.json":
                        n_test_files += 1
                    elif p.name == "ICCV_PROTOCOL_RESULTS.json":
                        dev_js[p.parent.as_posix()] = json.loads(zf.read(nm).decode("utf8"))
                    elif p.name == "RUN_LOCK.json":
                        locks[p.parent.as_posix()] = json.loads(zf.read(nm).decode("utf8"))
                    elif p.name == "UID_PREDICTIONS_dev.json":
                        uid_files.add(p.parent.as_posix())
        elif src.is_dir():
            for fp in sorted(src.rglob("*.json")):
                rel_p = fp.relative_to(src).parent.as_posix()
                if fp.name == "ICCV_PROTOCOL_TEST_RESULTS.json":
                    n_test_files += 1
                elif fp.name == "ICCV_PROTOCOL_RESULTS.json":
                    dev_js[rel_p] = json.loads(fp.read_text(encoding="utf8"))
                elif fp.name == "RUN_LOCK.json":
                    locks[rel_p] = json.loads(fp.read_text(encoding="utf8"))
                elif fp.name == "UID_PREDICTIONS_dev.json":
                    uid_files.add(rel_p)
        test_exposure.append({"source": src.name, "dev_files_read": len(dev_js), "test_files_present_unread": n_test_files})

        for dkey, d in sorted(dev_js.items()):
            if "split" in d and str(d.get("split")) != "dev":
                continue
            lk = locks.get(dkey)
            dh = (lk or {}).get("dataset_hashes", {})
            if d.get("schema") == "mnarm-iccv-protocol-v4":
                if verify_v4_protocol_artifact(d, lk, expected_split="dev", rel_path=f"{dkey}/ICCV_PROTOCOL_RESULTS.json"):
                    quarantined_v4.append(f"{src.name}::{dkey}")
                    continue
                tier = "v4_verified"
            elif lk and dh.get("dataset_manifest_sha256"):
                tier = "legacy_pre_v4_complete_cluster_disjoint"
            elif lk and dh.get("plans_sha256"):
                tier = "legacy_pre_v4_crisismmd_plans_overlap"
            else:
                continue
            cfg = d.get("config", {})
            cell_key = (
                tier, str(cfg.get("dataset", "crisismmd")), str(cfg.get("backbone", "")),
                str(cfg.get("protocol", "")).upper(), int(cfg.get("seed", 11)),
                class_order_seed_used(cfg),
                round(float(cfg.get("mnar_missing_rate", 1.0)), 8),
                tuple(sorted(str(a) for a in cfg["arms_subset"])) if cfg.get("arms_subset") else None,
            )
            digest = sha256_bytes(json.dumps(d, sort_keys=True).encode("utf8"))
            if cell_key in seen_cells:
                prev_src, prev_digest = seen_cells[cell_key]
                if prev_digest == digest:
                    dup_skipped += 1
                    continue
                if raise_on_conflict:
                    raise ValueError(f"Conflicting duplicate dev cell {cell_key}: {prev_src} vs {src.name}::{dkey}")
                quarantined_v4.append(f"conflict:{src.name}::{dkey}")
                continue
            seen_cells[cell_key] = (f"{src.name}::{dkey}", digest)
            if dkey not in uid_files:
                missing_diag[f"{tier}:missing_uid_predictions"] += 1
            if "theta0_frozen" not in d.get("arms", {}):
                missing_diag[f"{tier}:missing_theta0_frozen"] += 1
            tz, tn, to = _pf1(d, "tsvm", "zero_mnar"), _pf1(d, "tsvm", "ncm"), _pf1(d, "tsvm", "oas_lda")
            mz, mn, pr = _pf1(d, "mean", "zero_mnar"), _pf1(d, "mean", "ncm"), _pf1(d, "pal_rls", "raw")
            f0 = _pf1(d, "theta0_frozen", "zero_mnar")
            tier_rows[tier].append({
                "source": src.name, "dir": dkey, "dataset": cfg.get("dataset", "crisismmd"),
                "backbone": cfg.get("backbone"), "protocol": cfg.get("protocol"), "seed": cfg.get("seed"),
                "rate": cfg.get("mnar_missing_rate", 1.0),
                "tsvm_css_minus_ncm": (tz - tn) if (tz is not None and tn is not None) else None,
                "tsvm_css_minus_oas": (tz - to) if (tz is not None and to is not None) else None,
                "css_tsvm_minus_mean": (tz - mz) if (tz is not None and mz is not None) else None,
                "ncm_tsvm_minus_mean": (tn - mn) if (tn is not None and mn is not None) else None,
                "did_tsvm_vs_mean_css_minus_ncm": ((tz - tn) - (mz - mn)) if None not in (tz, tn, mz, mn) else None,
                "tsvm_css_minus_theta0_frozen": (tz - f0) if (tz is not None and f0 is not None) else None,
                "tsvm_css_minus_pal_rls": (tz - pr) if (tz is not None and pr is not None) else None,
            })

    summary: dict[str, Any] = {}
    metrics_k = ("tsvm_css_minus_ncm", "tsvm_css_minus_oas", "css_tsvm_minus_mean", "ncm_tsvm_minus_mean", "did_tsvm_vs_mean_css_minus_ncm", "tsvm_css_minus_theta0_frozen", "tsvm_css_minus_pal_rls")
    for tier, rows in tier_rows.items():
        agg = {}
        for mk in metrics_k:
            vs = [float(r[mk]) for r in rows if r[mk] is not None]
            if vs:
                agg[mk] = {"n": len(vs), "mean": round(sum(vs) / len(vs), 3), "min": round(min(vs), 3), "max": round(max(vs), 3), "pos_wins": sum(1 for v in vs if v > 0.0)}
        summary[tier] = {"n_dev_cells": len(rows), "contrasts_pts": agg}
    return {
        "schema": "mnarm-pre-freeze-dev-audit-v1",
        "test_exposure_ledger": test_exposure,
        "duplicate_cells_skipped": dup_skipped,
        "quarantined_unverified_v4": quarantined_v4,
        "missing_diagnostics": dict(missing_diag),
        "tiers": summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-tar", type=Path, required=True)
    ap.add_argument("--images", type=Path, help="Verify train/dev bytes and reconstruct the current CrisisMMD partition")
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, required=True)
    args = ap.parse_args()
    out = {
        "crisismmd": audit_crisismmd_streams_and_labels(args.manifest_tar, images_dir=args.images),
        "dev_factorial": audit_dev_factorial_sources(list(args.inputs)),
    }
    write_json_atomic(args.json_out, out)
    print(f"[FACTORIAL DEV AUDIT DONE] -> {args.json_out}")


if __name__ == "__main__":
    main()
