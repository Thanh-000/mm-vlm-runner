"""Run Recipe v5 with adapted author baselines and summarize matched results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from mnarm.core import load_yaml, write_json_atomic
from mnarm.runners.iccv_gda import GDA_ARMS
from mnarm.core.determinism import comparison_mismatches
from mnarm.runners.iccv_rebq_baseline import is_rebq_protocol_valid, run_iccv_rebq_protocol
from mnarm.runners.protocol_validation import verify_v4_protocol_artifact
from mnarm.runners.iccv_same_bank import run_iccv_same_bank

SUMMARY_TRACKS = (
    ("opcm", "zero_mnar"),
    ("opcm_val_a", "zero_mnar"),
    ("tsvm", "zero_mnar"),
    ("theta0_frozen", "zero_mnar"),
    *((a, "raw") for a in GDA_ARMS),
    ("ranpac", "raw"),
    ("fecam", "raw"),
    ("mg_clip_verbatim", "raw"),
    ("mg_clip", "raw"),
    ("pal_rls", "raw"),
    ("joint_oracle_lmnar", "zero_mnar"),
    ("rebq_vilt", "raw"),
)


def _extract_metric(arms: dict[str, Any], arm: str, reg: str, view: str = "paired") -> float | None:
    blk = arms.get(arm, {}).get("regimes", {}).get(reg)
    if not blk:
        return None
    if view == "view3":
        val = blk.get("summary", {}).get("view3_mean_f1")
    else:
        val = blk.get(view, {}).get("macro_f1")
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not 0 <= val <= 1:
        raise ValueError(f"Invalid {arm}:{reg} {view} metric")
    return float(val)


def write_v5_parity_summary(out_root: Path, dataset: str, seeds: list[int], protocols: list[str], split_name: str = "dev", *, include_rebq: bool = False) -> dict[str, Any]:
    """Aggregate completed v5 same-bank + optional RebQ protocol JSONs into JSON and Markdown tables."""
    if split_name not in ("dev", "test") or not seeds or not protocols:
        raise ValueError("Expected dev/test and at least one seed and protocol")
    if len(set(seeds)) != len(seeds) or len(set(protocols)) != len(protocols) or set(protocols) - {"P1", "P2", "P3", "P4"}:
        raise ValueError("Invalid or duplicate seed/protocol cells")
    docs = {}
    rows_by_track: dict[str, dict[str, list[float]]] = {f"{a}:{r}": {"paired": [], "view3": []} for a, r in SUMMARY_TRACKS}
    per_cell: list[dict[str, Any]] = []
    sb_fname = "ICCV_PROTOCOL_TEST_RESULTS.json" if split_name == "test" else "ICCV_PROTOCOL_RESULTS.json"
    rq_fname = "ICCV_REBQ_TEST_RESULTS.json" if split_name == "test" else "ICCV_REBQ_RESULTS.json"

    for s in seeds:
        for pr in protocols:
            cell_rec: dict[str, Any] = {"dataset": dataset, "seed": int(s), "protocol": pr, "split": split_name, "scores": {}}
            sb_p = out_root / f"seed_{s}" / "clip_b16_v5" / f"clip_b16_{pr.lower()}" / sb_fname
            if sb_p.is_file():
                doc = json.loads(sb_p.read_text(encoding="utf8"))
                lock = json.loads(sb_p.with_name("RUN_LOCK.json").read_text(encoding="utf8"))
                errors = verify_v4_protocol_artifact(
                    doc, lock, expected_split=split_name, expected_dataset=dataset, expected_backbone="clip_b16",
                    expected_protocol=pr, expected_seed=s, expected_class_order_seed=s, rel_path=sb_p.relative_to(out_root),
                )
                cfg = doc["config"]
                if cfg.get("recipe_version") != "v5" or not cfg.get("include_author_sota_v5"):
                    errors.append("expected_v5_author_baselines")
                if errors:
                    raise ValueError(f"{sb_p}: {errors}")
                docs[s, pr] = doc
                arms = doc["arms"]
                for a, r in SUMMARY_TRACKS:
                    if a == "rebq_vilt":
                        continue
                    pf1, v3 = _extract_metric(arms, a, r, "paired"), _extract_metric(arms, a, r, "view3")
                    if pf1 is not None:
                        rows_by_track[f"{a}:{r}"]["paired"].append(pf1)
                        cell_rec["scores"][f"{a}:{r}"] = {"paired_f1": round(pf1, 6), "view3_mean_f1": round(v3, 6) if v3 is not None else None}
                    if v3 is not None:
                        rows_by_track[f"{a}:{r}"]["view3"].append(v3)
            rq_p = out_root / f"seed_{s}" / f"rebq_vilt_{pr.lower()}" / rq_fname
            if include_rebq and rq_p.is_file() and (s, pr) in docs:
                rq_doc = is_rebq_protocol_valid(
                    rq_p, cfg, lock["dataset_hashes"], rq_p.with_name("RUN_LOCK.json"),
                    expected_split=split_name, expected_git_commit=lock.get("git_commit"),
                    expected_code_tree_sha256=lock.get("code_tree_sha256"),
                )
                if rq_doc is None:
                    raise ValueError(f"{rq_p}: incompatible RebQ run or data contract")
                arms_r = rq_doc["arms"]
                pf1, v3 = _extract_metric(arms_r, "rebq_vilt", "raw", "paired"), _extract_metric(arms_r, "rebq_vilt", "raw", "view3")
                if pf1 is not None:
                    rows_by_track["rebq_vilt:raw"]["paired"].append(pf1)
                    cell_rec["scores"]["rebq_vilt:raw"] = {"paired_f1": round(pf1, 6), "view3_mean_f1": round(v3, 6) if v3 is not None else None}
                if v3 is not None:
                    rows_by_track["rebq_vilt:raw"]["view3"].append(v3)
            per_cell.append(cell_rec)

    for axis, groups in (
        ("protocol", [[doc for (seed, _), doc in docs.items() if seed == s] for s in seeds]),
        ("coupled_seed", [[doc for (_, proto), doc in docs.items() if proto == pr] for pr in protocols]),
    ):
        for group in groups:
            mismatches = comparison_mismatches(group, axis=axis)
            if mismatches:
                raise ValueError(f"Incompatible {axis} comparison: {mismatches}")
    expected = len(seeds) * len(protocols)

    agg: dict[str, dict[str, Any]] = {}
    lines = [
        f"# Recipe v5 & Adapted Baseline Summary ({dataset}, split={split_name})",
        "",
        "| Track | Cells | Mean Paired Macro-F1 (%) | Mean 3-View F1 (%) |",
        "|---|---:|---:|---:|",
    ]
    for a, r in SUMMARY_TRACKS:
        key = f"{a}:{r}"
        ps, vs = rows_by_track[key]["paired"], rows_by_track[key]["view3"]
        if not ps and not vs:
            continue
        if len(ps) != expected or len(vs) != expected:
            agg[key] = {"n_cells": len(ps), "n_view3": len(vs), "complete": False,
                        "mean_paired_f1_pct": None, "mean_view3_f1_pct": None}
            lines.append(f"| `{key}` | {len(ps)}/{expected} paired, {len(vs)}/{expected} 3-view | incomplete | incomplete |")
            continue
        pm = 100.0 * sum(ps) / len(ps)
        vm = 100.0 * sum(vs) / len(vs) if vs else None
        agg[key] = {"n_cells": len(ps), "complete": True, "mean_paired_f1_pct": round(pm, 3), "mean_view3_f1_pct": round(vm, 3) if vm is not None else None}
        lines.append(f"| `{key}` | {len(ps)} | {pm:.2f} | {f'{vm:.2f}' if vm is not None else '-'} |")

    summary = {"schema": "mnarm-v5-parity-summary-v1", "dataset": dataset, "split": split_name, "seeds": seeds, "protocols": protocols, "expected_cells": expected, "include_rebq": include_rebq, "aggregate": agg, "cells": per_cell}
    write_json_atomic(out_root / "V5_AUTHOR_PARITY_SUMMARY.json", summary)
    (out_root / "V5_AUTHOR_PARITY_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=str, required=True, choices=["crisismmd", "dmd", "scienceqa_mm8", "disaster_m3", "incidents_vqa"])
    ap.add_argument("--seq-inputs", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--protocols", nargs="+", default=["P4", "P3", "P2", "P1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[11])
    ap.add_argument("--text-source-mode", type=str, default="annotated_report", choices=["annotated_report", "pre_annotation_only"])
    ap.add_argument("--include-rebq", action="store_true")
    ap.add_argument("--confirm-freeze", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg_base = load_yaml(repo_root / "configs" / f"iccv_{args.dataset}_clip_v5.yaml")
    protos = [str(p).upper() for p in args.protocols]
    for s in args.seeds:
        cfg = {**cfg_base, "seed": int(s), "split_seed": 11, "class_order_seed": int(s), "text_source_mode": args.text_source_mode}
        sb_out = args.out / f"seed_{s}" / "clip_b16_v5"
        run_iccv_same_bank(cfg, args.seq_inputs, args.images, sb_out, protocols=protos, resume=args.resume, confirm_freeze=args.confirm_freeze)
        if args.include_rebq:
            for pr in protos:
                rq_cfg = {**cfg, "protocol": pr}
                run_iccv_rebq_protocol(rq_cfg, args.seq_inputs, args.images, args.out / f"seed_{s}" / f"rebq_vilt_{pr.lower()}", confirm_freeze=args.confirm_freeze)
    summary = write_v5_parity_summary(args.out, args.dataset, [int(s) for s in args.seeds], protos, split_name=("test" if args.confirm_freeze else "dev"), include_rebq=args.include_rebq)
    print(f"[V5 PARITY SUMMARY WRITTEN] {args.out / 'V5_AUTHOR_PARITY_SUMMARY.md'} ({len(summary['aggregate'])} tracks)")


if __name__ == "__main__":
    main()
