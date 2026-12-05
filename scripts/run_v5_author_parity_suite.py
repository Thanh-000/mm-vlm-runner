"""Run Recipe v5 + Verbatim Official Author Baselines (RanPAC, FeCAM, MG-CLIP, DC-Merge alpha, RebQ) and write summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mnarm.core import load_yaml, write_json_atomic
from mnarm.runners.iccv_rebq_baseline import run_iccv_rebq_protocol
from mnarm.runners.iccv_same_bank import run_iccv_same_bank

SUMMARY_TRACKS = (
    ("opcm", "zero_mnar"),
    ("opcm_val_a", "zero_mnar"),
    ("tsvm", "zero_mnar"),
    ("theta0_frozen", "zero_mnar"),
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
    return float(val) if val is not None else None


def write_v5_parity_summary(out_root: Path, dataset: str, seeds: list[int], protocols: list[str], split_name: str = "dev") -> dict[str, Any]:
    """Aggregate completed v5 same-bank + optional RebQ protocol JSONs into JSON and Markdown tables."""
    rows_by_track: dict[str, dict[str, list[float]]] = {f"{a}:{r}": {"paired": [], "view3": []} for a, r in SUMMARY_TRACKS}
    per_cell: list[dict[str, Any]] = []
    sb_fname = "ICCV_PROTOCOL_TEST_RESULTS.json" if split_name == "test" else "ICCV_PROTOCOL_RESULTS.json"
    rq_fname = "ICCV_REBQ_TEST_RESULTS.json" if split_name == "test" else "ICCV_REBQ_RESULTS.json"

    for s in seeds:
        for pr in protocols:
            cell_rec: dict[str, Any] = {"dataset": dataset, "seed": int(s), "protocol": pr, "split": split_name, "scores": {}}
            sb_p = out_root / f"seed_{s}" / "clip_b16_v5" / f"clip_b16_{pr.lower()}" / sb_fname
            if sb_p.is_file():
                arms = json.loads(sb_p.read_text(encoding="utf8")).get("arms", {})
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
            if rq_p.is_file():
                arms_r = json.loads(rq_p.read_text(encoding="utf8")).get("arms", {})
                pf1, v3 = _extract_metric(arms_r, "rebq_vilt", "raw", "paired"), _extract_metric(arms_r, "rebq_vilt", "raw", "view3")
                if pf1 is not None:
                    rows_by_track["rebq_vilt:raw"]["paired"].append(pf1)
                    cell_rec["scores"]["rebq_vilt:raw"] = {"paired_f1": round(pf1, 6), "view3_mean_f1": round(v3, 6) if v3 is not None else None}
                if v3 is not None:
                    rows_by_track["rebq_vilt:raw"]["view3"].append(v3)
            if cell_rec["scores"]:
                per_cell.append(cell_rec)

    agg: dict[str, dict[str, Any]] = {}
    lines = [
        f"# Recipe v5 & Verbatim Author-Parity Summary ({dataset}, split={split_name})",
        "",
        "| Track | Cells | Mean Paired Macro-F1 (%) | Mean 3-View F1 (%) |",
        "|---|---:|---:|---:|",
    ]
    for a, r in SUMMARY_TRACKS:
        key = f"{a}:{r}"
        ps, vs = rows_by_track[key]["paired"], rows_by_track[key]["view3"]
        if not ps:
            continue
        pm = 100.0 * sum(ps) / len(ps)
        vm = 100.0 * sum(vs) / len(vs) if vs else None
        agg[key] = {"n_cells": len(ps), "mean_paired_f1_pct": round(pm, 3), "mean_view3_f1_pct": round(vm, 3) if vm is not None else None}
        lines.append(f"| `{key}` | {len(ps)} | {pm:.2f} | {f'{vm:.2f}' if vm is not None else '-'} |")

    summary = {"schema": "mnarm-v5-parity-summary-v1", "dataset": dataset, "split": split_name, "seeds": seeds, "protocols": protocols, "aggregate": agg, "cells": per_cell}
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
    summary = write_v5_parity_summary(args.out, args.dataset, [int(s) for s in args.seeds], protos, split_name=("test" if args.confirm_freeze else "dev"))
    print(f"[V5 PARITY SUMMARY WRITTEN] {args.out / 'V5_AUTHOR_PARITY_SUMMARY.md'} ({len(summary['aggregate'])} tracks)")


if __name__ == "__main__":
    main()
