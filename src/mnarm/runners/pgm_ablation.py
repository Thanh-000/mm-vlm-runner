"""Component ablation of PGM: run the Same-Bank pipeline with PGM variants, then summarise against OPCM and pgm_full."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from mnarm.core import load_yaml
from mnarm.runners.pgm_arms import PGM_DEFAULT_VARIANTS

COMPONENTS = {
    "pgm_full": "all components: kernel-selected coefficients (eps_U) + exposure weights (gamma), layer groups, lam=1",
    "pgm_no_eps": "without eps_U coefficient selection (alpha = 1): OPCM with exposure weights only",
    "pgm_no_gamma": "without exposure weights (gamma = 1): OPCM with eps_U coefficients only",
    "pgm_tower": "coefficient groups = one per tower (coarse)",
    "pgm_tensor": "coefficient groups = one per tensor (fine)",
    "pgm_lam_low": "lam = 0.1 (eps_U dominates)",
    "pgm_lam_high": "lam = 10 (coefficients pulled to 1)",
}
METRICS = ("paired_f1", "zs_uni", "bece", "early_recall", "late_recall", "unseen_prompt_f1", "unseen_prompt_f1_reanchored")


def _cell(arm: dict[str, Any]) -> dict[str, float | None]:
    zm = arm.get("regimes", {}).get("zero_mnar", {})
    paired, summ = zm.get("paired", {}), zm.get("summary", {})
    ep = arm.get("encoder_preservation", {})
    return {
        "paired_f1": paired.get("macro_f1"), "zs_uni": summ.get("zero_support_unimodal_recall"),
        "bece": paired.get("balanced_ece"), "early_recall": paired.get("early_recall"), "late_recall": paired.get("late_recall"),
        "unseen_prompt_f1": ep.get("unseen_prompt_vs_theta0_f1"), "unseen_prompt_f1_reanchored": ep.get("unseen_prompt_reanchored_f1"),
    }


def collect(root: Path) -> dict[tuple[str, str, str], dict[str, float | None]]:
    cells: dict[tuple[str, str, str], dict[str, float | None]] = {}
    for f in sorted(root.rglob("ICCV_PROTOCOL_RESULTS.json")):
        seed = next((p for p in f.parts if p.startswith("seed")), "seed")
        proto = f.parent.name.rsplit("_", 1)[-1].upper()
        for arm, rec in json.loads(f.read_text(encoding="utf8")).get("arms", {}).items():
            cells[(arm, proto, seed)] = _cell(rec)
    return cells


def summarise(cells: dict[tuple[str, str, str], dict[str, float | None]]) -> list[dict[str, Any]]:
    by_arm: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for arm, proto, seed in cells:
        by_arm[arm].append((proto, seed))
    def mean(arm: str, metric: str, ref: str | None = None) -> float | None:
        vals = []
        for proto, seed in by_arm[arm]:
            v = cells[(arm, proto, seed)][metric]
            if ref is not None:
                r = cells.get((ref, proto, seed), {}).get(metric)
                v = None if (v is None or r is None) else v - r
            if v is not None:
                vals.append(float(v))
        return statistics.fmean(vals) if vals else None
    rows = []
    for arm in sorted(by_arm, key=lambda a: (a not in ("theta0_frozen", "opcm"), a)):
        row: dict[str, Any] = {"arm": arm, "n_cells": len(by_arm[arm]), "what": COMPONENTS.get(arm, "")}
        for m in METRICS:
            row[m] = mean(arm, m)
            row[f"{m}_minus_opcm"] = mean(arm, m, "opcm") if arm != "opcm" else None
            row[f"{m}_minus_pgm_full"] = mean(arm, m, "pgm_full") if arm not in ("pgm_full",) else None
        rows.append(row)
    return rows


def _fmt(v: Any) -> str:
    return "" if v is None else (f"{100 * v:.2f}" if isinstance(v, float) else str(v))


def write_tables(rows: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "PGM_ABLATION.csv").open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["arm"])
        w.writeheader()
        w.writerows(rows)
    head = "| Arm | Paired F1 | ZS-Uni | bECE | d F1 vs OPCM | d ZS-Uni vs OPCM | d bECE vs OPCM | d F1 vs pgm_full | cells | Component |"
    lines = [head, "|" + "---|" * 10]
    for r in rows:
        lines.append("| " + " | ".join([
            r["arm"], _fmt(r["paired_f1"]), _fmt(r["zs_uni"]), _fmt(r["bece"]), _fmt(r["paired_f1_minus_opcm"]),
            _fmt(r["zs_uni_minus_opcm"]), _fmt(r["bece_minus_opcm"]), _fmt(r["paired_f1_minus_pgm_full"]), str(r["n_cells"]), r["what"],
        ]) + " |")
    (out_dir / "PGM_ABLATION.md").write_text("Percentage points, mean over protocols and seeds present.\n\n" + "\n".join(lines) + "\n", encoding="utf8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--seq-inputs", type=Path)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--protocols", nargs="+", default=["P4", "P3", "P2", "P1"])
    ap.add_argument("--variants", nargs="+", default=list(PGM_DEFAULT_VARIANTS), choices=list(PGM_DEFAULT_VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[11])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if not args.summarize_only:
        if not (args.config and args.seq_inputs and args.images):
            ap.error("--config, --seq-inputs and --images are required unless --summarize-only is set")
        from mnarm.runners.iccv_same_bank import run_iccv_same_bank

        for seed in args.seeds:
            cfg = load_yaml(args.config)
            cfg.update({"seed": seed, "include_pgm": True, "pgm_variants": {v: PGM_DEFAULT_VARIANTS[v] for v in args.variants},
                        "arms_subset": ["theta0_frozen", "opcm", *args.variants]})
            run_iccv_same_bank(cfg, args.seq_inputs, args.images, args.out / f"seed{seed}", protocols=args.protocols, resume=args.resume, write_suite=False)
    rows = summarise(collect(args.out))
    if not rows:
        raise SystemExit(f"no ICCV_PROTOCOL_RESULTS.json under {args.out}")
    write_tables(rows, args.out)
    print((args.out / "PGM_ABLATION.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
