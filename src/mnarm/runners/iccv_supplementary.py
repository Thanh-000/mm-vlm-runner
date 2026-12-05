"""Split-pure aggregation, LaTeX tables, and severity-sweep plots for the 3-piece ICCV supplementary suite."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from mnarm.core import write_json_atomic
from mnarm.core.determinism import comparison_mismatches
from mnarm.runners.iccv_supp_fmt import (
    OPT_V5_SWEEP_TRACKS,
    SWEEP_TRACKS,
    audit_group_method_balance,
    cell_val,
    collect_proto_jsons,
    fmt_f,
    matched_group_cells,
    protocol_coverage_by_prefix,
    save_mnar_sweep_figure,
    select_strict_split,
)
from mnarm.runners.iccv_supp_piece1 import summarize_piece1 as _summarize_piece1
from mnarm.runners.iccv_supp_piece2 import (
    _collect_seeded_jsons,
    summarize_piece2 as _summarize_piece2,
)
from mnarm.runners.iccv_supp_rebq import summarize_piece4_rebq as _summarize_piece4_rebq
from mnarm.runners.provenance_audit import verify_and_extract_supplementary_zips


def _summarize_piece3(sweep_root: Path, out_dir: Path, *, split_mode: str | None = None) -> dict[str, Any]:
    if not sweep_root.is_dir():
        return {}
    rate_dirs: dict[int, list[Path]] = defaultdict(list)
    for rd in sorted(sweep_root.glob("*/rho_*")):
        m = re.match(r"rho_(\d+)$", rd.name)
        if m:
            rate_dirs[int(m.group(1))].append(rd)
    if not rate_dirs:
        return {}
    rates = sorted(rate_dirs)
    eff_split = split_mode or select_strict_split([rd for r in rates for rd in rate_dirs[r]])
    by_rate: dict[int, dict[tuple[str, str, str], dict[str, Any]]] = {r: {} for r in rates}
    rejected_3: list[str] = []
    unverified_3: list[str] = []
    ledger_3: dict[str, dict[str, Any]] = {}
    for r in rates:
        r_led: dict[str, Any] = {}
        for rd in rate_dirs[r]:
            cells = collect_proto_jsons(rd, split_name=eff_split, expected_rate_pct=r, rejected_out=rejected_3, unverified_out=unverified_3, provenance_ledger_out=r_led)
            for key, record in cells.items():
                if key[0] != rd.parent.name:
                    rejected_3.append(f"{rd}:{key}:dataset_directory_mismatch")
                    continue
                if key in by_rate[r] and by_rate[r][key] != record:
                    raise ValueError(f"Conflicting sweep cell {key} at rho={r} in {rd}")
                by_rate[r][key] = record
        if r_led:
            ledger_3[str(r)] = r_led

    active_tracks = SWEEP_TRACKS + tuple(
        t for t in OPT_V5_SWEEP_TRACKS
        if any(cell_val(rec, t[0], t[1], "macro_f1") is not None for d in by_rate.values() for rec in d.values())
    )
    track_pairs = tuple((a, rg) for a, rg, *_ in active_tracks)
    is_balanced, common_p34, all_p34, unbal_p34 = audit_group_method_balance(
        by_rate, proto_filter=("P3", "P4"), arm_reg_pairs=track_pairs, rejected_artifacts=rejected_3, min_groups=2,
    )
    for key in sorted(common_p34):
        records = [by_rate[r][key] for r in rates]
        fields = comparison_mismatches(records, across_rates=True)
        exposures = {rec["provenance"].get("exposure_schedule_sha256") for rec in records}
        if None in exposures or "" in exposures or len(exposures) != 1:
            fields.append("exposure_schedule_sha256")
        if fields:
            unbal_p34.append(f"unmatched_sweep:{':'.join(key)}:{','.join(fields)}")
            common_p34.remove(key)
            is_balanced = False
    if len(rates) < 2:
        common_p34.clear()
    cov_3 = protocol_coverage_by_prefix(common_p34, expected_protos=("P3", "P4"), all_prefixes={f"{k[-3]}:{k[-2]}" for k in all_p34})
    lines = [
        f"# Piece 3: MNAR Missingness Severity Sweep (split={eff_split}, balanced={is_balanced}, n_common_p34={len(common_p34)}/{len(all_p34)})\n",
        "> Values require matched P3 and P4 at every rate, with the same training recipe, split, class schedule and per-stage fit/calibration UIDs.\n",
        *(["Excluded or incomplete comparisons: " + "; ".join(unbal_p34) + "\n"] if unbal_p34 else []),
        "| Method / Regime | " + " | ".join(f"{r}%" for r in rates) + " |",
        "|---|" + "|".join("---:" for _ in rates) + "|",
    ]
    series: dict[str, dict[str, list[float]]] = {}
    for arm, reg, lbl, _, _, _ in active_tracks:
        valid_f1 = matched_group_cells(by_rate, common_p34, arm, reg, ("P3", "P4"), "macro_f1")
        valid_er = matched_group_cells(by_rate, common_p34, arm, reg, ("P3", "P4"), "early_recall")
        f1s = [
            sum(float(cell_val(by_rate[r][k], arm, reg, "macro_f1")) for k in valid_f1) / float(len(valid_f1)) if valid_f1 else float("nan")
            for r in rates
        ]
        ers = [
            sum(float(cell_val(by_rate[r][k], arm, reg, "early_recall")) for k in valid_er) / float(len(valid_er)) if valid_er else float("nan")
            for r in rates
        ]
        series[lbl] = {"f1": f1s, "early_recall": ers}
        lines.append(f"| {lbl} | " + " | ".join(fmt_f(v if v == v else None) for v in f1s) + " |")
    md = "\n".join(lines) + "\n"
    assert "$" not in md
    (out_dir / "ICCV_SUPP_PIECE3_MNAR_SWEEP.md").write_text(md, encoding="utf8")
    col_spec = "l" + "r" * len(rates)
    pct_sym = "\\%"
    hdr_tex = " & ".join(f"{r}{pct_sym}" for r in rates)
    rows_tex = []
    for _, _, lbl, _, _, _ in active_tracks:
        vals = " & ".join(fmt_f(v if v == v else None) for v in series[lbl]["f1"])
        lbl_tex = lbl.replace("%", "\\%").replace("_", "\\_")
        rows_tex.append(f"{lbl_tex} & {vals} \\\\")
    tex3 = "\n".join([f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule", f"Method & {hdr_tex} \\\\", "\\midrule", *rows_tex, "\\bottomrule", "\\end{tabular}"]) + "\n"
    (out_dir / "ICCV_SUPP_PIECE3_MNAR_SWEEP.tex").write_text(tex3, encoding="utf8")
    if active_tracks == SWEEP_TRACKS:
        save_mnar_sweep_figure(rates, series, out_dir)
    else:
        save_mnar_sweep_figure(rates, series, out_dir, tracks=active_tracks)
    json_series = {lbl: {k: [round(v, 4) if v == v else None for v in vs] for k, vs in d.items()} for lbl, d in series.items()}
    return {
        "rates_pct": rates, "split_mode": eff_split, "balanced": is_balanced,
        "protocol_coverage": cov_3, "unbalanced_methods": unbal_p34,
        "rejected_artifacts": rejected_3, "unverified_artifacts": unverified_3,
        "cell_provenance_ledger": ledger_3, "n_common_p34": len(common_p34), "series": json_series,
    }


def _collect_suite_split_groups(supp_root: Path) -> list[Path]:
    groups: list[Path] = []
    for sub in ("multiseed", "fixed_order_stability", "multiseed_fixed_order"):
        root_s = supp_root / sub
        if root_s.is_dir():
            groups.extend(sorted(p for p in root_s.glob("*/seed_*") if p.is_dir()))
    for sub in ("scaling_b32", "scaling_l14", "ood_general"):
        if (supp_root / sub).is_dir():
            groups.append(supp_root / sub)
    sw_root = supp_root / "mnar_sweep"
    if sw_root.is_dir():
        groups.extend(sorted(p for p in sw_root.glob("*/rho_*") if p.is_dir()))
    return groups or [supp_root]


def write_supplementary_suite(supp_root: Path, *, split_mode: str | None = None) -> Path:
    """Aggregate all 3 supplementary pieces + Piece 1B fixed-order stability under one unified single-split mode."""
    supp_root.mkdir(parents=True, exist_ok=True)
    sync_files = (
        "ICCV_PROTOCOL_RESULTS.json",
        "ICCV_PROTOCOL_TEST_RESULTS.json",
        "ICCV_PROTOCOL_REPORT.md",
        "ICCV_PROTOCOL_TEST_REPORT.md",
        "UID_PREDICTIONS_dev.json",
        "UID_PREDICTIONS_test.json",
        "RUN_LOCK.json",
    )
    if (supp_root / "mnar_sweep" / "dmd").is_dir():
        mirror_specs = [
            ("clip_b16_same_bank", "clip_b16", sync_files),
            ("siglip_b16_same_bank", "siglip_b16", sync_files),
            ("vilt_b32_rebq_native", "vilt_b32_rebq", ("ICCV_REBQ_RESULTS.json", "ICCV_REBQ_TEST_RESULTS.json", "UID_PREDICTIONS_dev.json", "UID_PREDICTIONS_test.json", "RUN_LOCK.json")),
        ]
        for sub_dir, bs, fnames in mirror_specs:
            for pr in ("p3", "p4"):
                src_d = supp_root / "multiseed" / "dmd" / "seed_11" / sub_dir / f"{bs}_{pr}"
                dst_d = supp_root / "mnar_sweep" / "dmd" / "rho_100" / sub_dir / f"{bs}_{pr}"
                lk_p = src_d / "RUN_LOCK.json"
                if not (src_d.is_dir() and lk_p.is_file()):
                    continue
                try:
                    if json.loads(lk_p.read_text(encoding="utf8")).get("status") != "completed":
                        continue
                except Exception:
                    continue
                dst_d.mkdir(parents=True, exist_ok=True)
                for fn in fnames:
                    src_f, dst_f = src_d / fn, dst_d / fn
                    if not src_f.is_file():
                        continue
                    src_b = src_f.read_bytes()
                    if dst_f.is_file() and dst_f.read_bytes() == src_b:
                        continue
                    tmp_f = dst_f.with_suffix(dst_f.suffix + ".tmp")
                    tmp_f.write_bytes(src_b)
                    os.replace(tmp_f, dst_f)

    unified_split = split_mode or select_strict_split(_collect_suite_split_groups(supp_root))
    p1 = _summarize_piece1(supp_root / "multiseed", supp_root, split_mode=unified_split)
    p1_fixed = _summarize_piece1(
        supp_root / "fixed_order_stability",
        supp_root,
        out_stem="ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY",
        title_prefix="Piece 1B: Fixed Class-Order Stability (class_order_seed=11)",
        expected_class_order_seed=11,
        fallback_alt_root=supp_root / "multiseed_fixed_order",
        split_mode=unified_split,
    )
    p2 = _summarize_piece2(supp_root, supp_root, split_mode=unified_split)
    p3 = _summarize_piece3(supp_root / "mnar_sweep", supp_root, split_mode=unified_split)
    p4_rebq = _summarize_piece4_rebq(supp_root, supp_root, split_mode=unified_split)
    all_unv = sorted({u for p in (p1, p1_fixed, p2, p3, p4_rebq) for u in p.get("unverified_artifacts", [])})
    payload = {
        "schema": "mnarm-iccv-supplementary-v4",
        "split_mode": unified_split,
        "unverified_artifacts": all_unv,
        "piece1_multiseed": p1,
        "piece1b_fixed_order_stability": p1_fixed,
        "piece2_scaling_ood": p2,
        "piece3_mnar_sweep": p3,
        **({"piece4_rebq_native": p4_rebq} if p4_rebq else {}),
    }
    write_json_atomic(supp_root / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json", payload)
    sections = [f"# ICCV 3-Piece Supplementary Suite Summary (v4 Split-Pure | `split={unified_split}`)\n"]
    if all_unv:
        sections.append(f"> Excluded `{len(all_unv)}` unverified artifacts (missing/invalid `RUN_LOCK.json`, `split`, or `provenance`).\n")
    for piece, stem in (
        (p1, "ICCV_SUPP_PIECE1_MULTISEED"),
        (p1_fixed, "ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY"),
        (p2, "ICCV_SUPP_PIECE2_SCALING_OOD"),
        (p3, "ICCV_SUPP_PIECE3_MNAR_SWEEP"),
        (p4_rebq, "ICCV_SUPP_PIECE4_REBQ_NATIVE"),
    ):
        fp = supp_root / f"{stem}.md"
        if piece:
            sections.append(fp.read_text(encoding="utf8"))
        else:
            fp.unlink(missing_ok=True)
            fp.with_suffix(".tex").unlink(missing_ok=True)
    if not p3:
        for ext in ("pdf", "png"):
            (supp_root / "figures" / f"fig_mnar_severity_sweep.{ext}").unlink(missing_ok=True)
    master_md = "\n".join(sections)
    assert "$" not in master_md
    out_md = supp_root / "ICCV_SUPPLEMENTARY_MASTER_SUMMARY.md"
    out_md.write_text(master_md, encoding="utf8")
    return out_md


def merge_supplementary_zips(zip_paths: list[Path], out_dir: Path, *, split_mode: str | None = None) -> Path:
    """Verify collision-free zip inventories, unpack shard zips, and build unified split-pure reports."""
    verify_and_extract_supplementary_zips(zip_paths, out_dir)
    return write_supplementary_suite(out_dir, split_mode=split_mode)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zips", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=("dev", "test"), default=None)
    args = ap.parse_args()
    out_md = merge_supplementary_zips(args.zips, args.out, split_mode=args.split) if args.zips else write_supplementary_suite(args.out, split_mode=args.split)
    print(f"[ICCV SUPPLEMENTARY MASTER WRITTEN] {out_md}", flush=True)


if __name__ == "__main__":
    main()
