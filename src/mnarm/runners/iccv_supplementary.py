"""Split-pure aggregation, LaTeX tables, and severity-sweep plots for the 3-piece ICCV supplementary suite."""

from __future__ import annotations

import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from mnarm.core import write_json_atomic
from mnarm.runners.provenance_audit import verify_and_extract_supplementary_zips
from mnarm.runners.iccv_supp_fmt import (
    SUPP_ARMS,
    SWEEP_TRACKS,
    aggregate_within_stream_contrasts,
    audit_group_method_balance,
    cell_val,
    collect_proto_jsons,
    fmt_f,
    fmt_ms,
    matched_group_cells,
    mean_std,
    save_mnar_sweep_figure,
    select_strict_split,
)


def _summarize_piece1(ms_root: Path, out_dir: Path) -> dict[str, Any]:
    seed_dirs = sorted(p for p in ms_root.glob("*/seed_*") if p.is_dir()) if ms_root.is_dir() else []
    if not seed_dirs:
        return {}
    by_seed_all: dict[int, list[Path]] = defaultdict(list)
    for sd in seed_dirs:
        m = re.match(r"seed_(\d+)$", sd.name)
        if m:
            by_seed_all[int(m.group(1))].append(sd)
    if not by_seed_all:
        return {}
    seeds = sorted(by_seed_all)
    seed_groups = [ms_root] if not seeds else []
    del seed_groups
    split_mode = select_strict_split([sd for s in seeds for sd in by_seed_all[s]])
    by_seed: dict[int, dict[tuple[str, str, str], dict[str, Any]]] = {s: {} for s in seeds}
    rejected: list[str] = []
    unverified_1: list[str] = []
    for s in seeds:
        for sd in by_seed_all[s]:
            by_seed[s].update(collect_proto_jsons(sd, split_name=split_mode, expected_seed=s, rejected_out=rejected, unverified_out=unverified_1))

    is_balanced, common_cells, all_cells, unbal_methods = audit_group_method_balance(by_seed, rejected_artifacts=rejected)
    per_seed_counts = {str(s): len(by_seed[s]) for s in seeds}
    warn = ""
    if not is_balanced:
        u_tag = f", unbalanced_methods={unbal_methods[:6]}" if unbal_methods else ""
        warn = (
            f"> [UNBALANCED PARTIAL CHECKPOINT | split={split_mode}] common={len(common_cells)}/{len(all_cells)} cells, "
            f"per_seed_counts={per_seed_counts}{u_tag}; restricted strictly to per-(arm, regime) common matched cells.\n\n"
        )
    exp_note = (
        "> Note: `P1/P2` follow Delayed Completion (`[3,0,3,2]`, Stage-1 UIDs re-observed paired at Stage 2); "
        "`P3/P4` follow Persistent Controlled-Mask MNAR (`[2,2,2,2]`, 1x single-pass fit under class/stage masking). "
        "Coupling `class_order_seed = seed` changes early-class observation counts across seeds; see `within_stream_factorial_contrasts` and fixed-order runs for pure merge/readout separation.\n\n"
    )
    lines = [
        f"# Piece 1: Multi-Seed & Class-Order Permutation ({len(seeds)} seeds: {', '.join(map(str, seeds))}; split={split_mode}, balanced={is_balanced}, n_common={len(common_cells)}/{len(all_cells)})\n",
        warn + exp_note + "| Arm | All P1-P4 Raw | All P1-P4 +NCM | All P1-P4 +cal | **All P1-P4 CSS-CT** | P1/P2 CSS-CT | P3/P4 Raw | P3/P4 +NCM | **P3/P4 CSS-CT** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_rows: list[str] = []
    summary_json: dict[str, Any] = {
        "seeds": seeds,
        "split_mode": split_mode,
        "balanced": is_balanced,
        "unbalanced_methods": unbal_methods,
        "rejected_artifacts": rejected,
        "unverified_artifacts": unverified_1,
        "n_common_cells": len(common_cells),
        "n_union_cells": len(all_cells),
        "per_seed_counts": per_seed_counts,
        "within_stream_factorial_contrasts": aggregate_within_stream_contrasts(by_seed, common_cells),
        "arms": {},
    }
    for arm in SUPP_ARMS:
        def _agg(protos: tuple[str, ...], reg: str) -> tuple[float, float]:
            valid_k = matched_group_cells(by_seed, common_cells, arm, reg, protos)
            if not valid_k:
                return float("nan"), float("nan")
            per_s = [sum(float(cell_val(by_seed[s][k], arm, reg)) for k in valid_k) / float(len(valid_k)) for s in seeds]
            return mean_std(per_s)

        stats = {
            k: _agg(prs, rg)
            for k, prs, rg in (
                ("all_raw", ("P1", "P2", "P3", "P4"), "raw"),
                ("all_ncm", ("P1", "P2", "P3", "P4"), "ncm"),
                ("all_cal", ("P1", "P2", "P3", "P4"), "cal_bias"),
                ("all_css", ("P1", "P2", "P3", "P4"), "zero_mnar"),
                ("p12_raw", ("P1", "P2"), "raw"),
                ("p12_ncm", ("P1", "P2"), "ncm"),
                ("p12_css", ("P1", "P2"), "zero_mnar"),
                ("p34_raw", ("P3", "P4"), "raw"),
                ("p34_ncm", ("P3", "P4"), "ncm"),
                ("p34_css", ("P3", "P4"), "zero_mnar"),
            )
        }
        summary_json["arms"][arm] = {k: {"mean": round(v[0], 3), "std": round(v[1], 3)} for k, v in stats.items() if v[0] == v[0]}
        lines.append(
            f"| `{arm}` | {fmt_ms(*stats['all_raw'])} | {fmt_ms(*stats['all_ncm'])} | {fmt_ms(*stats['all_cal'])} | "
            f"**{fmt_ms(*stats['all_css'])}** | **{fmt_ms(*stats['p12_css'])}** | {fmt_ms(*stats['p34_raw'])} | {fmt_ms(*stats['p34_ncm'])} | **{fmt_ms(*stats['p34_css'])}** |"
        )
        arm_tex = arm.replace("_", "\\_")
        tex_rows.append(
            f"\\texttt{{{arm_tex}}} & {fmt_ms(*stats['all_raw'], True)} & {fmt_ms(*stats['all_ncm'], True)} & "
            f"\\textbf{{{fmt_ms(*stats['all_css'], True)}}} & {fmt_ms(*stats['p34_ncm'], True)} & \\textbf{{{fmt_ms(*stats['p34_css'], True)}}} \\\\"
        )
    md = "\n".join(lines) + "\n"
    assert "$" not in md
    (out_dir / "ICCV_SUPP_PIECE1_MULTISEED.md").write_text(md, encoding="utf8")
    tex = "\n".join(["\\begin{tabular}{lrrrrr}", "\\toprule", "Method & Raw & +NCM & CSS-CT & P3/P4 +NCM & P3/P4 CSS-CT \\\\", "\\midrule", *tex_rows, "\\bottomrule", "\\end{tabular}"]) + "\n"
    (out_dir / "ICCV_SUPP_PIECE1_MULTISEED.tex").write_text(tex, encoding="utf8")
    return summary_json


def _collect_seeded_jsons(
    supp_root: Path,
    split_mode: str,
    rejected_out: list[str] | None = None,
    unverified_out: list[str] | None = None,
) -> dict[tuple[int, str, str, str], dict[str, Any]]:
    seeded: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    ms_root = supp_root / "multiseed"
    if ms_root.is_dir():
        for sd in sorted(p for p in ms_root.glob("*/seed_*") if p.is_dir()):
            m = re.match(r"seed_(\d+)$", sd.name)
            if not m:
                continue
            s_id = int(m.group(1))
            for (ds, bb, pr), d in collect_proto_jsons(sd, split_name=split_mode, expected_seed=s_id, rejected_out=rejected_out, unverified_out=unverified_out).items():
                seeded[(s_id, ds, bb, pr)] = d
    for sub in ("scaling_b32", "scaling_l14", "ood_general"):
        for (ds, bb, pr), d in collect_proto_jsons(supp_root / sub, split_name=split_mode, expected_seed=11, rejected_out=rejected_out, unverified_out=unverified_out).items():
            seeded.setdefault((11, ds, bb, pr), d)
    return seeded


def _summarize_piece2(supp_root: Path, out_dir: Path) -> dict[str, Any]:
    sub_roots = [p for p in [supp_root / "scaling_b32", supp_root / "scaling_l14", supp_root / "ood_general"] if p.is_dir()]
    split_mode = select_strict_split(sub_roots or [supp_root])
    rejected_2: list[str] = []
    unverified_2: list[str] = []
    seeded = _collect_seeded_jsons(supp_root, split_mode=split_mode, rejected_out=rejected_2, unverified_out=unverified_2)
    b32_rows = {k: v for k, v in seeded.items() if k[2] == "clip_b32"}
    b16_rows = {k: v for k, v in seeded.items() if k[2] == "clip_b16"}
    l14_rows = {k: v for k, v in seeded.items() if k[2] == "clip_l14"}
    sig_rows = {k: v for k, v in seeded.items() if k[2] == "siglip_b16"}
    ood_rows = {k: v for k, v in seeded.items() if k[1] == "scienceqa_mm8"}
    if not b32_rows and not l14_rows and not ood_rows and not rejected_2:
        return {}

    lines = [f"# Piece 2: Architecture Diversity & Out-of-Domain (`split={split_mode}`)\n"]
    res_json: dict[str, Any] = {"split_mode": split_mode, "rejected_artifacts": rejected_2, "unverified_artifacts": unverified_2, "scaling_b32": {}, "scaling_l14": {}, "ood_scienceqa": {}}
    if b32_rows or l14_rows:
        by_bb_2a = {
            bb_k: {(s, ds, pr): r for (s, ds, _, pr), r in d.items()}
            for bb_k, d in (("b32", b32_rows), ("b16", b16_rows), ("l14", l14_rows), ("sig", sig_rows))
            if d
        }
        balanced_2a, common_2a, all_2a, unbal_2a = audit_group_method_balance(by_bb_2a, rejected_artifacts=rejected_2)
        res_json["balanced_2a"], res_json["unbalanced_methods_2a"] = balanced_2a, unbal_2a
        lines.append(f"## 2A. Architecture Diversity & Scaling across Strict Matched Cells (n_common={len(common_2a)}/{len(all_2a)}, balanced={balanced_2a}, Paired Macro-F1 %)\n")
        lines.append("| Arm | B/32 Raw / +NCM / **CSS-CT** | B/16 Raw / +NCM / **CSS-CT** | L/14 Raw / +NCM / **CSS-CT** | SigLIP CSS-CT | P3/P4 CSS-CT (B/32 / B/16 / L/14 / Sig) |")
        lines.append("|---|---|---|---|---:|---|")
        for arm in SUPP_ARMS:
            def _m(bb_k: str, prs: tuple[str, ...], rg: str) -> float:
                if bb_k not in by_bb_2a:
                    return float("nan")
                valid_k = matched_group_cells(by_bb_2a, common_2a, arm, rg, prs)
                if not valid_k:
                    return float("nan")
                return sum(float(cell_val(by_bb_2a[bb_k][k], arm, rg)) for k in valid_k) / float(len(valid_k))

            a_r, a_n, a_c, a34 = _m("b32", ("P1", "P2", "P3", "P4"), "raw"), _m("b32", ("P1", "P2", "P3", "P4"), "ncm"), _m("b32", ("P1", "P2", "P3", "P4"), "zero_mnar"), _m("b32", ("P3", "P4"), "zero_mnar")
            b_r, b_n, b_c, b34 = _m("b16", ("P1", "P2", "P3", "P4"), "raw"), _m("b16", ("P1", "P2", "P3", "P4"), "ncm"), _m("b16", ("P1", "P2", "P3", "P4"), "zero_mnar"), _m("b16", ("P3", "P4"), "zero_mnar")
            l_r, l_n, l_c, l34 = _m("l14", ("P1", "P2", "P3", "P4"), "raw"), _m("l14", ("P1", "P2", "P3", "P4"), "ncm"), _m("l14", ("P1", "P2", "P3", "P4"), "zero_mnar"), _m("l14", ("P3", "P4"), "zero_mnar")
            s_c, s34 = _m("sig", ("P1", "P2", "P3", "P4"), "zero_mnar"), _m("sig", ("P3", "P4"), "zero_mnar")
            res_json["scaling_b32"][arm] = {k: (round(v, 4) if v == v else None) for k, v in (("b32_raw", a_r), ("b32_ncm", a_n), ("b32_css", a_c), ("b32_p34_css", a34))}
            res_json["scaling_l14"][arm] = {k: (round(v, 4) if v == v else None) for k, v in (("l14_raw", l_r), ("l14_ncm", l_n), ("l14_css", l_c), ("l14_p34_css", l34))}
            lines.append(
                f"| `{arm}` | {fmt_f(a_r)} / {fmt_f(a_n)} / **{fmt_f(a_c)}** | {fmt_f(b_r)} / {fmt_f(b_n)} / **{fmt_f(b_c)}** | "
                f"{fmt_f(l_r)} / {fmt_f(l_n)} / **{fmt_f(l_c)}** | **{fmt_f(s_c)}** | **{fmt_f(a34)}** / **{fmt_f(b34)}** / **{fmt_f(l34)}** / **{fmt_f(s34)}** |"
            )
    if ood_rows:
        lines.append(f"\n## 2B. Second-Domain In-Domain Continual Evaluation on ScienceQA-MM8 (Repartitioned 8-Topic Subset; `split={split_mode}`, n_cells={len(ood_rows)})\n")
        lines.append("| Arm | All P1-P4 Raw | +GR-CLIP | +NCM | +cal | **CSS-CT** | P3/P4 (+NCM -> **CSS-CT**) | 3-View CSS | P3/P4 ErRec (Raw -> CSS) |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---|")
        for arm in SUPP_ARMS:
            def _mo(prs: tuple[str, ...], rg: str, mt: str = "macro_f1") -> float:
                vs = [cell_val(r, arm, rg, mt) for (_, _, _, pr), r in ood_rows.items() if pr in prs]
                vc = [v for v in vs if v is not None]
                return sum(vc) / float(len(vc)) if vc else float("nan")

            r_all, gr_all, n_all, c_all, z_all = _mo(("P1", "P2", "P3", "P4"), "raw"), _mo(("P1", "P2", "P3", "P4"), "gr_clip"), _mo(("P1", "P2", "P3", "P4"), "ncm"), _mo(("P1", "P2", "P3", "P4"), "cal_bias"), _mo(("P1", "P2", "P3", "P4"), "zero_mnar")
            n34, z34 = _mo(("P3", "P4"), "ncm"), _mo(("P3", "P4"), "zero_mnar")
            v3 = _mo(("P1", "P2", "P3", "P4"), "zero_mnar" if arm != "pal_rls" else "raw", "view3")
            er0, er1 = _mo(("P3", "P4"), "raw", "early_recall"), _mo(("P3", "P4"), "zero_mnar", "early_recall")
            res_json["ood_scienceqa"][arm] = {k: (round(v, 4) if v == v else None) for k, v in (("raw", r_all), ("ncm", n_all), ("css", z_all), ("p34_css", z34))}
            lines.append(f"| `{arm}` | {fmt_f(r_all)} | {fmt_f(gr_all)} | {fmt_f(n_all)} | {fmt_f(c_all)} | **{fmt_f(z_all)}** | {fmt_f(n34)} -> **{fmt_f(z34)}** | {fmt_f(v3)} | {fmt_f(er0)} -> **{fmt_f(er1)}** |")
    md = "\n".join(lines) + "\n"
    assert "$" not in md
    (out_dir / "ICCV_SUPP_PIECE2_SCALING_OOD.md").write_text(md, encoding="utf8")
    tex_p2 = []
    if res_json["scaling_b32"] or res_json["scaling_l14"]:
        tex_p2.extend(["% Piece 2A: CLIP ViT-B/32 & ViT-L/14 Architecture Diversity", "\\begin{tabular}{lrrrrr}", "\\toprule", "Method & B/32 CSS-CT & L/14 Raw & L/14 +NCM & L/14 CSS-CT & P3/P4 (B/32 / L/14) \\\\", "\\midrule"])
        for arm in SUPP_ARMS:
            rb, rl = res_json["scaling_b32"].get(arm, {}), res_json["scaling_l14"].get(arm, {})
            arm_tex = arm.replace("_", "\\_")
            tex_p2.append(f"\\texttt{{{arm_tex}}} & {fmt_f(rb.get('b32_css'))} & {fmt_f(rl.get('l14_raw'))} & {fmt_f(rl.get('l14_ncm'))} & \\textbf{{{fmt_f(rl.get('l14_css'))}}} & {fmt_f(rb.get('b32_p34_css'))} / \\textbf{{{fmt_f(rl.get('l14_p34_css'))}}} \\\\")
        tex_p2.extend(["\\bottomrule", "\\end{tabular}", ""])
    if res_json["ood_scienceqa"]:
        tex_p2.extend(["% Piece 2B: ScienceQA-MM8 Out-of-Domain", "\\begin{tabular}{lrrrr}", "\\toprule", "Method & Raw & +NCM & CSS-CT & P3/P4 CSS-CT \\\\", "\\midrule"])
        for arm, rv in res_json["ood_scienceqa"].items():
            arm_tex = arm.replace("_", "\\_")
            tex_p2.append(f"\\texttt{{{arm_tex}}} & {fmt_f(rv['raw'])} & {fmt_f(rv['ncm'])} & \\textbf{{{fmt_f(rv['css'])}}} & \\textbf{{{fmt_f(rv['p34_css'])}}} \\\\")
        tex_p2.extend(["\\bottomrule", "\\end{tabular}", ""])
    if tex_p2:
        (out_dir / "ICCV_SUPP_PIECE2_SCALING_OOD.tex").write_text("\n".join(tex_p2), encoding="utf8")
    return res_json


def _summarize_piece3(sweep_root: Path, out_dir: Path) -> dict[str, Any]:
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
    split_mode = select_strict_split([rd for r in rates for rd in rate_dirs[r]])
    by_rate: dict[int, dict[tuple[str, str, str], dict[str, Any]]] = {r: {} for r in rates}
    rejected_3: list[str] = []
    unverified_3: list[str] = []
    for r in rates:
        for rd in rate_dirs[r]:
            by_rate[r].update(collect_proto_jsons(rd, split_name=split_mode, expected_rate_pct=r, rejected_out=rejected_3, unverified_out=unverified_3))

    track_pairs = tuple((a, rg) for a, rg, *_ in SWEEP_TRACKS)
    is_balanced, common_p34, all_p34, unbal_p34 = audit_group_method_balance(by_rate, proto_filter=("P3", "P4"), arm_reg_pairs=track_pairs, rejected_artifacts=rejected_3)
    lines = [
        f"# Piece 3: MNAR Missingness Severity Sweep (split={split_mode}, balanced={is_balanced}, n_common_p34={len(common_p34)}/{len(all_p34)})\n",
        "> Schedule- and Exposure-Matched Causal Control (`P3/P4`): class schedule `[2,2,2,2]` and `1x` fit observations per unique UID stay strictly constant across `rho`.\n",
        "| Method / Regime | " + " | ".join(f"{r}%" for r in rates) + " |",
        "|---|" + "|".join("---:" for _ in rates) + "|",
    ]
    series: dict[str, dict[str, list[float]]] = {}
    for arm, reg, lbl, _, _, _ in SWEEP_TRACKS:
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
    for _, _, lbl, _, _, _ in SWEEP_TRACKS:
        vals = " & ".join(fmt_f(v if v == v else None) for v in series[lbl]["f1"])
        lbl_tex = lbl.replace("%", "\\%").replace("_", "\\_")
        rows_tex.append(f"{lbl_tex} & {vals} \\\\")
    tex3 = "\n".join([f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule", f"Method & {hdr_tex} \\\\", "\\midrule", *rows_tex, "\\bottomrule", "\\end{tabular}"]) + "\n"
    (out_dir / "ICCV_SUPP_PIECE3_MNAR_SWEEP.tex").write_text(tex3, encoding="utf8")
    save_mnar_sweep_figure(rates, series, out_dir)
    json_series = {lbl: {k: [round(v, 4) if v == v else None for v in vs] for k, vs in d.items()} for lbl, d in series.items()}
    return {"rates_pct": rates, "split_mode": split_mode, "balanced": is_balanced, "unbalanced_methods": unbal_p34, "rejected_artifacts": rejected_3, "unverified_artifacts": unverified_3, "n_common_p34": len(common_p34), "series": json_series}


def write_supplementary_suite(supp_root: Path) -> Path:
    """Aggregate all 3 supplementary pieces with strict single-split purity."""
    supp_root.mkdir(parents=True, exist_ok=True)
    sync_files = ("ICCV_PROTOCOL_RESULTS.json", "ICCV_PROTOCOL_TEST_RESULTS.json", "ICCV_PROTOCOL_REPORT.md", "ICCV_PROTOCOL_TEST_REPORT.md", "RUN_LOCK.json")
    for bs in ("clip_b16", "siglip_b16"):
        for pr in ("p3", "p4"):
            src_d = supp_root / "multiseed" / "dmd" / "seed_11" / f"{bs}_same_bank" / f"{bs}_{pr}"
            dst_d = supp_root / "mnar_sweep" / "dmd" / "rho_100" / f"{bs}_same_bank" / f"{bs}_{pr}"
            if src_d.is_dir():
                dst_d.mkdir(parents=True, exist_ok=True)
                for fn in sync_files:
                    if (src_d / fn).is_file():
                        if (dst_d / fn).is_file() and (src_d / fn).read_bytes() != (dst_d / fn).read_bytes():
                            raise ValueError(f"Conflicting seed_11 vs rho_100 artifact for {bs}/{pr}/{fn}")
                        if not (dst_d / fn).is_file():
                            shutil.copy2(src_d / fn, dst_d / fn)
    p1 = _summarize_piece1(supp_root / "multiseed", supp_root)
    p2 = _summarize_piece2(supp_root, supp_root)
    p3 = _summarize_piece3(supp_root / "mnar_sweep", supp_root)
    all_unv = sorted({u for p in (p1, p2, p3) for u in p.get("unverified_artifacts", [])})
    payload = {"schema": "mnarm-iccv-supplementary-v4", "unverified_artifacts": all_unv, "piece1_multiseed": p1, "piece2_scaling_ood": p2, "piece3_mnar_sweep": p3}
    write_json_atomic(supp_root / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json", payload)
    sections = ["# ICCV 3-Piece Supplementary Suite Summary (v4 Split-Pure)\n"]
    if all_unv:
        sections.append(f"> Excluded `{len(all_unv)}` unverified artifacts (missing/invalid `RUN_LOCK.json`, `split`, or `provenance`).\n")
    for fn in ("ICCV_SUPP_PIECE1_MULTISEED.md", "ICCV_SUPP_PIECE2_SCALING_OOD.md", "ICCV_SUPP_PIECE3_MNAR_SWEEP.md"):
        fp = supp_root / fn
        if fp.is_file():
            sections.append(fp.read_text(encoding="utf8"))
    master_md = "\n".join(sections)
    assert "$" not in master_md
    out_md = supp_root / "ICCV_SUPPLEMENTARY_MASTER_SUMMARY.md"
    out_md.write_text(master_md, encoding="utf8")
    return out_md


def merge_supplementary_zips(zip_paths: list[Path], out_dir: Path) -> Path:
    """Verify collision-free zip inventories, unpack shard zips, and build unified split-pure reports."""
    verify_and_extract_supplementary_zips(zip_paths, out_dir)
    for stale in ("ICCV_SUPP_PIECE1_MULTISEED.md", "ICCV_SUPP_PIECE2_SCALING_OOD.md", "ICCV_SUPP_PIECE3_MNAR_SWEEP.md"):
        (out_dir / stale).unlink(missing_ok=True)
    return write_supplementary_suite(out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--merge-zips", type=Path, nargs="*", default=None)
    args = ap.parse_args()
    out_md = merge_supplementary_zips(list(args.merge_zips), args.root) if args.merge_zips else write_supplementary_suite(args.root)
    print(f"[SUPPLEMENTARY SUMMARY WRITTEN] {out_md}", flush=True)


if __name__ == "__main__":
    main()
