"""Split-pure aggregation, LaTeX tables, and severity-sweep plots for the 3-piece ICCV supplementary suite."""

from __future__ import annotations

import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from mnarm.core import write_json_atomic
from mnarm.core.determinism import comparison_mismatches
from mnarm.runners.provenance_audit import verify_and_extract_supplementary_zips
from mnarm.runners.iccv_supp_fmt import (
    SWEEP_TRACKS,
    audit_group_method_balance,
    cell_val,
    collect_proto_jsons,
    fmt_f,
    matched_group_cells,
    protocol_coverage_by_prefix,
    resolve_eval_arms,
    save_mnar_sweep_figure,
    select_strict_split,
)
from mnarm.runners.iccv_supp_piece1 import summarize_piece1 as _summarize_piece1


def _collect_seeded_jsons(
    supp_root: Path,
    split_mode: str,
    rejected_out: list[str] | None = None,
    unverified_out: list[str] | None = None,
    provenance_ledger_out: dict[str, dict[str, Any]] | None = None,
) -> dict[tuple[int, str, str, str], dict[str, Any]]:
    seeded: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    ms_root = supp_root / "multiseed"
    if ms_root.is_dir():
        for sd in sorted(p for p in ms_root.glob("*/seed_*") if p.is_dir()):
            m = re.match(r"seed_(\d+)$", sd.name)
            if not m:
                continue
            s_id = int(m.group(1))
            s_led: dict[str, Any] = {}
            for (ds, bb, pr), d in collect_proto_jsons(sd, split_name=split_mode, expected_seed=s_id, rejected_out=rejected_out, unverified_out=unverified_out, provenance_ledger_out=s_led).items():
                seeded[(s_id, ds, bb, pr)] = d
            if provenance_ledger_out is not None and s_led:
                provenance_ledger_out.setdefault(f"multiseed:seed_{s_id}", {}).update(s_led)
    for sub in ("scaling_b32", "scaling_l14", "ood_general"):
        sub_led: dict[str, Any] = {}
        for (ds, bb, pr), d in collect_proto_jsons(supp_root / sub, split_name=split_mode, expected_seed=11, rejected_out=rejected_out, unverified_out=unverified_out, provenance_ledger_out=sub_led).items():
            key = (11, ds, bb, pr)
            if key in seeded and seeded[key] != d:
                raise ValueError(f"Conflicting protocol results for {key} in {sub} and an earlier source")
            seeded[key] = d
        if provenance_ledger_out is not None and sub_led:
            provenance_ledger_out[sub] = sub_led
    return seeded


def _summarize_piece2(supp_root: Path, out_dir: Path) -> dict[str, Any]:
    sub_roots = [p for p in [supp_root / "scaling_b32", supp_root / "scaling_l14", supp_root / "ood_general"] if p.is_dir()]
    split_mode = select_strict_split(sub_roots or [supp_root])
    rejected_2: list[str] = []
    unverified_2: list[str] = []
    ledger_2: dict[str, dict[str, Any]] = {}
    seeded = _collect_seeded_jsons(supp_root, split_mode=split_mode, rejected_out=rejected_2, unverified_out=unverified_2, provenance_ledger_out=ledger_2)
    b32_rows = {k: v for k, v in seeded.items() if k[2] == "clip_b32"}
    b16_rows = {k: v for k, v in seeded.items() if k[2] == "clip_b16"}
    l14_rows = {k: v for k, v in seeded.items() if k[2] == "clip_l14"}
    sig_rows = {k: v for k, v in seeded.items() if k[2] == "siglip_b16"}
    ood_rows = {k: v for k, v in seeded.items() if k[1] == "scienceqa_mm8"}
    if not b32_rows and not l14_rows and not ood_rows and not rejected_2:
        return {}

    eval_arms_2 = resolve_eval_arms(list(seeded.values()))
    cov_2 = protocol_coverage_by_prefix({(f"{ds}:seed_{s}", bb, pr): r for (s, ds, bb, pr), r in seeded.items()})
    lines = [f"# Piece 2: Architecture Diversity & Out-of-Domain (`split={split_mode}`)\n"]
    res_json: dict[str, Any] = {
        "split_mode": split_mode, "protocol_coverage": cov_2, "rejected_artifacts": rejected_2,
        "unverified_artifacts": unverified_2, "cell_provenance_ledger": ledger_2,
        "scaling_b32": {}, "scaling_l14": {}, "ood_scienceqa": {}, "ood_scienceqa_by_stream": {},
    }
    if b32_rows or l14_rows:
        by_bb_2a = {
            bb_k: {(s, ds, pr): r for (s, ds, _, pr), r in d.items()}
            for bb_k, d in (("b32", b32_rows), ("b16", b16_rows), ("l14", l14_rows), ("sig", sig_rows))
            if d
        }
        balanced_2a, common_2a, all_2a, unbal_2a = audit_group_method_balance(by_bb_2a, comparison_axis="backbone", arms=eval_arms_2, min_groups=2, rejected_artifacts=rejected_2)
        res_json["balanced_2a"], res_json["unbalanced_methods_2a"] = balanced_2a, unbal_2a
        lines.append(f"## 2A. Architecture Diversity & Scaling across Strict Matched Cells (n_common={len(common_2a)}/{len(all_2a)}, balanced={balanced_2a}, Paired Macro-F1 %)\n")
        lines.append("| Arm | B/32 Raw / +NCM / **CSS-CT** | B/16 Raw / +NCM / **CSS-CT** | L/14 Raw / +NCM / **CSS-CT** | SigLIP CSS-CT | P3/P4 CSS-CT (B/32 / B/16 / L/14 / Sig) |")
        lines.append("|---|---|---|---|---:|---|")
        for arm in eval_arms_2:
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
        ood_by_sb: dict[tuple[int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
        for (s_id, _, bb_k, pr), r in ood_rows.items():
            ood_by_sb[(s_id, bb_k)][pr] = r
        by_sb_grp = {f"seed_{s_i}:{bb_k}": {("scienceqa_mm8", bb_k, pr): r for pr, r in pm.items()} for (s_i, bb_k), pm in sorted(ood_by_sb.items())}
        bal_2b, common_2b, _, unbal_2b = audit_group_method_balance(by_sb_grp, comparison_axis="coupled_seed", arms=eval_arms_2, min_groups=1, rejected_artifacts=rejected_2)
        res_json["balanced_2b"], res_json["unbalanced_methods_2b"] = bal_2b, unbal_2b
        unique_bbs_2b = sorted({bb_k for _, bb_k in ood_by_sb})
        lines.append(f"\n## 2B. Second-Domain In-Domain Continual Evaluation on ScienceQA-MM8 (Repartitioned 8-Topic Subset; `split={split_mode}`, n_cells={len(ood_rows)}, backbones={unique_bbs_2b}, balanced_2b={bal_2b})\n")
        lines.append("| Arm | All P1-P4 Raw | +GR-CLIP | +NCM | +cal | **CSS-CT** | P3/P4 (+NCM -> **CSS-CT**) | 3-View CSS | P3/P4 ErRec (Raw -> CSS) |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---|")

        def _stream_mo(pmap: dict[str, dict[str, Any]], arm_n: str, prs: tuple[str, ...], rg: str, mt: str = "macro_f1") -> float:
            recs = [(pr, pmap[pr], cell_val(pmap[pr], arm_n, rg, mt)) for pr in prs if pr in pmap and cell_val(pmap[pr], arm_n, rg, mt) is not None]
            if len(recs) != len(prs):
                return float("nan")
            if comparison_mismatches(r for _, r, _ in recs):
                return float("nan")
            rids = [(r.get("provenance") or {}).get("run_id") for _, r, _ in recs if (r.get("provenance") or {}).get("run_id")]
            shas = [(r.get("provenance") or {}).get("stage_contract_sha256") for _, r, _ in recs if (r.get("provenance") or {}).get("stage_contract_sha256")]
            if (rids and len(set(rids)) != len(prs)) or (shas and len(set(shas)) != len(prs)):
                return float("nan")
            return sum(float(v) for _, _, v in recs) / float(len(prs))

        for arm in eval_arms_2:
            for (s_id, bb_k), pmap in sorted(ood_by_sb.items()):
                sr, sn, sz, sz34 = _stream_mo(pmap, arm, ("P1", "P2", "P3", "P4"), "raw"), _stream_mo(pmap, arm, ("P1", "P2", "P3", "P4"), "ncm"), _stream_mo(pmap, arm, ("P1", "P2", "P3", "P4"), "zero_mnar"), _stream_mo(pmap, arm, ("P3", "P4"), "zero_mnar")
                res_json["ood_scienceqa_by_stream"].setdefault(f"seed_{s_id}:{bb_k}", {})[arm] = {
                    k: (round(v, 4) if v == v else None) for k, v in (("raw", sr), ("ncm", sn), ("css", sz), ("p34_css", sz34))
                }

            def _mo(prs: tuple[str, ...], rg: str, mt: str = "macro_f1") -> float:
                if len(unique_bbs_2b) != 1 or any(("scienceqa_mm8", unique_bbs_2b[0], pr) not in common_2b for pr in prs):
                    return float("nan")
                sv = [_stream_mo(pmap, arm, prs, rg, mt) for pmap in ood_by_sb.values()]
                return (sum(sv) / float(len(sv))) if (sv and all(v == v for v in sv)) else float("nan")

            r_all, gr_all, n_all, c_all, z_all = _mo(("P1", "P2", "P3", "P4"), "raw"), _mo(("P1", "P2", "P3", "P4"), "gr_clip"), _mo(("P1", "P2", "P3", "P4"), "ncm"), _mo(("P1", "P2", "P3", "P4"), "cal_bias"), _mo(("P1", "P2", "P3", "P4"), "zero_mnar")
            n34, z34 = _mo(("P3", "P4"), "ncm"), _mo(("P3", "P4"), "zero_mnar")
            v3 = _mo(("P1", "P2", "P3", "P4"), "zero_mnar", "view3")
            er0, er1 = _mo(("P3", "P4"), "raw", "early_recall"), _mo(("P3", "P4"), "zero_mnar", "early_recall")
            res_json["ood_scienceqa"][arm] = {k: (round(v, 4) if v == v else None) for k, v in (("raw", r_all), ("ncm", n_all), ("css", z_all), ("p34_css", z34))}
            lines.append(f"| `{arm}` | {fmt_f(r_all)} | {fmt_f(gr_all)} | {fmt_f(n_all)} | {fmt_f(c_all)} | **{fmt_f(z_all)}** | {fmt_f(n34)} -> **{fmt_f(z34)}** | {fmt_f(v3)} | {fmt_f(er0)} -> **{fmt_f(er1)}** |")
    md = "\n".join(lines) + "\n"
    assert "$" not in md
    (out_dir / "ICCV_SUPP_PIECE2_SCALING_OOD.md").write_text(md, encoding="utf8")
    tex_p2 = []
    if res_json["scaling_b32"] or res_json["scaling_l14"]:
        tex_p2.extend(["% Piece 2A: CLIP ViT-B/32 & ViT-L/14 Architecture Diversity", "\\begin{tabular}{lrrrrr}", "\\toprule", "Method & B/32 CSS-CT & L/14 Raw & L/14 +NCM & L/14 CSS-CT & P3/P4 (B/32 / L/14) \\\\", "\\midrule"])
        for arm in eval_arms_2:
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
    else:
        (out_dir / "ICCV_SUPP_PIECE2_SCALING_OOD.tex").unlink(missing_ok=True)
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
    ledger_3: dict[str, dict[str, Any]] = {}
    for r in rates:
        r_led: dict[str, Any] = {}
        for rd in rate_dirs[r]:
            cells = collect_proto_jsons(rd, split_name=split_mode, expected_rate_pct=r, rejected_out=rejected_3, unverified_out=unverified_3, provenance_ledger_out=r_led)
            for key, record in cells.items():
                if key[0] != rd.parent.name:
                    rejected_3.append(f"{rd}:{key}:dataset_directory_mismatch")
                    continue
                by_rate[r][key] = record
        if r_led:
            ledger_3[str(r)] = r_led

    track_pairs = tuple((a, rg) for a, rg, *_ in SWEEP_TRACKS)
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
        f"# Piece 3: MNAR Missingness Severity Sweep (split={split_mode}, balanced={is_balanced}, n_common_p34={len(common_p34)}/{len(all_p34)})\n",
        "> Values require matched P3 and P4 at every rate, with the same training recipe, split, class schedule and per-stage fit/calibration UIDs.\n",
        *(["Excluded or incomplete comparisons: " + "; ".join(unbal_p34) + "\n"] if unbal_p34 else []),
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
    return {
        "rates_pct": rates, "split_mode": split_mode, "balanced": is_balanced,
        "protocol_coverage": cov_3, "unbalanced_methods": unbal_p34,
        "rejected_artifacts": rejected_3, "unverified_artifacts": unverified_3,
        "cell_provenance_ledger": ledger_3, "n_common_p34": len(common_p34), "series": json_series,
    }


def write_supplementary_suite(supp_root: Path) -> Path:
    """Aggregate all 3 supplementary pieces + Piece 1B fixed-order stability with strict single-split purity."""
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
    p1_fixed = _summarize_piece1(
        supp_root / "fixed_order_stability",
        supp_root,
        out_stem="ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY",
        title_prefix="Piece 1B: Fixed Class-Order Stability (class_order_seed=11)",
        expected_class_order_seed=11,
        fallback_alt_root=supp_root / "multiseed_fixed_order",
    )
    p2 = _summarize_piece2(supp_root, supp_root)
    p3 = _summarize_piece3(supp_root / "mnar_sweep", supp_root)
    all_unv = sorted({u for p in (p1, p1_fixed, p2, p3) for u in p.get("unverified_artifacts", [])})
    payload = {
        "schema": "mnarm-iccv-supplementary-v4",
        "unverified_artifacts": all_unv,
        "piece1_multiseed": p1,
        "piece1b_fixed_order_stability": p1_fixed,
        "piece2_scaling_ood": p2,
        "piece3_mnar_sweep": p3,
    }
    write_json_atomic(supp_root / "ICCV_SUPPLEMENTARY_MASTER_RESULTS.json", payload)
    sections = ["# ICCV 3-Piece Supplementary Suite Summary (v4 Split-Pure)\n"]
    if all_unv:
        sections.append(f"> Excluded `{len(all_unv)}` unverified artifacts (missing/invalid `RUN_LOCK.json`, `split`, or `provenance`).\n")
    for piece, stem in (
        (p1, "ICCV_SUPP_PIECE1_MULTISEED"),
        (p1_fixed, "ICCV_SUPP_PIECE1B_FIXED_ORDER_STABILITY"),
        (p2, "ICCV_SUPP_PIECE2_SCALING_OOD"),
        (p3, "ICCV_SUPP_PIECE3_MNAR_SWEEP"),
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


def merge_supplementary_zips(zip_paths: list[Path], out_dir: Path) -> Path:
    """Verify collision-free zip inventories, unpack shard zips, and build unified split-pure reports."""
    verify_and_extract_supplementary_zips(zip_paths, out_dir)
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
