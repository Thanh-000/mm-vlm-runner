"""Piece 1 / Piece 1B multi-seed and fixed-order stability summarization for ICCV supplementary suite."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from mnarm.runners.iccv_contrasts import summarize_per_dataset_backbone
from mnarm.runners.iccv_supp_fmt import (
    aggregate_within_stream_contrasts,
    audit_group_method_balance,
    cell_val,
    collect_proto_jsons,
    fmt_ms,
    matched_group_cells,
    mean_std,
    protocol_coverage_by_prefix,
    resolve_eval_arms,
    select_strict_split,
)


def summarize_piece1(
    ms_root: Path,
    out_dir: Path,
    *,
    out_stem: str = "ICCV_SUPP_PIECE1_MULTISEED",
    title_prefix: str = "Piece 1: Multi-Seed & Class-Order Permutation",
    expected_class_order_seed: int | None = None,
    fallback_alt_root: Path | None = None,
    split_mode: str | None = None,
) -> dict[str, Any]:
    active_root = ms_root if (ms_root.is_dir() and any(ms_root.glob("*/seed_*"))) else (
        fallback_alt_root if (fallback_alt_root is not None and fallback_alt_root.is_dir()) else ms_root
    )
    seed_dirs = sorted(p for p in active_root.glob("*/seed_*") if p.is_dir()) if active_root.is_dir() else []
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
    eff_split = split_mode or select_strict_split([sd for s in seeds for sd in by_seed_all[s]])
    by_seed: dict[int, dict[tuple[str, str, str], dict[str, Any]]] = {s: {} for s in seeds}
    rejected: list[str] = []
    unverified_1: list[str] = []
    ledger_1: dict[str, dict[str, Any]] = {}
    for s in seeds:
        s_ledger: dict[str, Any] = {}
        for sd in by_seed_all[s]:
            collected = collect_proto_jsons(
                sd,
                split_name=eff_split,
                expected_seed=s,
                expected_class_order_seed=s if expected_class_order_seed is None else expected_class_order_seed,
                rejected_out=rejected,
                unverified_out=unverified_1,
                provenance_ledger_out=s_ledger,
            )
            for ck, cv in collected.items():
                if ck in by_seed[s] and by_seed[s][ck] != cv:
                    raise ValueError(f"Conflicting duplicate Piece-1 cell {ck} for seed {s} in {sd}")
                by_seed[s][ck] = cv
        if s_ledger:
            ledger_1[str(s)] = s_ledger

    eval_arms = resolve_eval_arms([r for d in by_seed.values() for r in d.values()])
    is_balanced, common_cells, all_cells, unbal_methods = audit_group_method_balance(
        by_seed, arms=eval_arms, min_groups=2, rejected_artifacts=rejected,
        comparison_axis="coupled_seed" if expected_class_order_seed is None else "fixed_order_seed",
    )
    all_pfxs = {f"{k[-3]}:{k[-2]}" for k in all_cells}
    coverage = protocol_coverage_by_prefix(common_cells, all_prefixes=all_pfxs)
    union_cov = protocol_coverage_by_prefix(all_cells)
    is_complete_4 = bool(coverage) and all(v.startswith("4/4 ") for v in coverage.values())
    std_estimated = len(seeds) >= 2 and any(
        bool(matched_group_cells(by_seed, common_cells, arm, regime, prs))
        for arm in eval_arms
        for regime in ("raw", "ncm", "cal_bias", "zero_mnar")
        for prs in (("P1", "P2", "P3", "P4"), ("P1", "P2"), ("P3", "P4"))
    )
    std_status = "estimated" if std_estimated else ("unestimated_single_seed" if len(seeds) == 1 else "no_matched_scores")
    per_seed_counts = {str(s): len(by_seed[s]) for s in seeds}
    warn = ""
    if not is_balanced or not std_estimated:
        u_tag = f", unbalanced_methods={unbal_methods[:6]}" if unbal_methods else ""
        cov_tag = f", coverage={coverage}" if coverage else ""
        std_tag = "" if std_estimated else ", std=chưa ước lượng (n=1)"
        if len(seeds) >= 2 and not std_estimated:
            std_tag = ", std unavailable: no matched scores"
        warn = (
            f"> [UNBALANCED PARTIAL CHECKPOINT | split={eff_split}] common={len(common_cells)}/{len(all_cells)} cells, "
            f"per_seed_counts={per_seed_counts}{cov_tag}{u_tag}{std_tag}; restricted strictly to per-(arm, regime) common matched complete-protocol cells.\n\n"
        )
    exp_note = (
        "> Note: `P1/P2` follow Delayed Completion (Stage-1 UIDs re-observed paired at Stage 2); "
        "`P3/P4` follow Persistent Controlled-Mask MNAR (single-pass fit under class/stage masking). "
        "Coupling `class_order_seed = seed` changes early-class observation counts across seeds; see `within_stream_factorial_contrasts_by_regime` and `per_dataset_backbone` for stratified separation.\n\n"
    )
    cov_line = f"> Protocol Coverage: {', '.join(f'`{k}={v}`' for k, v in coverage.items()) or 'none'}\n\n"
    lines = [
        f"# {title_prefix} ({len(seeds)} seeds: {', '.join(map(str, seeds))}; split={eff_split}, balanced={is_balanced}, n_common={len(common_cells)}/{len(all_cells)})\n",
        warn + cov_line + exp_note + "| Arm | All P1-P4 Raw | All P1-P4 +NCM | All P1-P4 +cal | **All P1-P4 CSS-CT** | P1/P2 CSS-CT | P3/P4 Raw | P3/P4 +NCM | **P3/P4 CSS-CT** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_rows: list[str] = []
    contrasts_all = aggregate_within_stream_contrasts(by_seed, common_cells, required_protos=("P1", "P2", "P3", "P4"), require_complete_protos=True)
    contrasts_by_reg = {
        "p1_p2": aggregate_within_stream_contrasts(by_seed, common_cells, required_protos=("P1", "P2"), require_complete_protos=True),
        "p3_p4": aggregate_within_stream_contrasts(by_seed, common_cells, required_protos=("P3", "P4"), require_complete_protos=True),
    }
    per_ds_bb = summarize_per_dataset_backbone(by_seed, common_cells, eval_arms)
    summary_json: dict[str, Any] = {
        "seeds": seeds,
        "split_mode": eff_split,
        "balanced": is_balanced,
        "std_estimated": std_estimated,
        "std_status": std_status,
        "protocol_coverage": coverage,
        "union_protocol_coverage": union_cov,
        "is_complete_4_protocols": is_complete_4,
        "method_coverage": {},
        "unbalanced_methods": unbal_methods,
        "rejected_artifacts": rejected,
        "unverified_artifacts": unverified_1,
        "cell_provenance_ledger": ledger_1,
        "n_common_cells": len(common_cells),
        "n_union_cells": len(all_cells),
        "per_seed_counts": per_seed_counts,
        "within_stream_factorial_contrasts": contrasts_all,
        "within_stream_factorial_contrasts_by_regime": contrasts_by_reg,
        "per_dataset_backbone": per_ds_bb,
        "arms": {},
    }
    for arm in eval_arms:
        def _agg(protos: tuple[str, ...], reg: str) -> tuple[float, float | None]:
            valid_k = matched_group_cells(by_seed, common_cells, arm, reg, protos)
            if not valid_k:
                return float("nan"), None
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
        arm_d: dict[str, Any] = {
            k: {"mean": round(v[0], 3), "std": (round(v[1], 3) if v[1] is not None else None)}
            for k, v in stats.items() if v[0] == v[0]
        }
        per_pr = {
            pr: {
                rg: {"mean": round(mv[0], 3), "std": (round(mv[1], 3) if mv[1] is not None else None)}
                for rg, mv in ((rk, _agg((pr,), rk)) for rk in ("raw", "ncm", "cal_bias", "zero_mnar"))
                if mv[0] == mv[0]
            }
            for pr in ("P1", "P2", "P3", "P4")
        }
        per_pr = {pr: pv for pr, pv in per_pr.items() if pv}
        if per_pr:
            arm_d["per_protocol"] = per_pr
        summary_json["method_coverage"][arm] = {
            rg_k: protocol_coverage_by_prefix(
                set(matched_group_cells(by_seed, common_cells, arm, rg_k, ("P1", "P2", "P3", "P4"), require_complete_protos=False)),
                all_prefixes=all_pfxs,
            )
            for rg_k in ("raw", "ncm", "cal_bias", "zero_mnar")
        }
        summary_json["arms"][arm] = arm_d
        lines.append(
            f"| `{arm}` | {fmt_ms(*stats['all_raw'])} | {fmt_ms(*stats['all_ncm'])} | {fmt_ms(*stats['all_cal'])} | "
            f"**{fmt_ms(*stats['all_css'])}** | **{fmt_ms(*stats['p12_css'])}** | {fmt_ms(*stats['p34_raw'])} | {fmt_ms(*stats['p34_ncm'])} | **{fmt_ms(*stats['p34_css'])}** |"
        )
        arm_tex = arm.replace("_", "\\_")
        tex_rows.append(
            f"\\texttt{{{arm_tex}}} & {fmt_ms(*stats['all_raw'], True)} & {fmt_ms(*stats['all_ncm'], True)} & "
            f"\\textbf{{{fmt_ms(*stats['all_css'], True)}}} & {fmt_ms(*stats['p34_ncm'], True)} & \\textbf{{{fmt_ms(*stats['p34_css'], True)}}} \\\\"
        )
    if per_ds_bb:
        lines.extend(["\n## Per-(Dataset, Backbone) Seed Stability (Mean, Sample Std & 95% t-CI)\n", "| Dataset:Backbone | Arm | P1/P2 CSS-CT | P3/P4 +NCM | **P3/P4 CSS-CT** | All P1-P4 CSS-CT (95% t-CI) |", "|---|---|---:|---:|---:|---|"])
        def _fc(d_ci: dict[str, Any] | None) -> str:
            if not d_ci or d_ci.get("mean") is None:
                return "--"
            if d_ci.get("std") is None:
                return f"{d_ci['mean']:.2f} ± --"
            return f"{d_ci['mean']:.2f} ± {d_ci['std']:.2f} [{d_ci['ci95_low']:.2f}, {d_ci['ci95_high']:.2f}]"
        for pfx_k, amap in sorted(per_ds_bb.items()):
            for arm_k in ("tsvm", "mean", "theta0_frozen"):
                if arm_k not in amap:
                    continue
                ae = amap[arm_k]
                lines.append(f"| `{pfx_k}` | `{arm_k}` | {_fc(ae.get('p12_css'))} | {_fc(ae.get('p34_ncm'))} | **{_fc(ae.get('p34_css'))}** | {_fc(ae.get('all_css'))} |")
    md = "\n".join(lines) + "\n"
    assert "$" not in md
    (out_dir / f"{out_stem}.md").write_text(md, encoding="utf8")
    tex = "\n".join(["\\begin{tabular}{lrrrrr}", "\\toprule", "Method & Raw & +NCM & CSS-CT & P3/P4 +NCM & P3/P4 CSS-CT \\\\", "\\midrule", *tex_rows, "\\bottomrule", "\\end{tabular}"]) + "\n"
    (out_dir / f"{out_stem}.tex").write_text(tex, encoding="utf8")
    return summary_json
