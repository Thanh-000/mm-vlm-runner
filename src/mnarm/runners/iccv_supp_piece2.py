"""Piece 2 (Architecture Scaling + ScienceQA-MM8 Multi-Backbone OOD) summarization."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from mnarm.core.determinism import comparison_mismatches
from mnarm.runners.iccv_supp_fmt import (
    audit_group_method_balance,
    cell_val,
    collect_proto_jsons,
    fmt_f,
    matched_group_cells,
    protocol_coverage_by_prefix,
    resolve_eval_arms,
    select_strict_split,
)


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
            for (ds, bb, pr), d in collect_proto_jsons(sd, split_name=split_mode, expected_seed=s_id, expected_class_order_seed=s_id, rejected_out=rejected_out, unverified_out=unverified_out, provenance_ledger_out=s_led).items():
                key = (s_id, ds, bb, pr)
                if key in seeded and seeded[key] != d:
                    raise ValueError(f"Conflicting protocol results for {key} across multiseed directories ({sd})")
                seeded[key] = d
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


def _stream_mo(pmap: dict[str, dict[str, Any]], arm_n: str, prs: tuple[str, ...], rg: str, mt: str = "macro_f1") -> float:
    recs = [(pr, pmap[pr], cell_val(pmap[pr], arm_n, rg, mt)) for pr in prs if pr in pmap and cell_val(pmap[pr], arm_n, rg, mt) is not None]
    if len(recs) != len(prs) or comparison_mismatches(r for _, r, _ in recs):
        return float("nan")
    rids = [(r.get("provenance") or {}).get("run_id") for _, r, _ in recs if (r.get("provenance") or {}).get("run_id")]
    shas = [(r.get("provenance") or {}).get("stage_contract_sha256") for _, r, _ in recs if (r.get("provenance") or {}).get("stage_contract_sha256")]
    if (rids and len(set(rids)) != len(prs)) or (shas and len(set(shas)) != len(prs)):
        return float("nan")
    return sum(float(v) for _, _, v in recs) / float(len(prs))


def summarize_piece2(supp_root: Path, out_dir: Path, *, split_mode: str | None = None) -> dict[str, Any]:
    ms_dirs = sorted(p for p in (supp_root / "multiseed").glob("*/seed_*") if p.is_dir()) if (supp_root / "multiseed").is_dir() else []
    sub_roots = [p for p in [*ms_dirs, supp_root / "scaling_b32", supp_root / "scaling_l14", supp_root / "ood_general"] if p.is_dir()]
    eff_split = split_mode or select_strict_split(sub_roots or [supp_root])
    rejected_2: list[str] = []
    unverified_2: list[str] = []
    ledger_2: dict[str, dict[str, Any]] = {}
    seeded = _collect_seeded_jsons(supp_root, split_mode=eff_split, rejected_out=rejected_2, unverified_out=unverified_2, provenance_ledger_out=ledger_2)
    b32_rows = {k: v for k, v in seeded.items() if k[2] == "clip_b32"}
    b16_rows = {k: v for k, v in seeded.items() if k[2] == "clip_b16"}
    l14_rows = {k: v for k, v in seeded.items() if k[2] == "clip_l14"}
    sig_rows = {k: v for k, v in seeded.items() if k[2] == "siglip_b16"}
    ood_rows = {k: v for k, v in seeded.items() if k[1] == "scienceqa_mm8"}
    if not b32_rows and not l14_rows and not ood_rows and not rejected_2:
        return {}

    eval_arms_2 = resolve_eval_arms(list(seeded.values()))
    cov_2 = protocol_coverage_by_prefix({(f"{ds}:seed_{s}", bb, pr): r for (s, ds, bb, pr), r in seeded.items()})
    lines = [f"# Piece 2: Architecture Diversity & Out-of-Domain (`split={eff_split}`)\n"]
    res_json: dict[str, Any] = {
        "split_mode": eff_split, "protocol_coverage": cov_2, "rejected_artifacts": rejected_2,
        "unverified_artifacts": unverified_2, "cell_provenance_ledger": ledger_2,
        "scaling_b32": {}, "scaling_b16": {}, "scaling_l14": {}, "scaling_siglip": {}, "ood_scienceqa": {}, "ood_scienceqa_by_backbone": {}, "ood_scienceqa_by_stream": {},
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
                return (sum(float(cell_val(by_bb_2a[bb_k][k], arm, rg)) for k in valid_k) / float(len(valid_k))) if valid_k else float("nan")

            a_r, a_n, a_c, a34 = _m("b32", ("P1", "P2", "P3", "P4"), "raw"), _m("b32", ("P1", "P2", "P3", "P4"), "ncm"), _m("b32", ("P1", "P2", "P3", "P4"), "zero_mnar"), _m("b32", ("P3", "P4"), "zero_mnar")
            b_r, b_n, b_c, b34 = _m("b16", ("P1", "P2", "P3", "P4"), "raw"), _m("b16", ("P1", "P2", "P3", "P4"), "ncm"), _m("b16", ("P1", "P2", "P3", "P4"), "zero_mnar"), _m("b16", ("P3", "P4"), "zero_mnar")
            l_r, l_n, l_c, l34 = _m("l14", ("P1", "P2", "P3", "P4"), "raw"), _m("l14", ("P1", "P2", "P3", "P4"), "ncm"), _m("l14", ("P1", "P2", "P3", "P4"), "zero_mnar"), _m("l14", ("P3", "P4"), "zero_mnar")
            s_r, s_n, s_c, s34 = _m("sig", ("P1", "P2", "P3", "P4"), "raw"), _m("sig", ("P1", "P2", "P3", "P4"), "ncm"), _m("sig", ("P1", "P2", "P3", "P4"), "zero_mnar"), _m("sig", ("P3", "P4"), "zero_mnar")
            res_json["scaling_b32"][arm] = {k: (round(v, 4) if v == v else None) for k, v in (("b32_raw", a_r), ("b32_ncm", a_n), ("b32_css", a_c), ("b32_p34_css", a34))}
            res_json["scaling_b16"][arm] = {k: (round(v, 4) if v == v else None) for k, v in (("b16_raw", b_r), ("b16_ncm", b_n), ("b16_css", b_c), ("b16_p34_css", b34))}
            res_json["scaling_l14"][arm] = {k: (round(v, 4) if v == v else None) for k, v in (("l14_raw", l_r), ("l14_ncm", l_n), ("l14_css", l_c), ("l14_p34_css", l34))}
            res_json["scaling_siglip"][arm] = {k: (round(v, 4) if v == v else None) for k, v in (("sig_raw", s_r), ("sig_ncm", s_n), ("sig_css", s_c), ("sig_p34_css", s34))}
            lines.append(
                f"| `{arm}` | {fmt_f(a_r)} / {fmt_f(a_n)} / **{fmt_f(a_c)}** | {fmt_f(b_r)} / {fmt_f(b_n)} / **{fmt_f(b_c)}** | "
                f"{fmt_f(l_r)} / {fmt_f(l_n)} / **{fmt_f(l_c)}** | **{fmt_f(s_c)}** | **{fmt_f(a34)}** / **{fmt_f(b34)}** / **{fmt_f(l34)}** / **{fmt_f(s34)}** |"
            )

    if ood_rows:
        ood_by_sb: dict[tuple[int, str], dict[str, dict[str, Any]]] = defaultdict(dict)
        ood_by_bb: dict[str, dict[int, dict[str, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
        for (s_id, _, bb_k, pr), r in ood_rows.items():
            ood_by_sb[(s_id, bb_k)][pr] = r
            ood_by_bb[bb_k][s_id][pr] = r
        unique_bbs_2b = sorted(ood_by_bb)
        bb_bal_map, bb_common_map, unbal_2b = {}, {}, []
        rejected_2b = [r for r in rejected_2 if "scienceqa_mm8" in r]
        for bb_k in unique_bbs_2b:
            by_s_grp = {s_i: {("scienceqa_mm8", bb_k, pr): r for pr, r in pm.items()} for s_i, pm in sorted(ood_by_bb[bb_k].items())}
            b_ok, c_bb, _, u_bb = audit_group_method_balance(by_s_grp, comparison_axis="coupled_seed", arms=eval_arms_2, min_groups=1, rejected_artifacts=rejected_2b)
            bb_bal_map[bb_k] = b_ok
            bb_common_map[bb_k] = c_bb
            unbal_2b.extend(f"{bb_k}:{u}" for u in u_bb)
        seed_sets = {frozenset(ood_by_bb[bb_k].keys()) for bb_k in unique_bbs_2b}
        same_seeds_across_bbs = len(seed_sets) == 1
        if not same_seeds_across_bbs:
            unbal_2b.append("scienceqa_seed_set_mismatch_across_backbones")
        cross_bb_ok = True
        if len(unique_bbs_2b) >= 2:
            common_sp = sorted(set.intersection(*(
                {(s_i, pr) for s_i, pm in ood_by_bb[bb_k].items() for pr in pm}
                for bb_k in unique_bbs_2b
            )))
            for s_i, pr in common_sp:
                mm_bb = comparison_mismatches([ood_by_bb[bb_k][s_i][pr] for bb_k in unique_bbs_2b], axis="backbone")
                if mm_bb:
                    unbal_2b.append(f"scienceqa_cross_backbone_mismatch:seed_{s_i}:{pr}:{','.join(mm_bb)}")
                    cross_bb_ok = False
        bal_2b = bool(unique_bbs_2b) and all(bb_bal_map.values()) and same_seeds_across_bbs and cross_bb_ok and not rejected_2b
        res_json["balanced_2b"], res_json["unbalanced_methods_2b"] = bal_2b, unbal_2b
        res_json["balanced_2b_by_backbone"] = bb_bal_map
        lines.append(f"\n## 2B. Second-Domain In-Domain Continual Evaluation on ScienceQA-MM8 (Repartitioned 8-Topic Subset; `split={eff_split}`, n_cells={len(ood_rows)}, backbones={unique_bbs_2b}, balanced_2b={bal_2b})\n")
        lines.append("| Backbone | Arm | All P1-P4 Raw | +GR-CLIP | +NCM | +cal | **CSS-CT** | P3/P4 (+NCM -> **CSS-CT**) | 3-View CSS | P3/P4 ErRec (Raw -> CSS) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---|")

        for arm in eval_arms_2:
            for (s_id, bb_k), pmap in sorted(ood_by_sb.items()):
                sr, sn, sz, sz34 = _stream_mo(pmap, arm, ("P1", "P2", "P3", "P4"), "raw"), _stream_mo(pmap, arm, ("P1", "P2", "P3", "P4"), "ncm"), _stream_mo(pmap, arm, ("P1", "P2", "P3", "P4"), "zero_mnar"), _stream_mo(pmap, arm, ("P3", "P4"), "zero_mnar")
                res_json["ood_scienceqa_by_stream"].setdefault(f"seed_{s_id}:{bb_k}", {})[arm] = {
                    k: (round(v, 4) if v == v else None) for k, v in (("raw", sr), ("ncm", sn), ("css", sz), ("p34_css", sz34))
                }

            def _bb_mo(bb_k: str, prs: tuple[str, ...], rg: str, mt: str = "macro_f1") -> float:
                if not bb_bal_map[bb_k] or any(("scienceqa_mm8", bb_k, pr) not in bb_common_map[bb_k] for pr in prs):
                    return float("nan")
                sv = [_stream_mo(pmap, arm, prs, rg, mt) for pmap in ood_by_bb[bb_k].values()]
                return (sum(sv) / float(len(sv))) if (sv and all(v == v for v in sv)) else float("nan")

            for bb_k in unique_bbs_2b:
                r_b, gr_b, n_b, c_b, z_b = _bb_mo(bb_k, ("P1", "P2", "P3", "P4"), "raw"), _bb_mo(bb_k, ("P1", "P2", "P3", "P4"), "gr_clip"), _bb_mo(bb_k, ("P1", "P2", "P3", "P4"), "ncm"), _bb_mo(bb_k, ("P1", "P2", "P3", "P4"), "cal_bias"), _bb_mo(bb_k, ("P1", "P2", "P3", "P4"), "zero_mnar")
                n34_b, z34_b, v3_b = _bb_mo(bb_k, ("P3", "P4"), "ncm"), _bb_mo(bb_k, ("P3", "P4"), "zero_mnar"), _bb_mo(bb_k, ("P1", "P2", "P3", "P4"), "zero_mnar", "view3")
                er0_b, er1_b = _bb_mo(bb_k, ("P3", "P4"), "raw", "early_recall"), _bb_mo(bb_k, ("P3", "P4"), "zero_mnar", "early_recall")
                res_json["ood_scienceqa_by_backbone"].setdefault(bb_k, {})[arm] = {
                    k: (round(v, 4) if v == v else None) for k, v in (("raw", r_b), ("ncm", n_b), ("css", z_b), ("p34_css", z34_b))
                }
                lines.append(f"| `{bb_k}` | `{arm}` | {fmt_f(r_b)} | {fmt_f(gr_b)} | {fmt_f(n_b)} | {fmt_f(c_b)} | **{fmt_f(z_b)}** | {fmt_f(n34_b)} -> **{fmt_f(z34_b)}** | {fmt_f(v3_b)} | {fmt_f(er0_b)} -> **{fmt_f(er1_b)}** |")

            def _all_bb_mo(prs: tuple[str, ...], rg: str, mt: str = "macro_f1") -> float:
                if not same_seeds_across_bbs:
                    return float("nan")
                vals = [_bb_mo(bb_k, prs, rg, mt) for bb_k in unique_bbs_2b]
                return (sum(vals) / float(len(vals))) if (vals and all(v == v for v in vals)) else float("nan")

            res_json["ood_scienceqa"][arm] = {
                k: (round(v, 4) if v == v else None)
                for k, v in (
                    ("raw", _all_bb_mo(("P1", "P2", "P3", "P4"), "raw")),
                    ("ncm", _all_bb_mo(("P1", "P2", "P3", "P4"), "ncm")),
                    ("css", _all_bb_mo(("P1", "P2", "P3", "P4"), "zero_mnar")),
                    ("p34_css", _all_bb_mo(("P3", "P4"), "zero_mnar")),
                )
            }

    md = "\n".join(lines) + "\n"
    assert "$" not in md
    (out_dir / "ICCV_SUPP_PIECE2_SCALING_OOD.md").write_text(md, encoding="utf8")
    tex_p2 = []
    if res_json["scaling_b32"] or res_json["scaling_l14"]:
        tex_p2.extend([
            "% Piece 2A: CLIP ViT-B/32, ViT-B/16, ViT-L/14 & SigLIP ViT-B/16 Architecture Diversity",
            "\\begin{tabular}{lrrrrrrr}",
            "\\toprule",
            "Method & B/32 CSS-CT & B/16 CSS-CT & L/14 Raw & L/14 +NCM & L/14 CSS-CT & SigLIP CSS-CT & P3/P4 (B/32 / B/16 / L/14 / Sig) \\\\",
            "\\midrule",
        ])
        for arm in eval_arms_2:
            rb, rb16, rl, rs = (res_json[k].get(arm, {}) for k in ("scaling_b32", "scaling_b16", "scaling_l14", "scaling_siglip"))
            arm_tex = arm.replace("_", "\\_")
            tex_p2.append(
                f"\\texttt{{{arm_tex}}} & {fmt_f(rb.get('b32_css'))} & {fmt_f(rb16.get('b16_css'))} & {fmt_f(rl.get('l14_raw'))} & {fmt_f(rl.get('l14_ncm'))} & "
                f"\\textbf{{{fmt_f(rl.get('l14_css'))}}} & {fmt_f(rs.get('sig_css'))} & "
                f"{fmt_f(rb.get('b32_p34_css'))} / {fmt_f(rb16.get('b16_p34_css'))} / \\textbf{{{fmt_f(rl.get('l14_p34_css'))}}} / {fmt_f(rs.get('sig_p34_css'))} \\\\"
            )
        tex_p2.extend(["\\bottomrule", "\\end{tabular}", ""])
    if res_json["ood_scienceqa_by_backbone"]:
        tex_p2.extend(["% Piece 2B: ScienceQA-MM8 Out-of-Domain (Per-Backbone)", "\\begin{tabular}{llrrrr}", "\\toprule", "Backbone & Method & Raw & +NCM & CSS-CT & P3/P4 CSS-CT \\\\", "\\midrule"])
        for bb_k, amap in sorted(res_json["ood_scienceqa_by_backbone"].items()):
            bb_tex = bb_k.replace("_", "\\_")
            for arm, rv in amap.items():
                arm_tex = arm.replace("_", "\\_")
                tex_p2.append(f"\\texttt{{{bb_tex}}} & \\texttt{{{arm_tex}}} & {fmt_f(rv['raw'])} & {fmt_f(rv['ncm'])} & \\textbf{{{fmt_f(rv['css'])}}} & \\textbf{{{fmt_f(rv['p34_css'])}}} \\\\")
        tex_p2.extend(["\\bottomrule", "\\end{tabular}", ""])
    if tex_p2:
        (out_dir / "ICCV_SUPP_PIECE2_SCALING_OOD.tex").write_text("\n".join(tex_p2), encoding="utf8")
    else:
        (out_dir / "ICCV_SUPP_PIECE2_SCALING_OOD.tex").unlink(missing_ok=True)
    return res_json
