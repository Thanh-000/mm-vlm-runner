"""Markdown, JSON, and booktabs LaTeX reporting for unified CSS-CT + 2025-2026 SOTA Same-Bank suite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mnarm.core import write_json_atomic
from mnarm.core.determinism import comparison_mismatches
from mnarm.eval import generate_iccv_suite_figures
from mnarm.methods import ALL_MERGE_METHODS
from mnarm.runners.iccv_gda import GDA_TAGS
from mnarm.runners.iccv_master_table import write_ecosystem_master_summary

SEQ_ORACLE_ARMS = ("theta0_frozen", "seq_ft", "seq_magmax", "seq_tower_ce", "seq_lmnar", "seq_replay256", "mg_clip", "pal_rls", "joint_oracle")
ARM_REGIME_TAG = {
    **GDA_TAGS,
    **{m: "Weight-Only -> Merge" for m in ALL_MERGE_METHODS},
    "magmax": "MaxAbs-Ind (s=0.5) -> Merge",
    "theta0_frozen": "Frozen Pretrained theta_0 + Bank (0-Epoch)",
    "seq_ft": "Sequential Mean-CE (0 Replay)",
    "seq_magmax": "Continual Merging SOTA (ECCV'24)",
    "seq_tower_ce": "Sequential Per-Tower CE (Control)",
    "seq_lmnar": "Sequential L_MNAR (0 Replay)",
    "seq_replay256": "Sequential (Online Buffer<=256)",
    "mg_clip": "VLM-CL SOTA (ICCV'25)",
    "pal_rls": "PAL-RLS (Analytic Head, 2025)",
    "joint_oracle": "Offline Joint Oracle",
    "cs2_cl": "CS2-CL v6 (Closed-Loop + Gram-Fisher, Ours)",
    "cs2_cl_em_opcm": "CS2-CL Ablation (V6 Loss + OPCM)",
    "cs2_cl_gram_only": "CS2-CL Ablation (V5 Loss + Gram-Fisher)",
}


def _pf1(arec: dict[str, Any], regime: str) -> str:
    reg = arec["regimes"].get(regime)
    return f"{reg['paired']['macro_f1']*100:.2f}" if reg else "--"


def render_protocol_report(results: dict[str, Any], out_path: Path) -> None:
    """Write single-protocol Markdown report comparing 14 mergers + VLM-CL/Analytic SOTA + CSS-CT."""
    cfg = results["config"]
    ds_name = str(cfg.get("dataset", "crisismmd"))
    split_name = str(results.get("split", "dev"))
    split_tag = "Test Split, CSS-CT v4" if split_name == "test" else "Development Split"
    ps = results.get("protocol_stats")
    zs_tw = ps.get("zero_support_classes_by_tower", {}) if isinstance(ps, dict) else {}
    zs_lbl = str(zs_tw) if (zs_tw.get("text") or zs_tw.get("image")) else "No classes with zero observed support"
    fc_m = ps.get("fit_obs_modality_counts", {}) if isinstance(ps, dict) else {}
    ps_line = (
        f"- **Schedule & Exposure:** `new_classes_per_stage = {ps['new_classes_per_stage']}`, `unique_fit_uids = {ps['unique_fit_uids']}`, "
        f"`total_fit_observations = {ps['total_fit_observations']}` (`fit_obs_modality = {fc_m}`), "
        f"`bank_text_uids = {ps.get('bank_text_uids')}`, `bank_image_uids = {ps.get('bank_image_uids')}`, "
        f"`zero_support_by_tower = {zs_lbl}`, `cal_count = {ps['cal_count']}`."
        if isinstance(ps, dict)
        else ""
    )
    lines = [
        f"# ICCV Same-Bank Report — {ds_name} {cfg['backbone']} {cfg['protocol']} ({split_tag})\n",
        "- **Regimes:** `raw` · `gr_clip` (NeurIPS'25, `U_cal`) · `unlab_center` (`U_cal`) · `ncm` / `oas_lda` (0 `D_cal` labels, `U_cal` Procrustes transport) · `zero_mnar` (**CSS-CT v4: 0 `D_cal` labels, `U_cal` reanchor, O(|Y|d+d^2) bank**) · `cal_bias` (100% `D_cal` labels)",
        "- **Privilege Disclosure:** `cal_bias` uses cluster-disjoint labeled `D_cal`; `gr_clip`/`unlab_center`/`ncm`/`oas_lda`/`zero_mnar` use unlabeled `U_cal` (in `P1/P2` `U_cal` completes Stage-1 views at Stage 2 alongside `D_fit`); `seq_replay256` keeps strict online buffer `<=256` with zero evicted sample resurrection; `joint_oracle` accesses all cumulative `D_fit`."
        + (f"\n{ps_line}" if ps_line else "") + "\n",
        "| Arm | Track / Privilege | Raw (P) | +GR-CLIP (P) | +unlab (P) | +NCM (P) | +OAS-LDA (P) | +cal (P) | **+CSS-CT (P)** | CSS 7-cls | +CSS-CT 3-View | Zero-Supp Uni Rec (Raw->CSS) | Early Rec (Raw->CSS) | ECE / bECE (CSS) | Prompt-Transfer F1 (Raw->Re; adapted self-prompts) | I->T R@1 (Raw->Re) | thT/thI |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|---|---:|",
    ]
    extra_arms = [a for a in results["arms"] if a not in set(ALL_MERGE_METHODS) | set(SEQ_ORACLE_ARMS)]
    for arm in list(ALL_MERGE_METHODS) + list(SEQ_ORACLE_ARMS) + sorted(extra_arms):
        arec = results["arms"].get(arm)
        if not arec:
            continue
        raw_r = arec["regimes"]["raw"]
        zn_r = arec["regimes"].get("zero_mnar")
        enc = arec.get("encoder_preservation")
        cd = arec.get("cone_drift", {})
        th_s = f"{cd['text']['theta_deg']:.1f}/{cd['image']['theta_deg']:.1f}" if ("text" in cd and "image" in cd) else "--"
        zsu_0 = raw_r["summary"].get("zero_support_unimodal_recall")
        zsu_1 = zn_r["summary"].get("zero_support_unimodal_recall") if zn_r else None
        zsu_s = f"{zsu_0*100:.1f}->{zsu_1*100:.1f}" if (zsu_0 is not None and zsu_1 is not None) else "--"
        early = raw_r["paired"].get("early_recall")
        css_early = zn_r["paired"].get("early_recall") if zn_r else None
        er_str = f"{early*100:.1f}->{css_early*100:.1f}" if early is not None and css_early is not None else "--"
        css_view = f"{zn_r['summary']['view3_mean_f1']*100:.2f}" if zn_r else "--"
        css_7 = f"{zn_r['paired']['macro_f1_7cls']*100:.2f}" if (zn_r and zn_r["paired"].get("macro_f1_7cls") is not None) else "--"
        css_ece = (
            f"{zn_r['paired']['ece']:.3f} / {zn_r['paired']['balanced_ece']:.3f}"
            if (zn_r and zn_r["paired"].get("balanced_ece") is not None)
            else (f"{zn_r['paired']['ece']:.3f}" if zn_r else "--")
        )
        if isinstance(enc, dict) and "unseen_prompt_paired_f1" in enc and "retrieval" in enc:
            ood_raw0 = enc.get("unseen_prompt_vs_theta0_f1", enc["unseen_prompt_paired_f1"])
            ood_re = enc.get("unseen_prompt_reanchored_f1", ood_raw0)
            ood_s = f"{ood_raw0*100:.2f}->{ood_re*100:.2f} (self {enc['unseen_prompt_paired_f1']*100:.2f})"
            r1_s = f"{enc['retrieval']['i2t_r1']*100:.2f}->{enc.get('retrieval_reanchored', enc['retrieval'])['i2t_r1']*100:.2f}"
        else:
            ood_s, r1_s = "--", "--"
        lines.append(
            f"| `{arm}` | {ARM_REGIME_TAG.get(arm, 'Opt-In SOTA / V6 Track')} | {_pf1(arec, 'raw')} | {_pf1(arec, 'gr_clip')} | {_pf1(arec, 'unlab_center')} | "
            f"{_pf1(arec, 'ncm')} | {_pf1(arec, 'oas_lda')} | {_pf1(arec, 'cal_bias')} | **{_pf1(arec, 'zero_mnar')}** | {css_7} | "
            f"{css_view} | {zsu_s} | {er_str} | {css_ece} | {ood_s} | "
            f"{r1_s} | {th_s} |"
        )

    fc = results.get("factorial_contrasts")
    if isinstance(fc, dict):
        _df = lambda node, k="paired_f1": f"{float(node[k])*100:+.2f}" if isinstance(node, dict) and node.get(k) is not None else "--"
        rg_t = fc.get("readout_gain_under_tsvm", {})
        mg_c = fc.get("merge_gain_under_css_ct", {})
        sy_g = fc.get("system_gain_over_theta0_frozen", {})
        dd_g = fc.get("merge_readout_interaction_did", {})
        lines.append("\n## Merge vs. Readout 2x2 Factorial Contrasts (Matched Stream & Bank)\n")
        lines.append("| Scientific Question | Contrast | Delta Paired F1 (pts) | Delta 3-View F1 (pts) | Delta Zero-Supp Rec (pts) |")
        lines.append("|---|---|---:|---:|---:|")
        lines.append(f"| CSS-CT readout gain (fixed `tsvm` weights) | `tsvm:zero_mnar - tsvm:ncm` | **{_df(rg_t)}** | {_df(rg_t, 'view3_mean_f1')} | {_df(rg_t, 'zero_support_unimodal_recall')} |")
        lines.append(f"| `tsvm` merge gain (fixed `CSS-CT` readout) | `tsvm:zero_mnar - mean:zero_mnar` | **{_df(mg_c)}** | {_df(mg_c, 'view3_mean_f1')} | {_df(mg_c, 'zero_support_unimodal_recall')} |")
        lines.append(f"| Full adapted system vs frozen `theta0` + bank | `tsvm:zero_mnar - theta0_frozen:zero_mnar` | **{_df(sy_g)}** | {_df(sy_g, 'view3_mean_f1')} | {_df(sy_g, 'zero_support_unimodal_recall')} |")
        lines.append(f"| Merge x Readout Interaction DiD | `(tsvm[CSS-NCM]) - (mean[CSS-NCM])` | **{_df(dd_g)}** | {_df(dd_g, 'view3_mean_f1')} | N/A |")

        for rec in fc.get("active_average_controls", {}).values():
            lines.append(f"| Active-matrix averaging control | {rec['lhs']} - {rec['rhs']} | {_df(rec)} | {_df(rec, 'view3_mean_f1')} | {_df(rec, 'zero_support_unimodal_recall')} |")
        for arm, rec in fc.get("readout_css_minus_raw", {}).items():
            lines.append(f"| CSS-CT vs raw at fixed weights | {arm}:zero_mnar - {arm}:raw | {_df(rec)} | {_df(rec, 'view3_mean_f1')} | {_df(rec, 'zero_support_unimodal_recall')} |")
        by_vw = {a: r["macro_f1_by_view"] for a, r in (fc.get("readout_css_minus_raw") or {}).items() if isinstance(r, dict) and isinstance(r.get("macro_f1_by_view"), dict)}
        int_vw = fc.get("interaction_css_minus_raw_by_view") or {}
        if by_vw or int_vw:
            lines.extend(["\n### Per-View CSS-CT minus Raw & Raw Merge Interaction\n", "| Contrast | Text Delta (pts) | Image Delta (pts) | Paired Delta (pts) |", "|---|---:|---:|---:|"])
            for arm_k, vm in by_vw.items():
                lines.append(f"| `{arm_k}:zero_mnar - {arm_k}:raw` | {_df(vm, 'text')} | {_df(vm, 'image')} | {_df(vm, 'paired')} |")
            if int_vw:
                lines.append(f"| `(tsvm[CSS-raw]) - (mean[CSS-raw])` | {_df(int_vw, 'text')} | {_df(int_vw, 'image')} | {_df(int_vw, 'paired')} |")

    ref_name = "tsvm" if "tsvm" in results["arms"] else next(iter(results["arms"]), "--")
    ref_arm = results["arms"].get(ref_name)
    ref_p = (ref_arm or {}).get("regimes", {}).get("zero_mnar", {}).get("paired") if isinstance(ref_arm, dict) else None
    if isinstance(ref_p, dict) and ref_p.get("per_class_support"):
        lines.extend([f"\n## Per-Class Support & Confusion Counts (`{ref_name}:zero_mnar` Paired)\n", "| Class | Support | TP | FP | FN | F1 (%) |", "|---|---:|---:|---:|---:|---:|"])
        for ck, sup in ref_p["per_class_support"].items():
            f1v = ref_p.get("per_class_f1", {}).get(ck)
            lines.append(f"| `{ck}` | {sup} | {ref_p.get('per_class_tp', {}).get(ck, '--')} | {ref_p.get('per_class_fp', {}).get(ck, '--')} | {ref_p.get('per_class_fn', {}).get(ck, '--')} | {(f'{f1v*100:.2f}' if f1v is not None else '--')} |")

    dis = results.get("label_disagreement_analysis")
    if isinstance(dis, dict) and dis.get("arms"):
        cnt = dis.get("counts") or {}
        n_tot, n_dis = cnt.get("n_total"), cnt.get("n_cross_annotator_disagree")
        n_agr = (int(n_tot) - int(n_dis)) if (n_tot is not None and n_dis is not None) else "--"
        lines.append(f"\n## Modality Label-Disagreement Stratification (total={n_tot}, agree={n_agr}, cross_disagree={n_dis})\n")
        lines.append("| Arm:Regime | Agree Paired F1 | Disagree Paired F1 | Image vs Joint (n) | Image vs label_image | Text vs Joint (n) | Text vs label_text |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for ak, dv in list(dis["arms"].items())[:8]:
            _d1 = lambda d_sub, k_sub: f"{float(d_sub[k_sub])*100:.2f}" if isinstance(d_sub, dict) and d_sub.get(k_sub) is not None else "--"
            ij, tj = dv.get("image_disagree") or {}, dv.get("text_disagree") or {}
            lines.append(f"| `{ak}` | {_d1(dv.get('annotator_agree'), 'macro_f1')} | {_d1(dv.get('annotator_disagree'), 'macro_f1')} | {_d1(ij, 'macro_f1')} ({ij.get('n', '--')}) | {_d1(ij, 'macro_f1_vs_label_image')} | {_d1(tj, 'macro_f1')} ({tj.get('n', '--')}) | {_d1(tj, 'macro_f1_vs_label_text')} |")

    subset = results.get("unseen_image_content")
    if subset:
        lines.append("\n## Exact-image overlap sensitivity\n")
        lines.append(f"Retained {subset['n_retained']}/{subset['n_official']} rows after excluding images "
                     f"present in earlier splits. Class support: {subset['support_by_class']}.")
        lines.extend(["", "| Arm and readout | Official paired F1 (%) | Retained paired F1 (%) |", "|---|---:|---:|"])
        for name, scores in subset["arms"].items():
            arm, regime = name.split(":", 1)
            retained = scores.get("paired", {}).get("macro_f1")
            value = f"{retained*100:.2f}" if retained is not None else "--"
            lines.append(f"| {name} | {_pf1(results['arms'][arm], regime)} | {value} |")

    lines.append("\n## Component Ablation (`tsvm` Fixed Bank, 0 D_cal Labels)\n")
    lines.append("| Ablation Variant | Paired F1 | Text F1 | Image F1 | 3-View Mean | ECE (P) | Early / Late Rec |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for ab_name, ab_rec in results.get("ablation_tsvm", {}).items():
        lines.append(
            f"| `{ab_name}` | **{ab_rec['paired']['macro_f1']*100:.2f}** | {ab_rec['text']['macro_f1']*100:.2f} | "
            f"{ab_rec['image']['macro_f1']*100:.2f} | {ab_rec['summary']['view3_mean_f1']*100:.2f} | "
            f"{ab_rec['paired']['ece']:.4f} | {ab_rec['paired']['early_recall']*100:.1f} / {ab_rec['paired']['late_recall']*100:.1f} |"
        )

    st_traj = results.get("stage_trajectory", {})
    if isinstance(st_traj, dict) and st_traj.get("summary"):
        lines.append("\n## Stage-by-Stage Retention & Missing-Modality Trajectory (dev; G1=Stage-1 cohort only)\n")
        lines.append("| Track | Stage-1 G1 F1 | Final G1 F1 | G1 Delta (vs S1) | Max G1 Peak-Drop (F1) | All-Cohorts Peak-Drop (F1) | Mean Seen F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for tn, sr in st_traj["summary"].items():
            s1f = f"{sr['stage1_g1_f1']*100:.2f}" if sr.get("stage1_g1_f1") is not None else "--"
            fnf = f"{sr['final_g1_f1']*100:.2f}" if sr.get("final_g1_f1") is not None else "--"
            dg1 = f"{sr['g1_delta_from_stage1_f1']*100:+.2f}" if sr.get("g1_delta_from_stage1_f1") is not None else "--"
            fgf_v = sr.get("max_g1_peak_drop_f1", sr.get("max_g1_forgetting_f1"))
            fgf = f"{fgf_v*100:.2f}" if fgf_v is not None else "--"
            ac_f = f"{sr['all_cohorts_max_peak_drop_f1']*100:.2f}" if sr.get("all_cohorts_max_peak_drop_f1") is not None else "--"
            msf = f"{sr['mean_seen_paired_f1']*100:.2f}" if sr.get("mean_seen_paired_f1") is not None else "--"
            lines.append(f"| `{tn}` | {s1f} | {fnf} | {dg1} | {fgf} | {ac_f} | {msf} |")

    boot_dict = results.get("bootstrap", {})
    n_res_b = next((int(v.get("n_resamples", 1000)) for v in boot_dict.values() if isinstance(v, dict)), 1000)
    lines.append(f"\n## Paired Bootstrap Comparisons ({n_res_b:,} resamples)\n")
    for bkey, brec in boot_dict.items():
        p_h = brec.get("p_value_holm", brec["p_value"])
        lines.append(
            f"- `{bkey}`: delta = `{brec['delta_macro_f1']*100:+.2f}` pts, "
            f"95% CI = `[{brec['ci95_low']*100:+.2f}, {brec['ci95_high']*100:+.2f}]`, p_raw = `{brec['p_value']:.4f}`, p_holm = `{p_h:.4f}`"
        )
    text = "\n".join(lines) + "\n"
    if "$" in text:
        raise AssertionError("Forbidden dollar character detected in ICCV_PROTOCOL_REPORT.md")
    out_path.write_text(text, encoding="utf8")


def write_same_bank_suite_outputs(
    config: dict[str, Any], per_proto: dict[str, dict[str, Any]], out_dir: Path, split_name: str = "dev",
) -> dict[str, Any]:
    """Export unified P1-P4 summary Markdown, booktabs LaTeX table, and machine-readable JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone, ds_name = str(config["backbone"]), str(config.get("dataset", "crisismmd"))
    is_test = str(split_name) == "test"
    split_hdr = "`test` Confirmatory, Same Source Bank" if is_test else "`dev`, Same Source Bank"
    protos = [p for p in ("P1", "P2", "P3", "P4") if p in per_proto] + [p for p in per_proto if p not in ("P1", "P2", "P3", "P4")]
    complete_4 = all(p in protos for p in ("P1", "P2", "P3", "P4"))
    rids = [str((per_proto[p].get("provenance") or {}).get("run_id", "")) for p in protos if (per_proto[p].get("provenance") or {}).get("run_id")]
    shas = [str((per_proto[p].get("provenance") or {}).get("stage_contract_sha256", "")) for p in protos if (per_proto[p].get("provenance") or {}).get("stage_contract_sha256")]
    p_ident_ok = all(
        str(per_proto[p].get("config", {}).get("protocol", p)).upper() == p
        and str(per_proto[p].get("config", {}).get("dataset", ds_name)).lower() == ds_name.lower()
        and str(per_proto[p].get("config", {}).get("backbone", backbone)).lower() == backbone.lower()
        for p in protos
    )
    mismatches = comparison_mismatches(per_proto.values())
    unique_4 = p_ident_ok and not mismatches and (not rids or len(set(rids)) == len(protos)) and (not shas or len(set(shas)) == len(protos))
    stream_complete_4 = bool(complete_4 and unique_4)
    cov_str = f"{sum(1 for p in ('P1', 'P2', 'P3', 'P4') if p in protos)}/4 protocol ({','.join(protos)})"
    hdr_cols = " | ".join(f"{p} (Raw / +NCM / +cal / **CSS-CT**)" for p in protos)
    sep_cols = " | ".join("---:" for _ in protos)
    mean_hdr = "Mean (Raw / +NCM / +cal / **CSS-CT**)" if stream_complete_4 else "All P1-P4 (chưa đủ 4 protocol)"
    lines = [
        f"# ICCV Same-Bank Summary — {ds_name} {backbone} ({split_hdr})\n",
        f"- **Protocols:** `{', '.join(protos)}` (`{cov_str}`) | **Zero `D_cal` labels & O(|Y|d + d^2) moments** in `CSS-CT` (`zero_mnar`)",
        "- P1/P2 re-observe Stage-1 examples at Stage 2. P3/P4 use single-pass fit observations. "
        "Per-protocol counts are recorded in protocol_stats. The separate severity sweep checks whether exposure matches across rates.\n",
        *(["Aggregation withheld for differences in " + ", ".join(mismatches) + ".\n"] if mismatches else []),
        f"| Arm | {hdr_cols} | {mean_hdr} |",
        f"|---|{sep_cols}|---:|",
    ]
    tex_rows: list[str] = []
    compact_protocols: dict[str, Any] = {
        p: {arm: {reg: float(arec["regimes"][reg]["paired"]["macro_f1"]) for reg in arec["regimes"]} for arm, arec in per_proto[p]["arms"].items()}
        for p in protos
    }
    proto_stats_map = {p: per_proto[p]["protocol_stats"] for p in protos if isinstance(per_proto[p].get("protocol_stats"), dict)}
    ledger = {
        p: {k: pv.get(k) for k in ("run_id", "run_fingerprint", "git_commit", "code_tree_sha256", "dataset_manifest_sha256", "stage_contract_sha256")}
        for p in protos
        for pv in (per_proto[p].get("provenance"),) if isinstance(pv, dict)
    }
    p12_p34_means: dict[str, Any] = {}
    per_method_p1_p4: dict[str, dict[str, float | None]] = {}
    method_coverage: dict[str, str] = {}
    present_arms = {a for p in protos for a in per_proto[p]["arms"]}
    arms_order = [a for a in list(ALL_MERGE_METHODS) + list(SEQ_ORACLE_ARMS) if a in present_arms]
    arms_order += sorted(present_arms - set(arms_order))
    last_merge_in_order = next((a for a in reversed(list(ALL_MERGE_METHODS)) if a in present_arms), None)

    for arm in arms_order:
        cells, raw_vals, ncm_vals, cal_vals, our_vals, tex_cells = [], [], [], [], [], []
        by_reg_ps: dict[str, dict[str, float]] = {"raw": {}, "ncm": {}, "cal_bias": {}, "zero_mnar": {}}
        for p in protos:
            arec = per_proto[p]["arms"].get(arm)
            if not arec:
                cells.append("--"); tex_cells.extend(["--", "--", "--", "--"]); continue
            r0 = arec["regimes"]["raw"]["paired"]["macro_f1"] * 100.0
            rn = arec["regimes"]["ncm"]["paired"]["macro_f1"] * 100.0 if "ncm" in arec["regimes"] else float("nan")
            r2 = arec["regimes"]["cal_bias"]["paired"]["macro_f1"] * 100.0 if "cal_bias" in arec["regimes"] else float("nan")
            r1 = arec["regimes"]["zero_mnar"]["paired"]["macro_f1"] * 100.0 if "zero_mnar" in arec["regimes"] else float("nan")
            raw_vals.append(r0); by_reg_ps["raw"][p] = r0
            if rn == rn:
                ncm_vals.append(rn); by_reg_ps["ncm"][p] = rn
            if r2 == r2:
                cal_vals.append(r2); by_reg_ps["cal_bias"][p] = r2
            if r1 == r1:
                our_vals.append(r1); by_reg_ps["zero_mnar"][p] = r1
            rn_s, r2_s, r1_s = (f"{rn:.2f}" if rn == rn else "--"), (f"{r2:.2f}" if r2 == r2 else "--"), (f"**{r1:.2f}**" if r1 == r1 else "--")
            cells.append(f"{r0:.2f} / {rn_s} / {r2_s} / {r1_s}")
            tex_cells.extend([f"{r0:.2f}", rn_s, r2_s, f"\\textbf{{{r1:.2f}}}" if r1 == r1 else "--"])
        per_method_p1_p4[arm] = {}
        for rk, pv_map in by_reg_ps.items():
            ok_4 = stream_complete_4 and all(pr in pv_map for pr in ("P1", "P2", "P3", "P4"))
            per_method_p1_p4[arm][rk] = round(sum(pv_map[pr] for pr in ("P1", "P2", "P3", "P4")) / 4.0, 4) if ok_4 else None
            method_coverage[f"{arm}:{rk}"] = f"{sum(1 for pr in ('P1', 'P2', 'P3', 'P4') if pr in pv_map)}/4 protocol ({','.join(pr for pr in ('P1', 'P2', 'P3', 'P4') if pr in pv_map)})"
        m_raw = f"{per_method_p1_p4[arm]['raw']:.2f}" if per_method_p1_p4[arm]["raw"] is not None else "--"
        m_ncm = f"{per_method_p1_p4[arm]['ncm']:.2f}" if per_method_p1_p4[arm]["ncm"] is not None else "--"
        m_cal = f"{per_method_p1_p4[arm]['cal_bias']:.2f}" if per_method_p1_p4[arm]["cal_bias"] is not None else "--"
        m_our = f"**{per_method_p1_p4[arm]['zero_mnar']:.2f}**" if per_method_p1_p4[arm]["zero_mnar"] is not None else "--"
        lines.append(f"| `{arm}` | {' | '.join(cells)} | {m_raw} / {m_ncm} / {m_cal} / {m_our} |")
        p12_css = [compact_protocols[p][arm]["zero_mnar"] * 100.0 for p in ("P1", "P2") if p in compact_protocols and arm in compact_protocols[p] and "zero_mnar" in compact_protocols[p][arm]]
        p34_css = [compact_protocols[p][arm]["zero_mnar"] * 100.0 for p in ("P3", "P4") if p in compact_protocols and arm in compact_protocols[p] and "zero_mnar" in compact_protocols[p][arm]]
        p12_val = round(sum(p12_css) / 2.0, 4) if (unique_4 and len(p12_css) == 2) else None
        p34_val = round(sum(p34_css) / 2.0, 4) if (unique_4 and len(p34_css) == 2) else None
        if p12_val is not None or p34_val is not None:
            p12_p34_means[arm] = {"p12_css": p12_val, "p34_css": p34_val}
        tex_label = arm.replace("_", "\\_")
        m_our_tex = f"\\textbf{{{per_method_p1_p4[arm]['zero_mnar']:.2f}}}" if per_method_p1_p4[arm]["zero_mnar"] is not None else "--"
        tex_rows.append(f"\\texttt{{{tex_label}}} & {' & '.join(tex_cells)} & {m_raw} & {m_ncm} & {m_cal} & {m_our_tex} \\\\")
        if last_merge_in_order is not None and arm == last_merge_in_order and arm != arms_order[-1]:
            tex_rows.append("\\midrule")

    if p12_p34_means:
        lines.extend(["\n## Delayed Completion (`P1/P2`) vs. Persistent MNAR (`P3/P4`) CSS-CT Breakdown\n", "| Arm | P1/P2 CSS-CT (%) | P3/P4 CSS-CT (%) |", "|---|---:|---:|"])
        for arm_k, pv_m in p12_p34_means.items():
            s12 = f"{pv_m['p12_css']:.2f}" if pv_m.get("p12_css") is not None else "--"
            s34 = f"{pv_m['p34_css']:.2f}" if pv_m.get("p34_css") is not None else "--"
            lines.append(f"| `{arm_k}` | {s12} | {s34} |")
    md_text = "\n".join(lines) + "\n"
    if "$" in md_text:
        raise AssertionError("Forbidden dollar character detected in ICCV_SAME_BANK summary markdown")
    suf = "_TEST" if is_test else ""
    (out_dir / f"ICCV_SAME_BANK_{backbone}{suf}_SUMMARY.md").write_text(md_text, encoding="utf8")

    tex_cols = "l" + "rrrr" * len(protos) + "rrrr"
    p_hdr = " & ".join(f"\\multicolumn{{4}}{{c}}{{{p}}}" for p in protos) + " & \\multicolumn{4}{c}{Mean}"
    sub_hdr = " & ".join("Raw & +NCM & +cal & CSS-CT" for _ in range(len(protos) + 1))
    tex_body = "\n".join([
        f"% Auto-generated booktabs table ({split_name} Paired Macro-F1 % across identical expert bank)",
        f"\\begin{{tabular}}{{{tex_cols}}}",
        "\\toprule",
        f"Method & {p_hdr} \\\\",
        f" & {sub_hdr} \\\\",
        "\\midrule",
        *tex_rows,
        "\\bottomrule",
        "\\end{tabular}",
    ]) + "\n"
    (out_dir / f"ICCV_SAME_BANK_{backbone}{suf}_TABLE.tex").write_text(tex_body, encoding="utf8")

    fig_paths = generate_iccv_suite_figures(config, per_proto, out_dir / ("figures_test" if is_test else "figures"),
                                           comparable_protocols=unique_4)
    payload = {
        "schema": "mnarm-iccv-same-bank-v4",
        "backbone": backbone,
        "split": str(split_name),
        "allow_test": bool(is_test),
        "protocol_coverage": cov_str,
        "is_complete_4_protocols": stream_complete_4,
        "mismatched_fields": mismatches,
        "cell_provenance_ledger": ledger,
        "per_method_p1_p4": per_method_p1_p4,
        "method_coverage": method_coverage,
        "protocols": compact_protocols,
        "protocol_stats": proto_stats_map,
        "p12_vs_p34_means": p12_p34_means,
        "figures": [p.name for p in fig_paths],
    }
    write_json_atomic(out_dir / f"ICCV_SAME_BANK_{backbone}{suf}_RESULTS.json", payload)
    return payload
