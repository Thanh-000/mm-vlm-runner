"""Ecosystem-wide 4-dataset x 2-backbone x 4-protocol master summary builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mnarm.core import write_json_atomic
from mnarm.methods import ALL_MERGE_METHODS


def _fm(v: float | None) -> str:
    return f"{v:.2f}" if v is not None else "--"


def _verify_protocol_json(jp: Path, sp: str, unv_out: list[str]) -> dict[str, Any] | None:
    res = json.loads(jp.read_text(encoding="utf8"))
    lk_p = jp.parent / "RUN_LOCK.json"
    if res.get("schema") != "mnarm-iccv-protocol-v4" or "split" not in res or str(res.get("split")) != sp:
        unv_out.append(f"{jp.as_posix()}:schema_or_split")
        return None
    if not lk_p.is_file():
        unv_out.append(f"{jp.as_posix()}:missing_run_lock")
        return None
    lk = json.loads(lk_p.read_text(encoding="utf8"))
    pv, dh, c_sp = res.get("provenance"), lk.get("dataset_hashes", {}), lk.get("completed_splits")
    bad = (
        lk.get("status") != "completed" or not lk.get("run_id") or not lk.get("run_fingerprint")
        or not isinstance(c_sp, list) or sp not in c_sp or (sp == "test" and not bool(lk.get("allow_test")))
        or not isinstance(pv, dict) or pv.get("run_id") != lk.get("run_id") or pv.get("run_fingerprint") != lk.get("run_fingerprint")
        or lk.get("code_tree_sha256") != pv.get("code_tree_sha256")
        or not dh.get("dataset_manifest_sha256") or not dh.get("stage_contract_sha256")
        or pv.get("dataset_manifest_sha256") != dh.get("dataset_manifest_sha256")
        or pv.get("stage_contract_sha256") != dh.get("stage_contract_sha256")
    )
    if bad:
        unv_out.append(f"{jp.as_posix()}:lock_or_provenance_invalid")
        return None
    return res


def _extract_group_stats(
    sdir: Path, ds: str, bb: str, sp: str, fname: str, unv_out: list[str],
) -> dict[str, Any] | None:
    p_jsons = [(p, sdir / f"{bb}_{p.lower()}" / fname) for p in ("P1", "P2", "P3", "P4") if (sdir / f"{bb}_{p.lower()}" / fname).is_file()]
    if not p_jsons:
        return None
    vals = {k: [] for k in ("raw", "gr_clip", "unlab_center", "ncm", "oas_lda", "cal_bias", "zero_mnar")}
    v3 = {k: [] for k in ("ncm", "cal_bias", "zero_mnar")}
    wins = {"raw": 0, "gr_clip": 0, "ncm": 0, "cal_bias": 0, "tot": 0}
    refs = {k: [] for k in ("tsvm_css", "seq_mm_ncm", "lmnar_css", "mg_clip", "pal_rls", "joint_ncm")}
    verified_protos: list[str] = []
    per_proto: dict[str, Any] = {}
    ledger: dict[str, dict[str, Any]] = {}
    for p_name, jp in p_jsons:
        res = _verify_protocol_json(jp, sp, unv_out)
        if res is None:
            continue
        verified_protos.append(p_name)
        pv = res.get("provenance") or {}
        ledger[p_name] = {
            "path": jp.as_posix(),
            "run_id": pv.get("run_id"),
            "run_fingerprint": pv.get("run_fingerprint"),
            "git_commit": pv.get("git_commit"),
            "code_tree_sha256": pv.get("code_tree_sha256"),
        }
        arms = res.get("arms", {})
        per_proto[p_name] = {
            arm_k: {rk: round(rv["paired"]["macro_f1"] * 100.0, 4) for rk, rv in arec.get("regimes", {}).items() if isinstance(rv, dict) and "paired" in rv}
            for arm_k, arec in arms.items()
        }
        for m in ALL_MERGE_METHODS:
            if m not in arms:
                continue
            rg = arms[m]["regimes"]
            if "zero_mnar" not in rg:
                continue
            zp = rg["zero_mnar"]["paired"]["macro_f1"]
            wins["tot"] += 1
            for wk in ("raw", "gr_clip", "ncm", "cal_bias"):
                if wk in rg and zp > rg[wk]["paired"]["macro_f1"]:
                    wins[wk] += 1
            for k in vals:
                if k in rg:
                    vals[k].append(rg[k]["paired"]["macro_f1"] * 100.0)
            for k in v3:
                if k in rg:
                    v3[k].append(rg[k]["summary"]["view3_mean_f1"] * 100.0)
        if "tsvm" in arms and "zero_mnar" in arms["tsvm"].get("regimes", {}):
            refs["tsvm_css"].append(arms["tsvm"]["regimes"]["zero_mnar"]["paired"]["macro_f1"] * 100.0)
        if "seq_magmax" in arms:
            mm_rg = arms["seq_magmax"]["regimes"]
            refs["seq_mm_ncm"].append((mm_rg.get("ncm") or mm_rg["raw"])["paired"]["macro_f1"] * 100.0)
        if "seq_lmnar" in arms and "zero_mnar" in arms["seq_lmnar"].get("regimes", {}):
            refs["lmnar_css"].append(arms["seq_lmnar"]["regimes"]["zero_mnar"]["paired"]["macro_f1"] * 100.0)
        if "mg_clip" in arms:
            refs["mg_clip"].append(arms["mg_clip"]["regimes"]["raw"]["paired"]["macro_f1"] * 100.0)
        if "pal_rls" in arms:
            refs["pal_rls"].append(arms["pal_rls"]["regimes"]["raw"]["paired"]["macro_f1"] * 100.0)
        if "joint_oracle" in arms:
            jn_rg = arms["joint_oracle"]["regimes"]
            refs["joint_ncm"].append((jn_rg.get("ncm") or jn_rg["raw"])["paired"]["macro_f1"] * 100.0)
    if not verified_protos:
        return None
    is_complete_4 = len(verified_protos) == 4 and set(verified_protos) == {"P1", "P2", "P3", "P4"}
    cov = f"{len(verified_protos)}/4 protocol ({','.join(verified_protos)})"
    avg = lambda xs: (round(sum(xs) / len(xs), 4) if (is_complete_4 and xs) else None)
    return {
        "dataset": ds, "backbone": bb, "n_protocols": len(verified_protos),
        "coverage": cov, "is_complete_4_protocols": is_complete_4,
        "per_protocol": per_proto, "cell_provenance_ledger": ledger,
        "raw": avg(vals["raw"]), "gr_clip": avg(vals["gr_clip"]), "unlab_center": avg(vals["unlab_center"]),
        "ncm": avg(vals["ncm"]), "oas_lda": avg(vals["oas_lda"]),
        "cal_bias": avg(vals["cal_bias"]), "css_ct": avg(vals["zero_mnar"]),
        "v3_cal": avg(v3["cal_bias"]), "v3_css": avg(v3["zero_mnar"]),
        "wins": (wins if is_complete_4 else None), **{k: avg(v) for k, v in refs.items()},
    }


def write_ecosystem_master_summary(out_root: Path) -> Path:
    """Aggregate 4-dataset x 2-backbone x 4-protocol dev & test results into ICCV master tables."""
    master_data: dict[str, Any] = {"dev": [], "test": [], "unverified_artifacts": []}
    for sp, fname in (("dev", "ICCV_PROTOCOL_RESULTS.json"), ("test", "ICCV_PROTOCOL_TEST_RESULTS.json")):
        for ds in ("crisismmd", "dmd", "incidents_vqa", "disaster_m3"):
            for bb in ("clip_b16", "siglip_b16"):
                bdir = "clip_same_bank" if bb == "clip_b16" else "siglip_same_bank"
                sdir = (out_root / bdir) if (ds == "crisismmd" and (out_root / bdir).is_dir()) else (out_root / ds / bdir)
                row = _extract_group_stats(sdir, ds, bb, sp, fname, master_data["unverified_artifacts"])
                if row is not None:
                    master_data[sp].append(row)

    md_lines = ["# ICCV 4-Benchmark Multi-Altitude Ecosystem Master Summary (`CSS-CT` v4)\n"]
    tex_lines = ["% Auto-generated 4-benchmark ICCV Master Booktabs Table", "\\begin{tabular}{lllrrrrrrrrrrrr}", "\\toprule", "Split / Dataset & Backbone & Coverage & Raw & +GR & +NCM & +OAS & +cal & **CSS-CT** & TSV+CSS & SeqMM+NCM & MG-CLIP & PAL-RLS & Joint+NCM \\\\", "\\midrule"]
    for sp in ("test", "dev"):
        rows = master_data[sp]
        if not rows:
            continue
        md_lines.append(f"## Split: `{sp}` ({'Confirmatory Frozen Test' if sp == 'test' else 'Validation Dev'})\n")
        md_lines.append("| Dataset | Backbone | Coverage | Raw | +GR-CLIP | +NCM (0 D_cal) | +OAS-LDA (0 D_cal) | +cal (100% D_cal) | **CSS-CT (0 D_cal)** | 3-View (+cal -> CSS) | Wins (vs Raw / NCM / cal) | TSV+CSS | SeqMM+NCM | LMNAR+CSS | MG-CLIP | PAL-RLS | Joint+NCM |")
        md_lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            w = r["wins"]
            w_str = f"{w['raw']}/{w['tot']} · {w['ncm']}/{w['tot']} · {w['cal_bias']}/{w['tot']}" if isinstance(w, dict) and w.get("tot") else "--"
            css_md = f"**{_fm(r['css_ct'])}**" if r["css_ct"] is not None else "--"
            v3_md = f"{_fm(r['v3_cal'])} -> **{_fm(r['v3_css'])}**" if r["v3_css"] is not None else "--"
            md_lines.append(
                f"| `{r['dataset']}` | `{r['backbone']}` | {r['coverage']} | {_fm(r['raw'])} | {_fm(r['gr_clip'])} | {_fm(r['ncm'])} | {_fm(r['oas_lda'])} | {_fm(r['cal_bias'])} | {css_md} | "
                f"{v3_md} | {w_str} | {_fm(r['tsvm_css'])} | {_fm(r['seq_mm_ncm'])} | {_fm(r['lmnar_css'])} | {_fm(r['mg_clip'])} | {_fm(r['pal_rls'])} | {_fm(r['joint_ncm'])} |"
            )
            ds_tex, bb_tex, cov_tex = r["dataset"].replace("_", "\\_"), r["backbone"].replace("_", "\\_"), r["coverage"].replace("_", "\\_")
            css_tex = f"\\textbf{{{_fm(r['css_ct'])}}}" if r["css_ct"] is not None else "--"
            tex_lines.append(
                f"{sp}:\\texttt{{{ds_tex}}} & \\texttt{{{bb_tex}}} & {cov_tex} & {_fm(r['raw'])} & {_fm(r['gr_clip'])} & {_fm(r['ncm'])} & {_fm(r['oas_lda'])} & {_fm(r['cal_bias'])} & {css_tex} & {_fm(r['tsvm_css'])} & {_fm(r['seq_mm_ncm'])} & {_fm(r['mg_clip'])} & {_fm(r['pal_rls'])} & {_fm(r['joint_ncm'])} \\\\"
            )
        md_lines.append("")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    md_text = "\n".join(md_lines) + "\n"
    if "$" in md_text:
        raise AssertionError("Forbidden dollar character detected in ICCV_ECOSYSTEM_MASTER_SUMMARY.md")
    md_path = out_root / "ICCV_ECOSYSTEM_MASTER_SUMMARY.md"
    md_path.write_text(md_text, encoding="utf8")
    (out_root / "ICCV_ECOSYSTEM_MASTER_TABLE.tex").write_text("\n".join(tex_lines), encoding="utf8")
    write_json_atomic(out_root / "ICCV_ECOSYSTEM_MASTER_RESULTS.json", master_data)
    return md_path
