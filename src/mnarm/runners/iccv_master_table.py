"""Ecosystem-wide 4-dataset x 2-backbone x 4-protocol master summary builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mnarm.core import write_json_atomic
from mnarm.methods import ALL_MERGE_METHODS
from mnarm.runners.provenance_audit import verify_v4_protocol_artifact

_REGIMES = ("raw", "gr_clip", "unlab_center", "ncm", "oas_lda", "cal_bias", "zero_mnar")


def _fm(v: float | None) -> str:
    return f"{v:.2f}" if v is not None else "--"


def _verify_protocol_json(
    jp: Path, sp: str, unv_out: list[str], *, ds: str, bb: str, p_name: str,
) -> dict[str, Any] | None:
    res = json.loads(jp.read_text(encoding="utf8"))
    lk_p = jp.parent / "RUN_LOCK.json"
    lk = json.loads(lk_p.read_text(encoding="utf8")) if lk_p.is_file() else None
    rel_tag = Path(ds) / jp.parent.parent.name / jp.parent.name / jp.name
    errs = verify_v4_protocol_artifact(
        res, lk, expected_split=sp, rel_path=rel_tag,
        expected_dataset=ds, expected_backbone=bb, expected_protocol=p_name,
    )
    if errs:
        unv_out.append(f"{jp.as_posix()}:{','.join(errs)}")
        return None
    return res


def _four_proto_cell(
    proto_records: dict[str, dict[str, Any]], arm: str, reg: str, metric: str = "macro_f1", *, stream_ok: bool = True,
) -> tuple[float | None, str, dict[str, str]]:
    p_vals: dict[str, float] = {}
    for p in ("P1", "P2", "P3", "P4"):
        rec = proto_records.get(p)
        if not rec:
            continue
        rg = rec.get("arms", {}).get(arm, {}).get("regimes", {}).get(reg)
        if not isinstance(rg, dict):
            continue
        raw_v = rg.get("summary", {}).get("view3_mean_f1") if metric == "view3" else rg.get("paired", {}).get("macro_f1")
        if raw_v is not None:
            p_vals[p] = float(raw_v) * 100.0
    cov = f"{len(p_vals)}/4 protocol ({','.join(p_vals)})"
    rids = {p: str((proto_records[p].get("provenance") or {}).get("run_id", "")) for p in p_vals}
    valid = stream_ok and len(p_vals) == 4 and len(set(rids.values()) - {""}) == 4
    return (round(sum(p_vals.values()) / 4.0, 4) if valid else None), cov, (rids if valid else {})


def _extract_group_stats(
    sdir: Path, ds: str, bb: str, sp: str, fname: str, unv_out: list[str],
) -> dict[str, Any] | None:
    p_jsons = [(p, sdir / f"{bb}_{p.lower()}" / fname) for p in ("P1", "P2", "P3", "P4") if (sdir / f"{bb}_{p.lower()}" / fname).is_file()]
    if not p_jsons:
        return None
    proto_records: dict[str, dict[str, Any]] = {}
    per_proto: dict[str, Any] = {}
    ledger: dict[str, dict[str, Any]] = {}
    seen_rids, seen_fps, seen_shas = set(), set(), set()

    for p_name, jp in p_jsons:
        res = _verify_protocol_json(jp, sp, unv_out, ds=ds, bb=bb, p_name=p_name)
        if res is None:
            continue
        pv = res.get("provenance") or {}
        rid, fp, s_sha = pv.get("run_id"), pv.get("run_fingerprint"), pv.get("stage_contract_sha256")
        if (rid and rid in seen_rids) or (fp and fp in seen_fps) or (s_sha and s_sha in seen_shas):
            unv_out.append(f"{jp.as_posix()}:duplicate_run_across_protocols")
            continue
        if rid:
            seen_rids.add(rid)
        if fp:
            seen_fps.add(fp)
        if s_sha:
            seen_shas.add(s_sha)
        proto_records[p_name] = res
        ledger[p_name] = {k: pv.get(k) for k in ("run_id", "run_fingerprint", "git_commit", "code_tree_sha256")} | {"path": jp.as_posix()}
        per_proto[p_name] = {
            arm_k: {rk: round(rv["paired"]["macro_f1"] * 100.0, 4) for rk, rv in arec.get("regimes", {}).items() if isinstance(rv, dict) and "paired" in rv}
            for arm_k, arec in res.get("arms", {}).items()
        }
    if not proto_records:
        return None

    sigs = {
        (
            r.get("config", {}).get("seed"),
            r.get("config", {}).get("class_order_seed", r.get("config", {}).get("seed")),
            round(float(r.get("config", {}).get("mnar_missing_rate", 1.0)), 8),
            (r.get("provenance") or {}).get("dataset_manifest_sha256"),
            (r.get("provenance") or {}).get("git_commit"),
            (r.get("provenance") or {}).get("code_tree_sha256"),
        )
        for r in proto_records.values()
    }
    stream_ok = len(sigs) == 1
    files_4 = len(proto_records) == 4 and set(proto_records) == {"P1", "P2", "P3", "P4"}
    all_arms = sorted({a for r in proto_records.values() for a in r.get("arms", {})})
    per_method_p1_p4: dict[str, dict[str, float | None]] = {}
    method_coverage: dict[str, str] = {}
    four_proto_prov: dict[str, dict[str, str]] = {}
    partial_methods: set[str] = set()
    for arm in all_arms:
        for rg in _REGIMES:
            if not any(rg in proto_records[p].get("arms", {}).get(arm, {}).get("regimes", {}) for p in proto_records):
                continue
            v4, cov_m, rids_m = _four_proto_cell(proto_records, arm, rg, stream_ok=stream_ok)
            per_method_p1_p4.setdefault(arm, {})[rg] = v4
            method_coverage[f"{arm}:{rg}:macro_f1"] = cov_m
            if rids_m:
                four_proto_prov[f"{arm}:{rg}:macro_f1"] = rids_m
            elif files_4:
                partial_methods.add(f"{arm}:{rg}={cov_m.split()[0]}")

    present_merge = [m for m in ALL_MERGE_METHODS if any(m in proto_records[p].get("arms", {}) for p in proto_records)]
    def _pool(rg: str, metric: str = "macro_f1") -> float | None:
        if not (files_4 and stream_ok and present_merge):
            return None
        vals_m = [_four_proto_cell(proto_records, m, rg, metric, stream_ok=stream_ok)[0] for m in present_merge]
        return round(sum(vals_m) / len(vals_m), 4) if all(v is not None for v in vals_m) else None

    wins: dict[str, int] | None = None
    if files_4 and stream_ok and present_merge and all(_four_proto_cell(proto_records, m, "zero_mnar", stream_ok=stream_ok)[0] is not None for m in present_merge):
        w = {"raw": 0, "gr_clip": 0, "ncm": 0, "cal_bias": 0, "tot": 0}
        for p in ("P1", "P2", "P3", "P4"):
            for m in present_merge:
                rg = proto_records[p]["arms"][m]["regimes"]
                zp = rg["zero_mnar"]["paired"]["macro_f1"]
                w["tot"] += 1
                for wk in ("raw", "gr_clip", "ncm", "cal_bias"):
                    if wk in rg and zp > rg[wk]["paired"]["macro_f1"]:
                        w[wk] += 1
        wins = w

    def _ref(arm: str, rg: str, fb_raw: bool = False) -> float | None:
        val, cov_r, _ = _four_proto_cell(proto_records, arm, rg, stream_ok=stream_ok)
        if val is None and fb_raw and cov_r.startswith("0/4"):
            return _four_proto_cell(proto_records, arm, "raw", stream_ok=stream_ok)[0]
        return val

    is_complete_4 = bool(files_4 and stream_ok and not partial_methods)
    p_list = [p for p in ("P1", "P2", "P3", "P4") if p in proto_records]
    cov = f"{len(p_list)}/4 protocol ({','.join(p_list)})"
    if files_4 and not is_complete_4:
        tag = f"partial: {','.join(sorted(partial_methods)[:4])}" if partial_methods else "inhomogeneous_stream"
        cov = f"4/4 files ({','.join(p_list)}; {tag})"
    return {
        "dataset": ds, "backbone": bb, "n_protocols": len(p_list), "coverage": cov,
        "files_complete_4_protocols": files_4, "is_complete_4_protocols": is_complete_4,
        "stream_homogeneous": stream_ok, "partial_methods": sorted(partial_methods),
        "per_protocol": per_proto, "per_method_p1_p4": per_method_p1_p4,
        "method_coverage": method_coverage, "four_proto_provenance": four_proto_prov,
        "cell_provenance_ledger": ledger,
        "raw": _pool("raw"), "gr_clip": _pool("gr_clip"), "unlab_center": _pool("unlab_center"),
        "ncm": _pool("ncm"), "oas_lda": _pool("oas_lda"), "cal_bias": _pool("cal_bias"),
        "css_ct": _pool("zero_mnar"), "v3_cal": _pool("cal_bias", "view3"), "v3_css": _pool("zero_mnar", "view3"),
        "wins": wins, "tsvm_css": _ref("tsvm", "zero_mnar"),
        "seq_mm_ncm": _ref("seq_magmax", "ncm", fb_raw=True), "lmnar_css": _ref("seq_lmnar", "zero_mnar"),
        "mg_clip": _ref("mg_clip", "raw"), "pal_rls": _ref("pal_rls", "raw"),
        "joint_ncm": _ref("joint_oracle", "ncm", fb_raw=True),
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
