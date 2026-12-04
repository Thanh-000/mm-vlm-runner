"""Ecosystem-wide 4-dataset x 2-backbone x 4-protocol master summary builder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mnarm.core import write_json_atomic
from mnarm.core.determinism import comparison_mismatches
from mnarm.methods import ALL_MERGE_METHODS
from mnarm.runners.provenance_audit import verify_v4_protocol_artifact

_REGIMES = ("raw", "gr_clip", "unlab_center", "ncm", "oas_lda", "cal_bias", "zero_mnar")


def _fm(v: float | None) -> str:
    return f"{float(v):.2f}" if (isinstance(v, (int, float)) and math.isfinite(float(v))) else "--"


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


def _proto_subset_cell(
    proto_records: dict[str, dict[str, Any]], arm: str, reg: str, protos: tuple[str, ...],
    metric: str = "macro_f1", *, stream_ok: bool = True,
) -> tuple[float | None, str, dict[str, str]]:
    p_vals: dict[str, float] = {}
    for p in protos:
        rec = proto_records.get(p)
        if not rec:
            continue
        rg = rec.get("arms", {}).get(arm, {}).get("regimes", {}).get(reg)
        if not isinstance(rg, dict):
            continue
        raw_v = rg.get("summary", {}).get("view3_mean_f1") if metric == "view3" else rg.get("paired", {}).get(metric)
        if raw_v is not None and math.isfinite(float(raw_v)):
            p_vals[p] = float(raw_v) * 100.0
    n_req = len(protos)
    cov = f"{len(p_vals)}/{n_req} protocol ({','.join(p_vals)})"
    rids = {p: str((proto_records[p].get("provenance") or {}).get("run_id", "")) for p in p_vals}
    valid = stream_ok and len(p_vals) == n_req and len(set(rids.values()) - {""}) == n_req
    return (round(sum(p_vals.values()) / float(n_req), 4) if valid else None), cov, (rids if valid else {})


def _four_proto_cell(
    proto_records: dict[str, dict[str, Any]], arm: str, reg: str, metric: str = "macro_f1", *, stream_ok: bool = True,
) -> tuple[float | None, str, dict[str, str]]:
    return _proto_subset_cell(proto_records, arm, reg, ("P1", "P2", "P3", "P4"), metric, stream_ok=stream_ok)


def _row_recipe_sig(proto_records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rec = next(iter(proto_records.values()))
    cfg, pv = rec.get("config", {}), rec.get("provenance") or {}
    seed_v = cfg.get("seed")
    return {
        "git_commit": pv.get("git_commit"),
        "code_tree_sha256": pv.get("code_tree_sha256"),
        "turbo_kernels": pv.get("turbo_kernels", False),
        "amp_dtype": pv.get("amp_dtype"),
        "gpu_name": pv.get("gpu_name"),
        "svd_device": pv.get("svd_device"),
        "torch_version": pv.get("torch_version"),
        "effective_use_amp": pv.get("effective_use_amp"),
        "optimizer_batch_policy": pv.get("optimizer_batch_policy"),
        "seed": seed_v,
        "split_seed": seed_v if cfg.get("split_seed") is None else cfg.get("split_seed"),
        "class_order_seed": 11 if cfg.get("class_order_seed") is None else int(cfg["class_order_seed"]),
        "mnar_missing_rate": round(float(cfg.get("mnar_missing_rate", 1.0)), 8),
        "text_source_mode": str(cfg.get("text_source_mode", "annotated_report")),
        "epochs": cfg.get("epochs"),
        "lr": round(float(cfg["lr"]), 12) if cfg.get("lr") is not None else None,
        "lora_rank": cfg.get("lora_rank"),
        "lora_alpha": cfg.get("lora_alpha"),
        "weight_decay": round(float(cfg["weight_decay"]), 12) if cfg.get("weight_decay") is not None else None,
        "shrinkage": str(cfg.get("shrinkage", "oas")),
    }


def _extract_group_stats(
    sdir: Path, ds: str, bb: str, sp: str, fname: str, unv_out: list[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    p_jsons = [(p, sdir / f"{bb}_{p.lower()}" / fname) for p in ("P1", "P2", "P3", "P4") if (sdir / f"{bb}_{p.lower()}" / fname).is_file()]
    if not p_jsons:
        return None, None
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
            arm_k: {rk: round(float(rv["paired"]["macro_f1"]) * 100.0, 4) for rk, rv in arec.get("regimes", {}).items()
                    if isinstance(rv, dict) and rv.get("paired", {}).get("macro_f1") is not None and math.isfinite(float(rv["paired"]["macro_f1"]))}
            for arm_k, arec in res.get("arms", {}).items()
        }
    if not proto_records:
        return None, None

    mismatches = comparison_mismatches(proto_records.values())
    stream_ok = not mismatches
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
            elif files_4 and not cov_m.startswith("4/4"):
                partial_methods.add(f"{arm}:{rg}={cov_m.split()[0]}")

    present_merge = [m for m in ALL_MERGE_METHODS if any(m in proto_records[p].get("arms", {}) for p in proto_records)]

    def _pool(rg: str, metric: str = "macro_f1", protos: tuple[str, ...] = ("P1", "P2", "P3", "P4")) -> float | None:
        if not (stream_ok and present_merge and all(p in proto_records for p in protos)):
            return None
        vals_m = [_proto_subset_cell(proto_records, m, rg, protos, metric, stream_ok=stream_ok)[0] for m in present_merge]
        return round(sum(vals_m) / len(vals_m), 4) if all(v is not None for v in vals_m) else None

    wins: dict[str, int] | None = None
    comparisons = dict.fromkeys(("raw", "gr_clip", "ncm", "cal_bias"), 0)
    if files_4 and stream_ok and present_merge and all(_four_proto_cell(proto_records, m, "zero_mnar", stream_ok=stream_ok)[0] is not None for m in present_merge):
        w = {"raw": 0, "gr_clip": 0, "ncm": 0, "cal_bias": 0, "tot": 0}
        for p in ("P1", "P2", "P3", "P4"):
            for m in present_merge:
                rg = proto_records[p]["arms"][m]["regimes"]
                zp = rg["zero_mnar"]["paired"]["macro_f1"]
                if not math.isfinite(float(zp)):
                    continue
                w["tot"] += 1
                for wk in comparisons:
                    score = rg.get(wk, {}).get("paired", {}).get("macro_f1")
                    if score is not None and math.isfinite(float(score)):
                        comparisons[wk] += 1
                        w[wk] += int(zp > score)
        wins = w

    def _ref(arm: str, rg: str) -> float | None:
        return per_method_p1_p4.get(arm, {}).get(rg)

    is_complete_4 = bool(files_4 and stream_ok and not partial_methods)
    p_list = [p for p in ("P1", "P2", "P3", "P4") if p in proto_records]
    cov = f"{len(p_list)}/4 protocol ({','.join(p_list)})"
    if files_4 and not is_complete_4:
        tag = ("different " + ", ".join(mismatches)) if mismatches else f"partial: {','.join(sorted(partial_methods)[:4])}"
        cov = f"4/4 files ({','.join(p_list)}; {tag})"
    row = {
        "dataset": ds, "backbone": bb, "n_protocols": len(p_list), "coverage": cov,
        "n_merge_methods": len(present_merge), "full_merge_suite": len(present_merge) == len(ALL_MERGE_METHODS),
        "files_complete_4_protocols": files_4, "is_complete_4_protocols": is_complete_4,
        "stream_homogeneous": stream_ok, "mismatched_fields": mismatches, "partial_methods": sorted(partial_methods),
        "per_protocol": per_proto, "per_method_p1_p4": per_method_p1_p4,
        "method_coverage": method_coverage, "four_proto_provenance": four_proto_prov,
        "cell_provenance_ledger": ledger,
        "raw": _pool("raw"), "gr_clip": _pool("gr_clip"), "unlab_center": _pool("unlab_center"),
        "ncm": _pool("ncm"), "oas_lda": _pool("oas_lda"), "cal_bias": _pool("cal_bias"),
        "css_ct": _pool("zero_mnar"), "p12_css": _pool("zero_mnar", protos=("P1", "P2")),
        "p34_css": _pool("zero_mnar", protos=("P3", "P4")), "v3_cal": _pool("cal_bias", "view3"), "v3_css": _pool("zero_mnar", "view3"),
        "wins": wins, "win_denominators": comparisons if wins else None, "tsvm_css": _ref("tsvm", "zero_mnar"),
        "seq_mm_ncm": _ref("seq_magmax", "ncm"), "lmnar_css": _ref("seq_lmnar", "zero_mnar"),
        "mg_clip": _ref("mg_clip", "raw"), "pal_rls": _ref("pal_rls", "raw"),
        "joint_ncm": _ref("joint_oracle", "ncm"), "joint_css": _ref("joint_oracle", "zero_mnar"),
    }
    return row, _row_recipe_sig(proto_records)


def write_ecosystem_master_summary(out_root: Path, *, splits: tuple[str, ...] = ("dev", "test")) -> Path:
    """Aggregate 4-dataset x 2-backbone x 4-protocol dev/test results into ICCV master tables."""
    sel_splits = tuple(sp for sp in ("dev", "test") if sp in set(splits)) or ("dev",)
    master_data: dict[str, Any] = {"dev": [], "test": [], "unverified_artifacts": [], "cross_row_mismatches": {}}
    for sp, fname in (("dev", "ICCV_PROTOCOL_RESULTS.json"), ("test", "ICCV_PROTOCOL_TEST_RESULTS.json")):
        if sp not in sel_splits:
            continue
        sigs: list[dict[str, Any]] = []
        for ds in ("crisismmd", "dmd", "incidents_vqa", "disaster_m3"):
            for bb in ("clip_b16", "siglip_b16"):
                bdir = "clip_same_bank" if bb == "clip_b16" else "siglip_same_bank"
                sdir = (out_root / bdir) if (ds == "crisismmd" and (out_root / bdir).is_dir()) else (out_root / ds / bdir)
                row, sig = _extract_group_stats(sdir, ds, bb, sp, fname, master_data["unverified_artifacts"])
                if row is not None:
                    master_data[sp].append(row)
                    if sig is not None:
                        sigs.append(sig)
        if len(sigs) >= 2:
            keys = sorted(set().union(*(s.keys() for s in sigs)))
            master_data["cross_row_mismatches"][sp] = [k for k in keys if any(s.get(k) != sigs[0].get(k) for s in sigs[1:])]
        else:
            master_data["cross_row_mismatches"][sp] = []

    md_lines = [
        "# ICCV 4-Benchmark Multi-Altitude Ecosystem Master Summary (`CSS-CT` v4)\n",
        "> Note: `P1/P2` (Delayed Completion) and `P3/P4` (Persistent MNAR) are shown separately alongside `All P1-P4`. "
        "`Wins` counts dependent `(merger, protocol)` pairs on a single seed over one shared bank (descriptive count, not independent tests).\n",
    ]
    tex_blocks: list[str] = ["% Auto-generated 4-benchmark ICCV Master Booktabs Table (split-separated)"]
    for sp in ("test", "dev"):
        rows = master_data[sp]
        sp_tex_p = out_root / f"ICCV_ECOSYSTEM_MASTER_TABLE_{sp.upper()}.tex"
        if sp not in sel_splits or not rows:
            sp_tex_p.unlink(missing_ok=True)
            continue
        md_lines.append(f"## Split: `{sp}` ({'Confirmatory Frozen Test' if sp == 'test' else 'Validation Dev'})\n")
        x_mism = master_data["cross_row_mismatches"].get(sp) or []
        if x_mism:
            md_lines.append(f"> [WARN] Cross-row recipe differences in `{sp}`: `{', '.join(x_mism)}`.\n")
        md_lines.append("| Dataset | Backbone | Coverage | Raw | +GR-CLIP | +NCM (0 D_cal) | +OAS-LDA (0 D_cal) | +cal (100% D_cal) | **CSS-CT (0 D_cal)** | P1/P2 CSS | P3/P4 CSS | 3-View (+cal -> CSS) | Wins (vs Raw / NCM / cal) | TSV+CSS | SeqMM+NCM | LMNAR+CSS | MG-CLIP | PAL-RLS | Joint+NCM | Joint+CSS |")
        md_lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        tex_hdr_cols = [
            "Dataset", "Backbone", "Coverage", "Raw", "+GR", "+NCM", "+OAS", "+cal",
            "\\textbf{CSS-CT}", "P1/P2", "P3/P4", "TSV+CSS", "SeqMM+NCM", "MG-CLIP",
            "PAL-RLS", "Joint+NCM", "Joint+CSS",
        ]
        tex_col_spec = "lll" + "r" * (len(tex_hdr_cols) - 3)
        tex_sp = [
            f"% Split: {sp}",
            f"\\begin{{tabular}}{{{tex_col_spec}}}",
            "\\toprule",
            " & ".join(tex_hdr_cols) + " \\\\",
            "\\midrule",
        ]
        for r in rows:
            w, den = r["wins"], r["win_denominators"]
            w_str = " · ".join(
                (f"{w[k]}/{den[k]}" if den[k] else "--") + (f" ({den[k]}/{w['tot']} pairs)" if den[k] < w["tot"] else "")
                for k in ("raw", "ncm", "cal_bias")
            ) if den else "--"
            css_md = f"**{_fm(r['css_ct'])}**" if _fm(r["css_ct"]) != "--" else "--"
            v3_md = f"{_fm(r['v3_cal'])} -> **{_fm(r['v3_css'])}**" if _fm(r["v3_css"]) != "--" else "--"
            cov_disp = r["coverage"] + ("" if r.get("full_merge_suite", True) else " (subset)")
            md_lines.append(
                f"| `{r['dataset']}` | `{r['backbone']}` | {cov_disp} | {_fm(r['raw'])} | {_fm(r['gr_clip'])} | {_fm(r['ncm'])} | {_fm(r['oas_lda'])} | {_fm(r['cal_bias'])} | {css_md} | "
                f"{_fm(r['p12_css'])} | {_fm(r['p34_css'])} | {v3_md} | {w_str} | {_fm(r['tsvm_css'])} | {_fm(r['seq_mm_ncm'])} | {_fm(r['lmnar_css'])} | {_fm(r['mg_clip'])} | {_fm(r['pal_rls'])} | {_fm(r['joint_ncm'])} | {_fm(r['joint_css'])} |"
            )
            ds_tex, bb_tex, cov_tex = r["dataset"].replace("_", "\\_"), r["backbone"].replace("_", "\\_"), cov_disp.replace("_", "\\_")
            css_tex = f"\\textbf{{{_fm(r['css_ct'])}}}" if _fm(r["css_ct"]) != "--" else "--"
            tex_sp.append(
                f"\\texttt{{{ds_tex}}} & \\texttt{{{bb_tex}}} & {cov_tex} & {_fm(r['raw'])} & {_fm(r['gr_clip'])} & {_fm(r['ncm'])} & {_fm(r['oas_lda'])} & {_fm(r['cal_bias'])} & {css_tex} & {_fm(r['p12_css'])} & {_fm(r['p34_css'])} & {_fm(r['tsvm_css'])} & {_fm(r['seq_mm_ncm'])} & {_fm(r['mg_clip'])} & {_fm(r['pal_rls'])} & {_fm(r['joint_ncm'])} & {_fm(r['joint_css'])} \\\\"
            )
        tex_sp.extend(["\\bottomrule", "\\end{tabular}", ""])
        sp_tex_p.write_text("\n".join(tex_sp), encoding="utf8")
        tex_blocks.extend(tex_sp)
        md_lines.append("")
    md_text = "\n".join(md_lines) + "\n"
    if "$" in md_text:
        raise AssertionError("Forbidden dollar character detected in ICCV_ECOSYSTEM_MASTER_SUMMARY.md")
    md_path = out_root / "ICCV_ECOSYSTEM_MASTER_SUMMARY.md"
    md_path.write_text(md_text, encoding="utf8")
    (out_root / "ICCV_ECOSYSTEM_MASTER_TABLE.tex").write_text("\n".join(tex_blocks), encoding="utf8")
    write_json_atomic(out_root / "ICCV_ECOSYSTEM_MASTER_RESULTS.json", master_data)
    return md_path
