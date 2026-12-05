"""Piece 4: Native-Architecture Official RebQ (PromptedVilt) multi-seed & head-to-head aggregator."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from mnarm.runners.iccv_supp_fmt import cell_val, collect_proto_jsons, fmt_f, fmt_ms, mean_std

H2H_TRACKS: tuple[tuple[str, str, str], ...] = (
    ("opcm", "zero_mnar", "OPCM + CSS-CT"),
    ("opcm_val_a", "zero_mnar", "OPCM (val-a) + CSS-CT"),
    ("tsvm", "zero_mnar", "TSV-M + CSS-CT"),
    ("theta0_frozen", "zero_mnar", "Frozen theta0 + CSS-CT"),
    ("mg_clip_verbatim", "raw", "MG-CLIP Verbatim"),
    ("ranpac", "raw", "RanPAC"),
    ("fecam", "raw", "FeCAM"),
)


def _verify_rebq_doc(
    p: Path, split_mode: str, expected_seed: int | None = None, expected_rate_pct: int | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    lk_p = p.parent / "RUN_LOCK.json"
    if not lk_p.is_file():
        return None, f"{p.as_posix()}:missing_run_lock"
    try:
        lk = json.loads(lk_p.read_text(encoding="utf8"))
        doc = json.loads(p.read_text(encoding="utf8"))
    except Exception:
        return None, f"{p.as_posix()}:invalid_json"
    if doc.get("schema") != "mnarm-iccv-rebq-v1" or str(doc.get("split")) != split_mode:
        return None, f"{p.as_posix()}:schema_or_split_mismatch"
    if lk.get("status") != "completed" or split_mode not in (lk.get("completed_splits") or []):
        return None, f"{p.as_posix()}:lock_not_completed"
    if split_mode == "test" and not bool(lk.get("allow_test")):
        return None, f"{p.as_posix()}:lock_test_disallowed"
    pv = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
    dh = lk.get("dataset_hashes") if isinstance(lk.get("dataset_hashes"), dict) else {}
    if not lk.get("run_id") or pv.get("run_id") != lk.get("run_id"):
        return None, f"{p.as_posix()}:run_id_mismatch"
    if not dh.get("dataset_manifest_sha256") or not dh.get("stage_contract_sha256"):
        return None, f"{p.as_posix()}:missing_contract_hashes"
    cfg = doc.get("config") if isinstance(doc.get("config"), dict) else (pv.get("config") if isinstance(pv.get("config"), dict) else {})
    if expected_seed is not None and int(cfg.get("seed", -1)) != int(expected_seed):
        return None, f"{p.as_posix()}:seed_mismatch"
    if expected_rate_pct is not None:
        r_val = float(cfg.get("mnar_missing_rate", 1.0))
        if not math.isclose(r_val, expected_rate_pct / 100.0, rel_tol=0.0, abs_tol=1e-6):
            return None, f"{p.as_posix()}:rate_mismatch"
    return doc, None


def _rebq_metric(doc: dict[str, Any], field: str) -> float | None:
    blk = doc.get("arms", {}).get("rebq_vilt", {}).get("regimes", {}).get("raw")
    if not isinstance(blk, dict):
        return None
    if field == "view3":
        v = (blk.get("summary") or {}).get("view3_mean_f1")
    elif field == "early_recall":
        v = (blk.get("paired") or {}).get("early_recall")
    else:
        v = (blk.get(field) or {}).get("macro_f1")
    return (100.0 * float(v)) if v is not None else None


def summarize_piece4_rebq(supp_root: Path, out_dir: Path, *, split_mode: str = "dev") -> dict[str, Any]:
    """Summarize lock-verified native PromptedVilt RebQ across multi-seed & sweep with matched head-to-head."""
    fname = "ICCV_REBQ_TEST_RESULTS.json" if split_mode == "test" else "ICCV_REBQ_RESULTS.json"
    ms_root = supp_root / "multiseed"
    sw_root = supp_root / "mnar_sweep"
    unverified: list[str] = []
    cells: dict[tuple[int, str, str], dict[str, Any]] = {}
    if ms_root.is_dir():
        for sd in sorted(p for p in ms_root.glob("*/seed_*") if p.is_dir()):
            m = re.match(r"seed_(\d+)$", sd.name)
            if not m:
                continue
            s_id = int(m.group(1))
            for p in sorted(sd.rglob(fname)):
                doc, err = _verify_rebq_doc(p, split_mode, expected_seed=s_id)
                if err is not None or doc is None:
                    if err:
                        unverified.append(err)
                    continue
                ds_n = str(doc.get("dataset", sd.parent.name))
                pr_n = str(doc.get("protocol", "")).upper()
                cells[(s_id, ds_n, pr_n)] = doc

    sweep_by_rate: dict[int, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    if sw_root.is_dir():
        for rd in sorted(sw_root.glob("*/rho_*")):
            m = re.match(r"rho_(\d+)$", rd.name)
            if not m:
                continue
            r_pct = int(m.group(1))
            for p in sorted(rd.rglob(fname)):
                doc, err = _verify_rebq_doc(p, split_mode, expected_rate_pct=r_pct)
                if err is not None or doc is None:
                    if err:
                        unverified.append(err)
                    continue
                ds_n = str(doc.get("dataset", rd.parent.name))
                pr_n = str(doc.get("protocol", "")).upper()
                sweep_by_rate[r_pct][(ds_n, pr_n)] = doc

    if not cells and not sweep_by_rate and not unverified:
        return {}

    seeds = sorted({k[0] for k in cells})
    datasets = sorted({k[1] for k in cells})
    per_ds_json: dict[str, Any] = {}
    lines = [
        f"# Piece 4: Native-Architecture Official RebQ (`dandelin/vilt-b32-mlm`) Evaluation (`split={split_mode}`, n_cells={len(cells)}, seeds={seeds})\n",
        "> Official verbatim `Tree-Shu-Zhao/RebQ.pytorch` (`PromptedVilt`, 3 CODA `PromptPool`s, 2-pass MSE reconstruction, `FREEZE_LOGITS=-100`).\n",
        "| Dataset | Seeds | All P1-P4 Paired F1 | P1/P2 Paired F1 | P3/P4 Paired F1 | All P1-P4 Text / Image / 3-View F1 | P3/P4 Early Recall |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    tex_rows: list[str] = []

    def _agg_ds(ds_filter: set[str], prs: tuple[str, ...], field: str) -> tuple[float, float | None, int]:
        per_s: list[float] = []
        for s in seeds:
            vals = [_rebq_metric(cells[(s, d, pr)], field) for d in sorted(ds_filter) for pr in prs if (s, d, pr) in cells]
            vals_f = [v for v in vals if v is not None]
            if vals_f and len(vals_f) == len(ds_filter) * len(prs):
                per_s.append(sum(vals_f) / float(len(vals_f)))
        if not per_s:
            return float("nan"), None, 0
        m_v, s_v = mean_std(per_s)
        return m_v, s_v, len(per_s)

    for ds_n in [*datasets, "ALL"]:
        ds_set = set(datasets) if ds_n == "ALL" else {ds_n}
        if not ds_set:
            continue
        p_all, ps_all, n_s = _agg_ds(ds_set, ("P1", "P2", "P3", "P4"), "paired")
        p_12, ps_12, _ = _agg_ds(ds_set, ("P1", "P2"), "paired")
        p_34, ps_34, _ = _agg_ds(ds_set, ("P3", "P4"), "paired")
        t_all, _, _ = _agg_ds(ds_set, ("P1", "P2", "P3", "P4"), "text")
        i_all, _, _ = _agg_ds(ds_set, ("P1", "P2", "P3", "P4"), "image")
        v3_all, _, _ = _agg_ds(ds_set, ("P1", "P2", "P3", "P4"), "view3")
        er_34, _, _ = _agg_ds(ds_set, ("P3", "P4"), "early_recall")
        per_ds_json[ds_n] = {
            "n_complete_seeds": n_s,
            "all_paired": {"mean": round(p_all, 3) if p_all == p_all else None, "std": round(ps_all, 3) if ps_all is not None else None},
            "p12_paired": {"mean": round(p_12, 3) if p_12 == p_12 else None, "std": round(ps_12, 3) if ps_12 is not None else None},
            "p34_paired": {"mean": round(p_34, 3) if p_34 == p_34 else None, "std": round(ps_34, 3) if ps_34 is not None else None},
            "all_text": round(t_all, 3) if t_all == t_all else None,
            "all_image": round(i_all, 3) if i_all == i_all else None,
            "all_view3": round(v3_all, 3) if v3_all == v3_all else None,
            "p34_early_recall": round(er_34, 3) if er_34 == er_34 else None,
        }
        lbl_md = "**ALL (Matched)**" if ds_n == "ALL" else f"`{ds_n}`"
        lines.append(
            f"| {lbl_md} | {n_s} | {fmt_ms(p_all, ps_all)} | {fmt_ms(p_12, ps_12)} | {fmt_ms(p_34, ps_34)} | "
            f"{fmt_f(t_all)} / {fmt_f(i_all)} / {fmt_f(v3_all)} | {fmt_f(er_34)} |"
        )
        ds_esc = ds_n.replace("_", "\\_")
        ds_tex = "\\textbf{ALL}" if ds_n == "ALL" else f"\\texttt{{{ds_esc}}}"
        tex_rows.append(
            f"{ds_tex} & {fmt_ms(p_all, ps_all, True)} & {fmt_ms(p_12, ps_12, True)} & "
            f"{fmt_ms(p_34, ps_34, True)} & {fmt_f(v3_all)} & {fmt_f(er_34)} \\\\"
        )

    sb_cells: dict[tuple[int, str, str, str], dict[str, Any]] = {}
    if ms_root.is_dir() and cells:
        for sd in sorted(p for p in ms_root.glob("*/seed_*") if p.is_dir()):
            m = re.match(r"seed_(\d+)$", sd.name)
            if not m:
                continue
            s_id = int(m.group(1))
            for (ds_k, bb_k, pr_k), rec in collect_proto_jsons(sd, split_name=split_mode, expected_seed=s_id, expected_class_order_seed=s_id, raise_on_conflict=False).items():
                if bb_k in ("clip_b16", "siglip_b16"):
                    sb_cells[(s_id, ds_k, bb_k, pr_k)] = rec

    h2h_json: dict[str, Any] = {}
    if sb_cells and cells:
        lines.extend(["\n## Matched Head-to-Head: Native RebQ (`ViLT-B/32`) vs. Same-Bank Dual-Encoder v5\n", "| Backbone | Method | Matched Cells | Method Paired F1 (%) | RebQ Paired F1 (%) | Delta (Method - RebQ) |", "|---|---|---:|---:|---:|---:|"])
        for bb_k in ("clip_b16", "siglip_b16"):
            for arm_n, reg_n, lbl_n in H2H_TRACKS:
                diffs, m_vals, r_vals = [], [], []
                for (s_id, ds_k, pr_k), r_doc in sorted(cells.items()):
                    sb = sb_cells.get((s_id, ds_k, bb_k, pr_k))
                    if sb is None:
                        continue
                    mv, rv = cell_val(sb, arm_n, reg_n, "macro_f1"), _rebq_metric(r_doc, "paired")
                    if mv is not None and rv is not None:
                        m_vals.append(float(mv)); r_vals.append(float(rv)); diffs.append(float(mv) - float(rv))
                if not diffs:
                    continue
                mm, rm, dm = sum(m_vals) / len(m_vals), sum(r_vals) / len(r_vals), sum(diffs) / len(diffs)
                h2h_json[f"{bb_k}:{arm_n}:{reg_n}"] = {"n_cells": len(diffs), "method_f1": round(mm, 3), "rebq_f1": round(rm, 3), "delta": round(dm, 3)}
                lines.append(f"| `{bb_k}` | {lbl_n} | {len(diffs)} | {mm:.2f} | {rm:.2f} | {dm:+.2f} |")

    sweep_json: dict[str, Any] = {}
    if sweep_by_rate:
        rates = sorted(sweep_by_rate)
        vals_r = {}
        for r_pct in rates:
            vs = [_rebq_metric(doc, "paired") for (_, pr), doc in sweep_by_rate[r_pct].items() if pr in ("P3", "P4")]
            vs_f = [v for v in vs if v is not None]
            vals_r[str(r_pct)] = round(sum(vs_f) / len(vs_f), 3) if vs_f else None
        sweep_json = {"rates_pct": rates, "p34_paired_f1": vals_r}
        lines.extend(["\n## RebQ MNAR Severity Sweep (P3/P4 Mean Paired Macro-F1 %)\n", "| Method | " + " | ".join(f"{r}%" for r in rates) + " |", "|---|" + "|".join("---:" for _ in rates) + "|", "| `rebq_vilt:raw` | " + " | ".join(fmt_f(vals_r[str(r)]) for r in rates) + " |"])

    md = "\n".join(lines) + "\n"
    assert "$" not in md
    (out_dir / "ICCV_SUPP_PIECE4_REBQ_NATIVE.md").write_text(md, encoding="utf8")
    tex = "\n".join(["\\begin{tabular}{lrrrrr}", "\\toprule", "Dataset & All P1-P4 & P1/P2 & P3/P4 & 3-View & P3/P4 ErRec \\\\", "\\midrule", *tex_rows, "\\bottomrule", "\\end{tabular}"]) + "\n"
    assert "$" not in tex
    (out_dir / "ICCV_SUPP_PIECE4_REBQ_NATIVE.tex").write_text(tex, encoding="utf8")
    return {"split_mode": split_mode, "seeds": seeds, "n_cells": len(cells), "unverified_artifacts": unverified, "per_dataset": per_ds_json, "head_to_head": h2h_json, "mnar_sweep": sweep_json}
