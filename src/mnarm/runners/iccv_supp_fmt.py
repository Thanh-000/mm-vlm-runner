"""Split-pure collectors, formatters, and figure helpers for the ICCV supplementary suite."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mnarm.eval.iccv_figures import _configure_style, _save_pair
from mnarm.runners.protocol_validation import class_order_seed_used, verify_v4_protocol_artifact
from mnarm.core.determinism import comparison_mismatches
from mnarm.runners.iccv_contrasts import aggregate_within_stream_contrasts, cell_val, mean_std

SUPP_ARMS = (
    "opcm", "knots", "tsvm", "dc_lora", "iso_c", "magmax",
    "theta0_frozen", "seq_ft", "seq_magmax", "seq_tower_ce", "seq_lmnar", "seq_replay256",
    "mg_clip", "pal_rls", "joint_oracle",
)
SUPP_CHECK_REGIMES = ("raw", "ncm", "cal_bias", "zero_mnar")
SWEEP_TRACKS = (
    ("opcm", "zero_mnar", "OPCM + CSS-CT (Ours)", "^", "#0072B2", 2.4),
    ("tsvm", "zero_mnar", "TSV-M + CSS-CT (Ours)", "s", "#009E73", 2.2),
    ("mean", "zero_mnar", "Mean + CSS-CT", "h", "#1B9E77", 1.9),
    ("theta0_frozen", "zero_mnar", "Frozen theta0 + CSS-CT", "*", "#666666", 1.9),
    ("tsvm", "ncm", "TSV-M + NCM (0-label)", "o", "#E69F00", 1.9),
    ("tsvm", "cal_bias", "TSV-M + cal (100% D_cal)", "D", "#56B4E9", 1.7),
    ("tsvm", "raw", "TSV-M (Raw)", "x", "#777777", 1.6),
    ("seq_magmax", "ncm", "Seq-MagMax + NCM", "v", "#CC79A7", 1.7),
    ("seq_tower_ce", "raw", "Seq-TowerCE (Control)", "+", "#9467BD", 1.6),
    ("seq_replay256", "raw", "Seq-Replay256 (Raw)", "P", "#333333", 1.6),
    ("mg_clip", "raw", "MG-CLIP (ICCV'25)", "d", "#D55E00", 1.8),
    ("pal_rls", "raw", "PAL-RLS (Analytic, 2025)", "p", "#8C564B", 1.8),
)
OPT_V5_SWEEP_TRACKS = (
    ("opcm_val_a", "zero_mnar", "OPCM (val-a) + CSS-CT", "P", "#004488", 2.2),
    ("mg_clip_verbatim", "raw", "MG-CLIP Verbatim (ICCV'25)", "d", "#BB5566", 1.8),
    ("ranpac", "raw", "RanPAC (NeurIPS'23)", "<", "#DDAA33", 1.8),
    ("fecam", "raw", "FeCAM (NeurIPS'23)", ">", "#994F00", 1.8),
)


def fmt_ms(m: float, s: float | None, tex: bool = False) -> str:
    if m != m:
        return "--"
    if s is None or s != s:
        return f"{m:.2f} (\\text{{N/A}})" if tex else f"{m:.2f} (chưa ước lượng std, n=1)"
    sep = " \\ensuremath{\\pm} " if tex else " ± "
    return f"{m:.2f}{sep}{s:.2f}"


def protocol_coverage_by_prefix(
    cells: dict[tuple[Any, ...], Any] | set[tuple[Any, ...]],
    expected_protos: tuple[str, ...] = ("P1", "P2", "P3", "P4"),
    all_prefixes: set[str] | None = None,
) -> dict[str, str]:
    by_pfx: dict[str, set[str]] = {p: set() for p in (all_prefixes or set())}
    for k in cells:
        if len(k) < 3:
            continue
        by_pfx.setdefault(f"{k[-3]}:{k[-2]}", set()).add(str(k[-1]))
    out: dict[str, str] = {}
    for pfx in sorted(by_pfx):
        pres = [p for p in expected_protos if p in by_pfx[pfx]]
        extras = sorted(p for p in by_pfx[pfx] if p not in expected_protos)
        out[pfx] = f"{len(pres)}/{len(expected_protos)} protocol ({','.join(pres + extras)})"
    return out


_PATH_ONLY_ERRS: tuple[str, ...] = (
    "seed_mismatch", "class_order_seed_mismatch", "rate_mismatch",
    "path_mismatch", "path_seed_mismatch", "path_rate_mismatch", "path_dataset_mismatch",
)


def fmt_f(x: float | None) -> str:
    return f"{x:.2f}" if (x is not None and x == x) else "--"


def collect_proto_jsons(
    root: Path,
    split_name: str = "test",
    *,
    expected_seed: int | None = None,
    expected_class_order_seed: int | None = None,
    expected_rate_pct: int | None = None,
    expected_code_tree_sha256: str | None = None,
    rejected_out: list[str] | None = None,
    unverified_out: list[str] | None = None,
    provenance_ledger_out: dict[str, dict[str, Any]] | None = None,
    required_schema: str = "mnarm-iccv-protocol-v4",
    raise_on_conflict: bool = True,
    require_lock_and_provenance: bool = True,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Collect schema-verified, lock-verified, seed-matched protocol JSONs for ONE split ('test' or 'dev')."""
    if not root.is_dir():
        return {}
    fname = "ICCV_PROTOCOL_TEST_RESULTS.json" if split_name == "test" else "ICCV_PROTOCOL_RESULTS.json"
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    seen_rids: dict[str, tuple[str, str, str]] = {}
    seen_stage_shas: dict[tuple[str, str, Any, str], str] = {}

    def _reject(msg: str, *, unverified: bool = False) -> None:
        if rejected_out is not None:
            rejected_out.append(msg)
        if unverified and unverified_out is not None:
            unverified_out.append(msg)

    for p in sorted(root.rglob(fname)):
        d = json.loads(p.read_text(encoding="utf8"))
        if d.get("schema") != required_schema:
            _reject(f"{p.as_posix()}:schema={d.get('schema')!r}", unverified=True)
            continue
        lk_p = p.parent / "RUN_LOCK.json"
        lk = json.loads(lk_p.read_text(encoding="utf8")) if lk_p.is_file() else None
        errs = verify_v4_protocol_artifact(
            d, lk, expected_split=split_name,
            rel_path=p.relative_to(root.parent.parent if re.fullmatch(r"(?:seed|rho)_\d+", root.name) else root),
            expected_seed=expected_seed, expected_class_order_seed=expected_class_order_seed,
            expected_rate_pct=expected_rate_pct, expected_code_tree_sha256=expected_code_tree_sha256,
            require_lock_and_provenance=require_lock_and_provenance,
        )
        if errs:
            is_unv = any(not e.startswith(_PATH_ONLY_ERRS) for e in errs)
            has_lp = any(not e.startswith(("schema_mismatch", "split_mismatch", *_PATH_ONLY_ERRS)) for e in errs)
            tag = f"lock_or_provenance_invalid({','.join(errs)})" if has_lp else ",".join(errs)
            _reject(f"{p.as_posix()}:{tag}", unverified=is_unv)
            continue
        c = d.get("config", {})
        pv = d.get("provenance") or {}
        key = (str(c.get("dataset", "crisismmd")), str(c["backbone"]), str(c["protocol"]).upper())
        if key in out:
            if raise_on_conflict and out[key] != d:
                raise ValueError(f"Conflicting duplicate protocol JSONs for {key} under {root}: {p}")
            continue
        rid, st_sha = pv.get("run_id"), pv.get("stage_contract_sha256")
        if isinstance(rid, str) and rid and rid in seen_rids and seen_rids[rid] != key:
            _reject(f"{p.as_posix()}:duplicate_run_id:{rid}", unverified=True)
            continue
        st_ctx = (key[0], key[1], c.get("seed"), str(st_sha))
        if isinstance(st_sha, str) and st_sha and st_ctx in seen_stage_shas and seen_stage_shas[st_ctx] != key[2]:
            _reject(f"{p.as_posix()}:duplicate_stage_contract_sha256", unverified=True)
            continue
        if isinstance(rid, str) and rid:
            seen_rids[rid] = key
        if isinstance(st_sha, str) and st_sha:
            seen_stage_shas[st_ctx] = key[2]
        out[key] = d
        if provenance_ledger_out is not None:
            provenance_ledger_out[f"{key[0]}:{key[1]}:{key[2]}"] = {
                "path": p.as_posix(), "split": split_name, "seed": c.get("seed"),
                "class_order_seed": class_order_seed_used(c),
                "run_id": pv.get("run_id"), "run_fingerprint": pv.get("run_fingerprint"),
                "git_commit": pv.get("git_commit"), "code_tree_sha256": pv.get("code_tree_sha256"),
                "dataset_manifest_sha256": pv.get("dataset_manifest_sha256"),
                "exposure_schedule_sha256": pv.get("exposure_schedule_sha256"),
            }
    return out


def select_strict_split(groups: list[Path], *, require_lock_and_provenance: bool = True) -> str:
    """Choose 'test' only if every verified dev cell across non-empty groups also has a verified test cell (or test exists with zero dev)."""
    tests = [collect_proto_jsons(g, "test", raise_on_conflict=False, require_lock_and_provenance=require_lock_and_provenance) for g in groups]
    devs = [collect_proto_jsons(g, "dev", raise_on_conflict=False, require_lock_and_provenance=require_lock_and_provenance) for g in groups]
    non_empty = [(t, d) for t, d in zip(tests, devs) if t or d]
    if not non_empty:
        return "dev"
    if all(bool(t) and set(d).issubset(t) for t, d in non_empty):
        return "test"
    if not any(d for _, d in non_empty) and any(t for t, _ in non_empty):
        return "test"
    return "dev"


def audit_group_method_balance(
    by_group: dict[Any, dict[Any, dict[str, Any]]],
    arms: tuple[str, ...] = SUPP_ARMS,
    regimes: tuple[str, ...] = SUPP_CHECK_REGIMES,
    proto_filter: tuple[str, ...] | None = None,
    arm_reg_pairs: tuple[tuple[str, str], ...] | None = None,
    rejected_artifacts: list[str] | None = None,
    min_groups: int = 2,
    comparison_axis: str | None = None,
    required_protos: tuple[str, ...] = ("P1", "P2", "P3", "P4"),
) -> tuple[bool, set[Any], set[Any], list[str]]:
    """Verify exact cell intersection, protocol completeness, per-(arm, regime) completeness, and provenance."""
    groups = list(by_group.keys())
    if not groups:
        return False, set(), set(), (["rejected_artifacts"] if rejected_artifacts else [])
    filt = {
        g: ({k: r for k, r in by_group[g].items() if k[-1] in proto_filter} if proto_filter else by_group[g])
        for g in groups
    }
    sets = [set(filt[g].keys()) for g in groups]
    all_cells = set.union(*sets)
    common_cells = set.intersection(*sets)
    unbalanced: list[str] = []
    for group, cells in filt.items():
        for prefix in {k[:-1] for k in cells}:
            fields = comparison_mismatches(r for k, r in cells.items() if k[:-1] == prefix)
            if fields:
                unbalanced.append(f"mixed_recipe:{group}:{':'.join(map(str, prefix))}:{','.join(fields)}")
                common_cells.difference_update(k for k in cells if k[:-1] == prefix)
    if comparison_axis is not None:
        for key in sorted(common_cells):
            fields = comparison_mismatches((filt[g][key] for g in groups), axis=comparison_axis)
            if fields:
                unbalanced.append(f"unmatched_{comparison_axis}:{key}:{','.join(fields)}")
                common_cells.remove(key)
    if len(groups) < min_groups:
        unbalanced.append(f"insufficient_groups:{len(groups)}<{min_groups}")
    req_ps = proto_filter if proto_filter is not None else required_protos
    for pfx in sorted({k[:-1] for k in all_cells}):
        n_ok = sum(1 for rp in req_ps if (*pfx, rp) in common_cells)
        if n_ok < len(req_ps):
            unbalanced.append(f"incomplete_protocols:{':'.join(map(str, pfx))}:{n_ok}/{len(req_ps)}")
    cells_ok = bool(common_cells) and all(s == all_cells for s in sets) and len(groups) >= min_groups and not any(u.startswith("incomplete_protocols:") for u in unbalanced)
    if rejected_artifacts:
        unbalanced.append(f"rejected_count:{len(rejected_artifacts)}")
    commits = {str(r.get("provenance", {}).get("git_commit")) for d in filt.values() for r in d.values() if r.get("provenance", {}).get("git_commit")}
    if len(commits) > 1:
        unbalanced.append("provenance:mixed_git_commit")
    code_shas = {str(r.get("provenance", {}).get("code_tree_sha256")) for d in filt.values() for r in d.values() if r.get("provenance", {}).get("code_tree_sha256")}
    if len(code_shas) > 1:
        unbalanced.append("provenance:mixed_code_tree_sha256")
    by_ds_manifest: dict[str, set[str]] = {}
    for d in filt.values():
        for r in d.values():
            mh = r.get("provenance", {}).get("dataset_manifest_sha256")
            if mh:
                by_ds_manifest.setdefault(str(r.get("config", {}).get("dataset", "crisismmd")), set()).add(str(mh))
    for ds_k, mset in sorted(by_ds_manifest.items()):
        if len(mset) > 1:
            unbalanced.append(f"provenance:manifest_mismatch:{ds_k}")
    pairs = arm_reg_pairs if arm_reg_pairs is not None else tuple((a, rg) for a in arms for rg in regimes)
    for arm, rg in pairs:
        g_sets = [{k for k, r in filt[g].items() if cell_val(r, arm, rg) is not None} for g in groups]
        u_ar = set.union(*g_sets) if g_sets else set()
        if u_ar and not all(gs == all_cells for gs in g_sets):
            unbalanced.append(f"{arm}:{rg}")
    return bool(cells_ok and not unbalanced), common_cells, all_cells, unbalanced


def matched_group_cells(
    by_group: dict[Any, dict[Any, dict[str, Any]]],
    common_cells: set[Any],
    arm: str,
    reg: str,
    protos: tuple[str, ...],
    metric: str = "macro_f1",
    require_complete_protos: bool = True,
) -> list[Any]:
    """Return sorted common cells where every group has non-null scores for (arm, reg, metric) and full protocol coverage."""
    groups = list(by_group.keys())
    if not groups or not common_cells:
        return []
    matched = [
        k for k in common_cells
        if k[-1] in protos and all(cell_val(by_group[g][k], arm, reg, metric) is not None for g in groups)
    ]
    if require_complete_protos and len(protos) > 1:
        by_pfx: dict[tuple[Any, ...], set[str]] = {}
        for k in matched:
            by_pfx.setdefault(k[:-1], set()).add(str(k[-1]))

        def _pfx_ok(pfx: tuple[Any, ...]) -> bool:
            if not all(pr in by_pfx.get(pfx, set()) for pr in protos):
                return False
            for g in groups:
                recs = [by_group[g][(*pfx, pr)] for pr in protos]
                rids = [(r.get("provenance") or {}).get("run_id") for r in recs if (r.get("provenance") or {}).get("run_id")]
                shas = [(r.get("provenance") or {}).get("stage_contract_sha256") for r in recs if (r.get("provenance") or {}).get("stage_contract_sha256")]
                if comparison_mismatches(recs) or (rids and len(set(rids)) != len(protos)) or (shas and len(set(shas)) != len(protos)):
                    return False
            return True

        valid_pfx = {pfx for pfx in by_pfx if _pfx_ok(pfx)}
        matched = [k for k in matched if k[:-1] in valid_pfx]
    return sorted(matched)


def resolve_eval_arms(records: list[dict[str, Any]]) -> tuple[str, ...]:
    present = {a for r in records for a in r.get("arms", {})}
    ordered = tuple(a for a in SUPP_ARMS if a in present)
    extras = tuple(sorted(a for a in present if a not in SUPP_ARMS))
    return ordered + extras if (ordered or extras) else SUPP_ARMS


def save_mnar_sweep_figure(
    rates: list[int],
    series: dict[str, dict[str, list[float]]],
    out_dir: Path,
    tracks: tuple[tuple[Any, ...], ...] | None = None,
) -> None:
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained")
    for _, _, lbl, mk, col, lw in (tracks if tracks is not None else SWEEP_TRACKS):
        ys_f1, ys_er = series[lbl]["f1"], series[lbl]["early_recall"]
        if any(v == v for v in ys_f1):
            ax1.plot(rates, ys_f1, marker=mk, color=col, linewidth=lw, markersize=6, label=lbl)
        if any(v == v for v in ys_er):
            ax2.plot(rates, ys_er, marker=mk, color=col, linewidth=lw, markersize=6, label=lbl)
    ax1.set_title("Paired Macro-F1 (%) vs. MNAR Missingness Rate")
    ax2.set_title("Early-Class Recall (%) vs. MNAR Missingness Rate")
    for ax, ylab in ((ax1, "Paired Macro-F1 (%)"), (ax2, "Early-Class Recall (%)")):
        ax.set_xlabel("Early-Class Missing-Modality Rate (%)")
        ax.set_ylabel(ylab)
        ax.set_xticks(rates)
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc="lower left", frameon=True, fontsize=7.5)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _save_pair(fig, fig_dir / "fig_mnar_severity_sweep")
