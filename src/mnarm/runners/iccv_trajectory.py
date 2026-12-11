"""Stage-by-stage dev retention, G1 anchor forgetting, and missing-modality recall tracker."""

from __future__ import annotations

from typing import Any

import torch

from mnarm.data import PreprocessedTensorStore
from mnarm.eval import eval_classification_metrics
from mnarm.methods import (
    SelfNormalizedBayesTransportHead,
    StreamingClassBank,
    apply_reanchor,
    merge_task_deltas,
    mg_clip_eval_logits,
)
from mnarm.models import MultimodalVLM, proto_logits
from mnarm.runners.iccv_arm_fit import fit_bank_head_pair, fit_css_ct_with_reanchor
from mnarm.runners.stage_ops import (
    collect_masked_cal_bundle,
    encode_prompts_under_payload,
    extract_paired_features_cached,
)


def _eval_snap(
    zp: torch.Tensor,
    y_dev: torch.Tensor,
    seen: list[int],
    g1_cls: list[int],
    old_cls: list[int],
    mm_cls: list[int],
    zs_cls: list[int],
) -> dict[str, Any]:
    m = eval_classification_metrics(
        zp, y_dev, seen,
        early_classes=g1_cls,
        late_classes=old_cls if old_cls else None,
        missing_mod_classes=mm_cls,
    )
    g1_f1s = [m["per_class_f1"][str(c)] for c in g1_cls if str(c) in m["per_class_f1"]]
    zs_recs = [float(m["per_class_recall"][str(c)]) for c in zs_cls if m["per_class_recall"].get(str(c)) is not None]
    return {
        "seen_paired_f1": round(float(m["macro_f1"]), 6),
        "g1_anchor_f1": round(sum(g1_f1s) / len(g1_f1s), 6) if g1_f1s else None,
        "g1_anchor_recall": round(float(m["early_recall"]), 6) if m["early_recall"] is not None else None,
        "old_classes_recall": round(float(m["late_recall"]), 6) if m["late_recall"] is not None else None,
        "missing_mod_recall": round(float(m["missing_mod_recall"]), 6) if m["missing_mod_recall"] is not None else None,
        "zero_support_paired_recall": round(sum(zs_recs) / len(zs_recs), 6) if zs_recs else None,
        "per_class_f1": dict(m["per_class_f1"]),
    }


def record_stage_dev_snapshot(
    *,
    stage_idx: int,
    ds: dict[str, Any],
    seen_so_far: list[int],
    old_classes: list[int],
    cal_recs_t: list[dict[str, Any]],
    exp_deltas: list[dict[str, torch.Tensor]],
    bank: StreamingClassBank,
    seq_ft_state: dict[str, torch.Tensor] | None,
    seq_bank: StreamingClassBank,
    seq_tce_state: dict[str, torch.Tensor] | None,
    seq_lmnar_state: dict[str, torch.Tensor] | None,
    seq_lmnar_bank: StreamingClassBank,
    seq_rep_state: dict[str, torch.Tensor] | None,
    mg_state: dict[str, torch.Tensor] | None,
    mg_heads: dict[str, Any] | None,
    vlm: MultimodalVLM,
    protos_full: torch.Tensor,
    store: PreprocessedTensorStore,
    dev_cache: dict[tuple[str, ...], torch.Tensor],
    eff_eval_bs: int,
    use_amp: bool,
    shrinkage: float | None,
) -> dict[str, Any]:
    """Evaluate seen-class Paired F1, Stage-1 anchor forgetting, and missing-modality recall at stage t."""
    seen = [int(c) for c in seen_so_far]
    seen_set = set(seen)
    dev_t = [r for r in ds["dev"] if int(r["label"]) in seen_set]
    if len(seen) < 2 or not dev_t:
        return {"stage": int(stage_idx), "seen_classes": seen, "g1_classes": [], "old_classes": [], "tracks": {}}

    g1_cls = [int(c) for c in ds["stages"][0]["seen_classes"] if int(c) in seen_set]
    old_c = [int(c) for c in old_classes if int(c) in seen_set]
    st_i = int(stage_idx)
    if st_i < 1 or st_i > len(ds["stages"]):
        raise ValueError(f"stage_idx must be 1..{len(ds['stages'])}, got {stage_idx}")
    stages_upto = [st for st in ds["stages"] if int(st["stage"]) <= st_i]
    bm_upto = [r for st in stages_upto for r in st.get("bank_new_mod", st.get("fit", ()))]
    supp_cls = {str(c): {"text": 0, "image": 0} for c in seen}
    for r in bm_upto:
        c_key = str(int(r["label"]))
        if c_key in supp_cls:
            for tw in r.get("mask", ()):
                if tw in supp_cls[c_key]:
                    supp_cls[c_key][tw] += 1
    init_inc_cls = sorted({int(r["label"]) for st in stages_upto for r in st.get("fit", ()) if int(r["label"]) in seen_set and len(r.get("mask", ())) < 2})
    zs_by_tw = {"text": [c for c in seen if supp_cls[str(c)]["text"] == 0], "image": [c for c in seen if supp_cls[str(c)]["image"] == 0]}
    cur_zs_cls = sorted(set(zs_by_tw["text"]) | set(zs_by_tw["image"]))
    tsvm_d = None if not exp_deltas else (exp_deltas[0] if len(exp_deltas) == 1 else merge_task_deltas(exp_deltas, "tsvm", rank_per_task=int(getattr(vlm, "rank", 8))))
    _, _, cal0_fx_t = collect_masked_cal_bundle(
        vlm=vlm, kind="lora", payload={}, cal_recs=cal_recs_t, store=store,
        protos_full=protos_full, seen_classes=seen, batch_size=eff_eval_bs, use_amp=use_amp,
    )

    tracks: dict[str, dict[str, Any]] = {}
    arm_specs: list[tuple[str, str, dict[str, torch.Tensor] | None, StreamingClassBank | None, dict[str, Any] | None]] = [
        ("tsvm", "delta", tsvm_d, bank, None),
        ("seq_ft", "lora", seq_ft_state, seq_bank, None),
        ("seq_tower_ce", "lora", seq_tce_state, None, None),
        ("seq_lmnar", "lora", seq_lmnar_state, seq_lmnar_bank, None),
        ("seq_replay256", "lora", seq_rep_state, None, None),
    ]
    if mg_state is not None and mg_heads:
        arm_specs.append(("mg_clip", "lora", mg_state, None, mg_heads))

    for aname, akind, apayload, bnk, mgh in arm_specs:
        if apayload is None:
            continue
        dt, di, dy = extract_paired_features_cached(
            vlm=vlm, kind=akind, payload=apayload, records=dev_t,
            tensor_store=store, batch_size=eff_eval_bs, cache=dev_cache, use_amp=use_amp,
        )
        protos_raw = encode_prompts_under_payload(vlm=vlm, kind=akind, payload=apayload, prompts=ds["orig_prompts"]) if mgh is not None else protos_full
        zt, zi = proto_logits(dt, protos_raw, seen, vlm.logit_scale), proto_logits(di, protos_raw, seen, vlm.logit_scale)
        cross = {"text": zt, "image": zi, "paired": 0.5 * (zt + zi)}
        raw_l = mg_clip_eval_logits(dt, di, cross, mgh, seen, vlm.logit_scale) if mgh is not None else cross
        tracks[f"{aname}:raw"] = _eval_snap(raw_l["paired"], dy, seen, g1_cls, old_c, init_inc_cls, cur_zs_cls)

        if bnk is not None and aname in ("tsvm", "seq_ft", "seq_lmnar"):
            pair = fit_bank_head_pair(
                vlm=vlm, kind=akind, payload=apayload, streaming_bank=bnk, store=store,
                orig_prompts=ds["orig_prompts"], protos_full=protos_full, seen_classes=seen,
                eval_batch_size=eff_eval_bs, use_amp=use_amp, shrinkage=shrinkage, cal_recs=cal_recs_t, cal0_fx=cal0_fx_t,
                need_ncm=(aname == "tsvm"), need_oas=False,
            )
            zn_l = pair["zn_head"].predict_views(apply_reanchor(dt, pair["re_t"]), apply_reanchor(di, pair["re_i"]))
            tracks[f"{aname}:zero_mnar"] = _eval_snap(zn_l["paired"], dy, seen, g1_cls, old_c, init_inc_cls, cur_zs_cls)
            if aname == "tsvm":
                tracks["tsvm:ncm"] = _eval_snap(pair["ncm_head"].predict_views(dt, di)["paired"], dy, seen, g1_cls, old_c, init_inc_cls, cur_zs_cls)

    ledger = {"support_by_class": supp_cls, "initial_incomplete_classes": init_inc_cls, "zero_support_by_tower": zs_by_tw}
    return {"stage": int(stage_idx), "seen_classes": seen, "g1_classes": g1_cls, "old_classes": old_c, "stage_support_ledger": ledger, "tracks": tracks}


def summarize_stage_trajectory(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize mean seen F1, Stage-1 delta, and non-negative peak forgetting across stages."""
    t_names = sorted({tk for s in snapshots for tk in s.get("tracks", {})})
    summary: dict[str, dict[str, Any]] = {}
    _peak_drop = lambda xs: max((max(xs[: i + 1]) - xs[i] for i in range(len(xs))), default=0.0)
    for tn in t_names:
        seq = [s["tracks"][tn] for s in snapshots if tn in s.get("tracks", {})]
        f1s = [r["seen_paired_f1"] for r in seq if r.get("seen_paired_f1") is not None]
        g1f = [r["g1_anchor_f1"] for r in seq if r.get("g1_anchor_f1") is not None]
        g1r = [r["g1_anchor_recall"] for r in seq if r.get("g1_anchor_recall") is not None]
        all_cls = sorted({ck for r in seq for ck in r.get("per_class_f1", {})})
        c_drops = []
        for ck in all_cls:
            c_vals = [float(r["per_class_f1"][ck]) for r in seq if ck in r.get("per_class_f1", {})]
            if c_vals:
                c_drops.append(_peak_drop(c_vals))
        summary[tn] = {
            "mean_seen_paired_f1": round(sum(f1s) / len(f1s), 6) if f1s else None,
            "stage1_g1_f1": g1f[0] if g1f else None,
            "final_g1_f1": g1f[-1] if g1f else None,
            "g1_delta_from_stage1_f1": round(g1f[-1] - g1f[0], 6) if g1f else None,
            "g1_delta_from_stage1_recall": round(g1r[-1] - g1r[0], 6) if g1r else None,
            "max_g1_peak_drop_f1": round(_peak_drop(g1f), 6) if g1f else None,
            "max_g1_peak_drop_recall": round(_peak_drop(g1r), 6) if g1r else None,
            "max_g1_forgetting_f1": round(_peak_drop(g1f), 6) if g1f else None,
            "max_g1_forgetting_recall": round(_peak_drop(g1r), 6) if g1r else None,
            "all_cohorts_max_peak_drop_f1": round(max(c_drops), 6) if c_drops else None,
            "all_cohorts_mean_peak_drop_f1": round(sum(c_drops) / len(c_drops), 6) if c_drops else None,
            "cohort_scope_note": "G1 metrics track Stage-1 classes only; all_cohorts_* tracks peak drop across every seen class.",
        }
    return {"stages": snapshots, "summary": summary}
