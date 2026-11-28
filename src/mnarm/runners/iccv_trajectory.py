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
from mnarm.runners.iccv_arm_fit import fit_css_ct_with_reanchor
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
) -> dict[str, Any]:
    m = eval_classification_metrics(
        zp, y_dev, seen,
        early_classes=g1_cls,
        late_classes=old_cls if old_cls else None,
        missing_mod_classes=mm_cls,
    )
    g1_f1s = [m["per_class_f1"][str(c)] for c in g1_cls if str(c) in m["per_class_f1"]]
    return {
        "seen_paired_f1": round(float(m["macro_f1"]), 6),
        "g1_anchor_f1": round(sum(g1_f1s) / len(g1_f1s), 6) if g1_f1s else None,
        "g1_anchor_recall": round(float(m["early_recall"]), 6) if m["early_recall"] is not None else None,
        "old_classes_recall": round(float(m["late_recall"]), 6) if m["late_recall"] is not None else None,
        "missing_mod_recall": round(float(m["missing_mod_recall"]), 6) if m["missing_mod_recall"] is not None else None,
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
    mm_cls = [int(c) for c in seen if int(c) in set(ds.get("early_classes", []))]
    tsvm_d = exp_deltas[0] if len(exp_deltas) == 1 else merge_task_deltas(exp_deltas, "tsvm", rank_per_task=int(getattr(vlm, "rank", 8)))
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
        tracks[f"{aname}:raw"] = _eval_snap(raw_l["paired"], dy, seen, g1_cls, old_c, mm_cls)

        if bnk is not None and aname in ("tsvm", "seq_ft", "seq_lmnar"):
            zn_h, re_t, re_i = fit_css_ct_with_reanchor(
                bridge_mode="conjugate_bayes", partial_cov_mode="marginal_epistemic", use_reanchor=True,
                vlm=vlm, kind=akind, payload=apayload, train_recs=[], streaming_bank=bnk, store=store,
                orig_prompts=ds["orig_prompts"], protos_full=protos_full, seen_classes=seen,
                eval_batch_size=eff_eval_bs, use_amp=use_amp, shrinkage=shrinkage, cal_recs=cal_recs_t, cal0_fx=cal0_fx_t,
            )
            zn_l = zn_h.predict_views(apply_reanchor(dt, re_t), apply_reanchor(di, re_i))
            tracks[f"{aname}:zero_mnar"] = _eval_snap(zn_l["paired"], dy, seen, g1_cls, old_c, mm_cls)
            if aname == "tsvm":
                ncm_h = SelfNormalizedBayesTransportHead(bridge_mode="none_zero_shot", partial_cov_mode="isotropic_vmf", shrinkage=shrinkage)
                b_raw = bnk.canonical_stats(seen)
                ncm_h.fit_from_sufficient_stats(b_raw["towers"], None, None, protos_full, seen, fallback_scale=vlm.logit_scale, paired_moments=b_raw["paired_moments"])
                tracks["tsvm:ncm"] = _eval_snap(ncm_h.predict_views(dt, di)["paired"], dy, seen, g1_cls, old_c, mm_cls)

    return {"stage": int(stage_idx), "seen_classes": seen, "g1_classes": g1_cls, "old_classes": old_c, "tracks": tracks}


def summarize_stage_trajectory(snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize mean seen F1 and maximum G1 anchor forgetting across sequential stages."""
    t_names = sorted({tk for s in snapshots for tk in s.get("tracks", {})})
    summary: dict[str, dict[str, Any]] = {}
    for tn in t_names:
        seq = [s["tracks"][tn] for s in snapshots if tn in s.get("tracks", {})]
        f1s = [r["seen_paired_f1"] for r in seq if r.get("seen_paired_f1") is not None]
        g1f = [r["g1_anchor_f1"] for r in seq if r.get("g1_anchor_f1") is not None]
        g1r = [r["g1_anchor_recall"] for r in seq if r.get("g1_anchor_recall") is not None]
        summary[tn] = {
            "mean_seen_paired_f1": round(sum(f1s) / len(f1s), 6) if f1s else None,
            "stage1_g1_f1": g1f[0] if g1f else None,
            "final_g1_f1": g1f[-1] if g1f else None,
            "max_g1_forgetting_f1": round(max((g1f[0] - v for v in g1f[1:]), default=0.0), 6) if g1f else None,
            "max_g1_forgetting_recall": round(max((g1r[0] - v for v in g1r[1:]), default=0.0), 6) if g1r else None,
        }
    return {"stages": snapshots, "summary": summary}
