"""Split-independent CSS-CT / NCM / OAS-LDA fitting and fast split scoring helpers."""

from __future__ import annotations

from typing import Any

import torch

from mnarm.data import PreprocessedTensorStore
from mnarm.eval import Profiler, eval_retrieval_r1, eval_view_suite, measure_cone_drift
from mnarm.methods import (
    SelfNormalizedBayesTransportHead,
    StreamingClassBank,
    apply_bias,
    apply_reanchor,
    fit_cal_bias,
    fit_canonical_reanchor,
    fit_gr_clip_gap,
    fit_unlabeled_center,
    gr_clip_logits,
    mg_clip_eval_logits,
)
from mnarm.models import MultimodalVLM, proto_logits
from mnarm.runners.stage_ops import (
    collect_masked_cal_bundle,
    collect_mg_clip_cal_logits,
    collect_train_features_by_modality,
    encode_prompts_under_payload,
    extract_paired_features_cached,
)

ABLATION_SPECS = (
    ("none_vmf", "none_zero_shot", "isotropic_vmf", True),
    ("prompt_vmf", "prompt_bridge", "isotropic_vmf", True),
    ("cm_raw_oas", "cross_modal_transport", "raw_oas", True),
    ("cm_sfloor_noeq", "cross_modal_transport", "spectral_floor_noeq", True),
    ("cm_sfloor", "cross_modal_transport", "spectral_floor", True),
    ("cm_vmf", "cross_modal_transport", "isotropic_vmf", True),
    ("hybrid_vmf", "hybrid_bridge", "isotropic_vmf", True),
    ("conj_vmf", "conjugate_bayes", "isotropic_vmf", True),
    ("hybrid_epistemic", "hybrid_bridge", "marginal_epistemic", True),
    ("css_ct_no_pull", "conjugate_bayes_no_pull", "marginal_epistemic", True),
    ("css_raw_frame", "conjugate_bayes", "marginal_epistemic", False),
    ("css_ct", "conjugate_bayes", "marginal_epistemic", True),
)


def _fit_head_prepared(
    *, bridge_mode: str, partial_cov_mode: str, use_reanchor: bool, protos_full: torch.Tensor,
    protos_m: torch.Tensor, seen_classes: list[int], fallback_scale: float, shrinkage: float | None,
    re_t: dict[str, Any], re_i: dict[str, Any], canon_bstats: dict[str, Any] | None = None,
    target_bstats: dict[str, Any] | None = None, tf_raw: dict[str, torch.Tensor | None] | None = None,
    use_target_stats: bool = False, scale_by_n: bool = True,
) -> SelfNormalizedBayesTransportHead:
    head = SelfNormalizedBayesTransportHead(bridge_mode=bridge_mode, partial_cov_mode=partial_cov_mode, shrinkage=shrinkage, scale_by_n=scale_by_n)
    if canon_bstats is None or target_bstats is None:
        assert tf_raw is not None
        tx = apply_reanchor(tf_raw["text_x"], re_t) if (use_reanchor and tf_raw["text_x"] is not None) else tf_raw["text_x"]
        ix = apply_reanchor(tf_raw["image_x"], re_i) if (use_reanchor and tf_raw["image_x"] is not None) else tf_raw["image_x"]
        pt = apply_reanchor(tf_raw["paired_t"], re_t) if (use_reanchor and tf_raw["paired_t"] is not None) else tf_raw["paired_t"]
        pi = apply_reanchor(tf_raw["paired_i"], re_i) if (use_reanchor and tf_raw["paired_i"] is not None) else tf_raw["paired_i"]
        head.fit(tx, tf_raw["text_y"], ix, tf_raw["image_y"], pt, pi, protos_full, seen_classes, fallback_scale=fallback_scale)
        return head
    bstats = target_bstats if use_target_stats else canon_bstats
    protos_fit = bstats.get("target_protos", protos_full) if use_target_stats else protos_full
    head.fit_from_sufficient_stats(
        bstats["towers"], None, None, protos_fit, seen_classes,
        fallback_scale=fallback_scale, paired_moments=bstats["paired_moments"],
    )
    return head


def fit_bank_head_pair(
    *, vlm: MultimodalVLM, kind: str, payload: dict[str, torch.Tensor], streaming_bank: StreamingClassBank,
    store: PreprocessedTensorStore, orig_prompts: list[str], protos_full: torch.Tensor, seen_classes: list[int],
    eval_batch_size: int, use_amp: bool, shrinkage: float | None, cal_recs: list[dict[str, Any]] | None = None,
    cal0_fx: dict[str, torch.Tensor] | None = None, cal_fx: dict[str, torch.Tensor] | None = None,
    cal_cache: dict[tuple[str, ...], torch.Tensor] | None = None, precomputed_sigs: tuple[str, str] | None = None,
    already_loaded: bool = False, need_ncm: bool = True, need_oas: bool = True,
    shared_zn_cache: dict[Any, Any] | None = None, scale_by_n: bool = True,
    bridge_mode: str = "conjugate_bayes", reanchor_loo_guard: bool = False,
) -> dict[str, Any]:
    """Fit shared target-frame NCM and canonical CSS-CT heads using one unified bank/bridge path."""
    if cal0_fx is None and cal_recs:
        _, _, cal0_fx = collect_masked_cal_bundle(
            vlm=vlm, kind="lora", payload={}, cal_recs=cal_recs, store=store,
            protos_full=protos_full, seen_classes=seen_classes, batch_size=eval_batch_size, use_amp=use_amp,
        )
    if cal_fx is None and cal_recs:
        _, _, cal_fx = collect_masked_cal_bundle(
            vlm=vlm, kind=kind, payload=payload, cal_recs=cal_recs, store=store,
            protos_full=protos_full, seen_classes=seen_classes, batch_size=eval_batch_size, use_amp=use_amp,
            cal_cache=cal_cache, precomputed_sigs=precomputed_sigs, already_loaded=already_loaded,
        )
    c0, cm = cal0_fx or {}, cal_fx or {}
    u0_t, um_t, u0_i, um_i = c0.get("text"), cm.get("text"), c0.get("image"), cm.get("image")
    protos_m = (
        vlm.encode_prompts_current(orig_prompts).float().cpu()
        if (already_loaded and callable(getattr(vlm, "encode_prompts_current", None)))
        else encode_prompts_under_payload(vlm=vlm, kind=kind, payload=payload, prompts=orig_prompts)
    )
    seen_idx = [int(c) for c in seen_classes]
    p0_seen, pm_seen = protos_full[seen_idx], protos_m[seen_idx]
    re_t = fit_canonical_reanchor(u0_t, um_t, p0_seen, pm_seen, scale_by_n=scale_by_n, loo_guard=reanchor_loo_guard)
    re_i = fit_canonical_reanchor(u0_i, um_i, scale_by_n=scale_by_n, loo_guard=reanchor_loo_guard)
    zk = (id(streaming_bank), tuple(seen_idx), shrinkage, float(vlm.logit_scale), bool(scale_by_n), bridge_mode, bool(reanchor_loo_guard))
    cached_zn = shared_zn_cache.get(zk) if shared_zn_cache is not None else None
    canon_b = cached_zn[0] if cached_zn is not None else streaming_bank.canonical_stats(seen_classes)
    if need_ncm or need_oas:
        all_seen = len(seen_idx) == int(protos_full.shape[0])
        target_b = streaming_bank.transport_to_target_stats(
            bridge_u0_t=u0_t, bridge_um_t=um_t, bridge_u0_i=u0_i, bridge_um_i=um_i,
            seen_classes=seen_classes,
            protos_0=protos_full if all_seen else p0_seen,
            protos_m=protos_m if all_seen else pm_seen,
            reanchor_scale_by_n=scale_by_n, reanchor_loo_guard=reanchor_loo_guard,
        )
        if "target_protos" in target_b and not all_seen:
            p0_64 = torch.nn.functional.normalize(protos_full.to(dtype=torch.float64, device="cpu"), dim=-1)
            pt = (p0_64 @ re_t["q_mat"].to(dtype=torch.float64, device="cpu")).float() if re_t.get("active") else p0_64.float()
            pi = (p0_64 @ re_i["q_mat"].to(dtype=torch.float64, device="cpu")).float() if re_i.get("active") else p0_64.float()
            target_b["target_protos"] = {"text": pt, "image": pi}
    else:
        target_b = canon_b
    kw = dict(
        protos_full=protos_full, protos_m=protos_m, seen_classes=seen_classes, fallback_scale=vlm.logit_scale,
        shrinkage=shrinkage, re_t=re_t, re_i=re_i, canon_bstats=canon_b, target_bstats=target_b, scale_by_n=scale_by_n,
    )
    zn_h = cached_zn[1] if cached_zn is not None else _fit_head_prepared(bridge_mode=bridge_mode, partial_cov_mode="marginal_epistemic", use_reanchor=True, **kw)
    if shared_zn_cache is not None and cached_zn is None:
        shared_zn_cache[zk] = (canon_b, zn_h)
    return {
        "ncm_head": _fit_head_prepared(bridge_mode="none_zero_shot", partial_cov_mode="isotropic_vmf", use_reanchor=False, use_target_stats=True, **kw) if need_ncm else None,
        "oas_head": _fit_head_prepared(bridge_mode="none_zero_shot", partial_cov_mode="raw_oas", use_reanchor=False, use_target_stats=True, **kw) if need_oas else None,
        "zn_head": zn_h, "re_t": re_t, "re_i": re_i, "protos_m": protos_m, "canon_b": canon_b, "target_b": target_b, "kw_fit": kw,
    }


def fit_css_ct_with_reanchor(
    *, bridge_mode: str, partial_cov_mode: str, use_reanchor: bool, vlm: MultimodalVLM, kind: str,
    payload: dict[str, torch.Tensor], train_recs: list[dict[str, Any]], streaming_bank: StreamingClassBank | None,
    store: PreprocessedTensorStore, orig_prompts: list[str], protos_full: torch.Tensor, seen_classes: list[int],
    eval_batch_size: int, use_amp: bool, shrinkage: float | None, cal_recs: list[dict[str, Any]] | None = None,
    cal0_fx: dict[str, torch.Tensor] | None = None, cal_fx: dict[str, torch.Tensor] | None = None, already_loaded: bool = False,
) -> tuple[SelfNormalizedBayesTransportHead, dict[str, Any], dict[str, Any]]:
    """Fit Pillar 2 O(d) canonical re-anchoring (from P U U_cal, 0 labels) + Pillar 3 CSS-CT in theta_0."""
    if streaming_bank is not None:
        pair = fit_bank_head_pair(
            vlm=vlm, kind=kind, payload=payload, streaming_bank=streaming_bank, store=store,
            orig_prompts=orig_prompts, protos_full=protos_full, seen_classes=seen_classes,
            eval_batch_size=eval_batch_size, use_amp=use_amp, shrinkage=shrinkage,
            cal_recs=cal_recs, cal0_fx=cal0_fx, cal_fx=cal_fx, already_loaded=already_loaded,
        )
        if bridge_mode == "conjugate_bayes" and partial_cov_mode == "marginal_epistemic":
            return pair["zn_head"], pair["re_t"], pair["re_i"]
        return _fit_head_prepared(bridge_mode=bridge_mode, partial_cov_mode=partial_cov_mode, use_reanchor=use_reanchor, **pair["kw_fit"]), pair["re_t"], pair["re_i"]
    if cal0_fx is None and cal_recs:
        _, _, cal0_fx = collect_masked_cal_bundle(
            vlm=vlm, kind="lora", payload={}, cal_recs=cal_recs, store=store,
            protos_full=protos_full, seen_classes=seen_classes, batch_size=eval_batch_size, use_amp=use_amp,
        )
    if cal_fx is None and cal_recs:
        _, _, cal_fx = collect_masked_cal_bundle(
            vlm=vlm, kind=kind, payload=payload, cal_recs=cal_recs, store=store,
            protos_full=protos_full, seen_classes=seen_classes, batch_size=eval_batch_size, use_amp=use_amp,
            already_loaded=already_loaded,
        )
    c0, cm = cal0_fx or {}, cal_fx or {}
    u0_t, um_t, u0_i, um_i = c0.get("text"), cm.get("text"), c0.get("image"), cm.get("image")
    protos_m = encode_prompts_under_payload(vlm=vlm, kind=kind, payload=payload, prompts=orig_prompts)
    re_t, re_i = fit_canonical_reanchor(u0_t, um_t, protos_full, protos_m), fit_canonical_reanchor(u0_i, um_i)
    tf_raw = collect_train_features_by_modality(vlm=vlm, kind=kind, payload=payload, records=train_recs, tensor_store=store, batch_size=eval_batch_size, use_amp=use_amp)
    head = _fit_head_prepared(
        bridge_mode=bridge_mode, partial_cov_mode=partial_cov_mode, use_reanchor=use_reanchor,
        protos_full=protos_full, protos_m=protos_m, seen_classes=seen_classes, fallback_scale=vlm.logit_scale,
        shrinkage=shrinkage, re_t=re_t, re_i=re_i, tf_raw=tf_raw,
    )
    return head, re_t, re_i


def fit_arm_bundle(
    *, arm_name: str, kind: str, payload: dict[str, torch.Tensor], vlm: MultimodalVLM, orig_prompts: list[str],
    protos_full: torch.Tensor, seen_classes: list[int], cal_recs: list[dict[str, Any]], train_recs: list[dict[str, Any]],
    streaming_bank: StreamingClassBank | None, cal0_fx: dict[str, torch.Tensor] | None, store: PreprocessedTensorStore,
    eval_batch_size: int, use_amp: bool, shrinkage: float | None, profiler: Profiler, mg_heads: dict[str, Any] | None = None,
    cal_cache: dict[tuple[str, ...], torch.Tensor] | None = None, include_ablations: bool = False,
    theta0_bank: StreamingClassBank | None = None, precomputed_sigs: tuple[str, str] | None = None,
    already_loaded: bool = False, unseen_prompts: list[str] | None = None, shared_zn_cache: dict[Any, Any] | None = None,
    scale_by_n: bool = True, bridge_mode: str = "conjugate_bayes", reanchor_loo_guard: bool = False,
) -> dict[str, Any]:
    """Fit all split-independent calibration biases, re-anchoring operators, and heads ONCE per arm."""
    protos_m = encode_prompts_under_payload(vlm=vlm, kind=kind, payload=payload, prompts=orig_prompts, already_loaded=already_loaded)
    unseen_protos_m = (
        encode_prompts_under_payload(vlm=vlm, kind=kind, payload=payload, prompts=unseen_prompts, already_loaded=already_loaded)
        if unseen_prompts is not None
        else None
    )
    protos_raw = protos_m if mg_heads is not None else protos_full
    cal_sc, cal_lb, cal_fx = collect_masked_cal_bundle(
        vlm=vlm, kind=kind, payload=payload, cal_recs=cal_recs, store=store,
        protos_full=protos_raw, seen_classes=seen_classes, batch_size=eval_batch_size, use_amp=use_amp,
        cal_cache=cal_cache, precomputed_sigs=precomputed_sigs, already_loaded=already_loaded,
    )
    if mg_heads is not None and cal_recs:
        cal_sc = collect_mg_clip_cal_logits(
            vlm=vlm, kind=kind, payload=payload, cal_recs=cal_recs, store=store,
            orig_prompts=orig_prompts, seen_classes=seen_classes, mg_heads=mg_heads,
            batch_size=eval_batch_size, use_amp=use_amp, cal_cache=cal_cache, protos_cur=protos_m,
            precomputed_sigs=precomputed_sigs, already_loaded=already_loaded,
        )
    gap_op = fit_gr_clip_gap(cal_fx.get("text"), cal_fx.get("image"))
    unlab_b = {vw: fit_unlabeled_center(cal_sc[vw])["bias"] for vw in cal_sc} if cal_sc else {}
    cal_b = {vw: fit_cal_bias(cal_sc[vw], cal_lb[vw], seen_classes)["bias"] for vw in cal_sc} if cal_sc else {}

    c0 = cal0_fx or {}
    u0_t, um_t, u0_i, um_i = c0.get("text"), cal_fx.get("text"), c0.get("image"), cal_fx.get("image")
    if streaming_bank is not None:
        pair = fit_bank_head_pair(
            vlm=vlm, kind=kind, payload=payload, streaming_bank=streaming_bank, store=store,
            orig_prompts=orig_prompts, protos_full=protos_full, seen_classes=seen_classes,
            eval_batch_size=eval_batch_size, use_amp=use_amp, shrinkage=shrinkage,
            cal_recs=cal_recs, cal0_fx=cal0_fx, cal_fx=cal_fx, cal_cache=cal_cache,
            precomputed_sigs=precomputed_sigs, already_loaded=already_loaded, shared_zn_cache=shared_zn_cache, scale_by_n=scale_by_n,
            bridge_mode=bridge_mode, reanchor_loo_guard=reanchor_loo_guard,
        )
        re_t, re_i, kw_fit = pair["re_t"], pair["re_i"], dict(pair["kw_fit"], tf_raw=None)
        ncm_head, oas_head, zn_head = pair["ncm_head"], pair["oas_head"], pair["zn_head"]
    else:
        re_t = fit_canonical_reanchor(u0_t, um_t, protos_full, protos_m, scale_by_n=scale_by_n, loo_guard=reanchor_loo_guard)
        re_i = fit_canonical_reanchor(u0_i, um_i, scale_by_n=scale_by_n, loo_guard=reanchor_loo_guard)
        tf_raw = collect_train_features_by_modality(
            vlm=vlm, kind=kind, payload=payload, records=train_recs, tensor_store=store, batch_size=eval_batch_size, use_amp=use_amp,
        )
        kw_fit = dict(
            protos_full=protos_full, protos_m=protos_m, seen_classes=seen_classes, fallback_scale=vlm.logit_scale,
            shrinkage=shrinkage, re_t=re_t, re_i=re_i, canon_bstats=None, target_bstats=None, tf_raw=tf_raw, scale_by_n=scale_by_n,
        )
        ncm_head = _fit_head_prepared(bridge_mode="none_zero_shot", partial_cov_mode="isotropic_vmf", use_reanchor=False, use_target_stats=True, **kw_fit)
        oas_head = _fit_head_prepared(bridge_mode="none_zero_shot", partial_cov_mode="raw_oas", use_reanchor=False, use_target_stats=True, **kw_fit)
        with profiler.track(f"fit_zero_mnar:{arm_name}"):
            zn_head = _fit_head_prepared(bridge_mode=bridge_mode, partial_cov_mode="marginal_epistemic", use_reanchor=True, **kw_fit)

    ab_heads: dict[str, tuple[SelfNormalizedBayesTransportHead, bool]] = {}
    if include_ablations:
        for ab_name, bmode, pcmode, use_re in ABLATION_SPECS:
            if bmode == "conjugate_bayes" and pcmode == "marginal_epistemic" and use_re:
                ab_heads[ab_name] = (zn_head, True)
            else:
                ab_heads[ab_name] = (_fit_head_prepared(bridge_mode=bmode, partial_cov_mode=pcmode, use_reanchor=use_re, use_target_stats=False, **kw_fit), use_re)
        if theta0_bank is not None:
            t0_b = theta0_bank.canonical_stats(seen_classes)
            # Swap only the bank. In particular, v5/v6 disable sample-count scaling.
            t0_h = _fit_head_prepared(
                bridge_mode=bridge_mode, partial_cov_mode="marginal_epistemic", use_reanchor=True,
                protos_full=protos_full, protos_m=protos_full, seen_classes=seen_classes, fallback_scale=vlm.logit_scale,
                shrinkage=shrinkage, re_t=re_t, re_i=re_i, canon_bstats=t0_b, target_bstats=t0_b, scale_by_n=scale_by_n,
            )
            ab_heads["theta0_exp_bank"] = (t0_h, True)

    return {
        "protos_full": protos_full, "protos_raw": protos_raw, "unseen_protos_m": unseen_protos_m, "gap_op": gap_op,
        "unlab_biases": unlab_b, "cal_biases": cal_b, "re_t": re_t, "re_i": re_i,
        "ncm_head": ncm_head, "oas_head": oas_head, "zn_head": zn_head,
        "bank_floats": streaming_bank.memory_floats() if streaming_bank else 0,
        "ablation_heads": ab_heads,
    }


def score_arm_on_split(
    fitted: dict[str, Any], *, arm_name: str, kind: str, payload: dict[str, torch.Tensor], vlm: MultimodalVLM,
    unseen_protos_full: torch.Tensor, seen_classes: list[int], early_classes: list[int], late_classes: list[int],
    eval_rows: list[dict[str, Any]], eval_cache: dict[tuple[str, ...], torch.Tensor], eval0_t: torch.Tensor, eval0_i: torch.Tensor,
    store: PreprocessedTensorStore, eval_batch_size: int, use_amp: bool, profiler: Profiler, mg_heads: dict[str, Any] | None = None,
    precomputed_sigs: tuple[str, str] | None = None, already_loaded: bool = False,
    zero_support_by_tower: dict[str, list[int]] | None = None,
    initial_incomplete_classes: list[int] | None = None,
    collect_uid_preds: bool = False, sensitivity_excluded_class: int | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Score one fitted arm bundle against one evaluation split (dev or test) with cache-aware profiling."""
    cache_stats: dict[str, int] = {"cache_hits": 0, "cache_misses": 0}
    with profiler.track(f"e2e_arm:{arm_name}", n_samples=len(eval_rows)):
        with profiler.track(f"encode_eval:{arm_name}", n_samples=len(eval_rows)):
            dev_t, dev_i, dev_y = extract_paired_features_cached(
                vlm=vlm, kind=kind, payload=payload, records=eval_rows, tensor_store=store,
                batch_size=eval_batch_size, cache=eval_cache, use_amp=use_amp, stats_out=cache_stats,
                precomputed_sigs=precomputed_sigs, already_loaded=already_loaded,
            )
        profiler.records[f"encode_eval:{arm_name}"].update(cache_stats)
        profiler.records[f"eval_dev:{arm_name}"] = dict(profiler.records[f"encode_eval:{arm_name}"])

        with profiler.track(f"head_infer:{arm_name}", n_samples=len(eval_rows)):
            protos_full, protos_raw = fitted["protos_full"], fitted["protos_raw"]
            zt_raw, zi_raw = proto_logits(dev_t, protos_raw, seen_classes, vlm.logit_scale), proto_logits(dev_i, protos_raw, seen_classes, vlm.logit_scale)
            cross_raw = {"text": zt_raw, "image": zi_raw, "paired": 0.5 * (zt_raw + zi_raw)}
            raw_logits = mg_clip_eval_logits(dev_t, dev_i, cross_raw, mg_heads, seen_classes, vlm.logit_scale) if mg_heads is not None else cross_raw
            ev_kw = dict(sensitivity_excluded_class=sensitivity_excluded_class, classes=seen_classes, early_classes=early_classes, late_classes=late_classes, missing_mod_classes=initial_incomplete_classes or [], zero_support_by_tower=zero_support_by_tower)
            regimes: dict[str, Any] = {}
            boot_p: dict[str, torch.Tensor] = {}
            uid_preds: dict[str, dict[str, list[int]]] = {}

            def _score_reg(rg: str, lgs: dict[str, torch.Tensor]) -> dict[str, Any]:
                out_r = eval_view_suite(lgs, dev_y, **ev_kw)
                boot_p[rg] = lgs["paired"]
                if collect_uid_preds:
                    uid_preds[rg] = {vw: [seen_classes[i] for i in lgs[vw].argmax(-1).tolist()] for vw in ("text", "image", "paired") if vw in lgs}
                return out_r

            regimes["raw"] = _score_reg("raw", raw_logits)
            regimes["gr_clip"] = _score_reg("gr_clip", gr_clip_logits(dev_t, dev_i, protos_full, seen_classes, vlm.logit_scale, fitted["gap_op"]))
            for f_name, f_h in (("ncm", fitted["ncm_head"]), ("oas_lda", fitted["oas_head"])):
                regimes[f_name] = _score_reg(f_name, f_h.predict_views(dev_t, dev_i))
            if fitted["unlab_biases"] and fitted["cal_biases"]:
                unlab_b, cal_b = fitted["unlab_biases"], fitted["cal_biases"]
                unlab_l = {vw: (apply_bias(raw_logits[vw], unlab_b[vw]) if vw in unlab_b else raw_logits[vw]) for vw in ("text", "image", "paired")}
                cal_l = {vw: (apply_bias(raw_logits[vw], cal_b[vw]) if vw in cal_b else raw_logits[vw]) for vw in ("text", "image", "paired")}
                regimes["unlab_center"] = _score_reg("unlab_center", unlab_l)
                regimes["cal_bias"] = _score_reg("cal_bias", cal_l)
            re_t, re_i = fitted["re_t"], fitted["re_i"]
            dev_t_re, dev_i_re = apply_reanchor(dev_t, re_t), apply_reanchor(dev_i, re_i)
            if "control_head" in fitted:
                from mnarm.runners.iccv_v6_controls import control_logits
                for name, views in control_logits(fitted["control_head"], fitted["zn_head"],
                                                  (eval0_t, eval0_i), (dev_t_re, dev_i_re), (dev_t, dev_i),
                                                  fitted["gda_controls"], protos_full, seen_classes):
                    regimes[name] = _score_reg(name, views)
            regimes["zero_mnar"] = {
                **_score_reg("zero_mnar", fitted["zn_head"].predict_views(dev_t_re, dev_i_re)),
                "diagnostics": fitted["zn_head"].diagnostics,
                "reanchor": {"text_cos_after": re_t["cos_after"], "image_cos_after": re_i["cos_after"], "bank_floats": fitted["bank_floats"]},
            }

    up_self = fitted.get("unseen_protos_m")
    up_raw = up_self if up_self is not None else unseen_protos_full
    zt_u, zi_u = proto_logits(dev_t, up_raw, seen_classes, vlm.logit_scale), proto_logits(dev_i, up_raw, seen_classes, vlm.logit_scale)
    zt_u0, zi_u0 = proto_logits(dev_t, unseen_protos_full, seen_classes, vlm.logit_scale), proto_logits(dev_i, unseen_protos_full, seen_classes, vlm.logit_scale)
    zt_ur, zi_ur = proto_logits(dev_t_re, unseen_protos_full, seen_classes, vlm.logit_scale), proto_logits(dev_i_re, unseen_protos_full, seen_classes, vlm.logit_scale)
    enc_pres = {
        "unseen_prompt_paired_f1": float(eval_view_suite({"text": zt_u, "image": zi_u, "paired": 0.5 * (zt_u + zi_u)}, dev_y, seen_classes, early_classes, late_classes)["paired"]["macro_f1"]),
        "unseen_prompt_vs_theta0_f1": float(eval_view_suite({"text": zt_u0, "image": zi_u0, "paired": 0.5 * (zt_u0 + zi_u0)}, dev_y, seen_classes, early_classes, late_classes)["paired"]["macro_f1"]),
        "unseen_prompt_reanchored_f1": float(eval_view_suite({"text": zt_ur, "image": zi_ur, "paired": 0.5 * (zt_ur + zi_ur)}, dev_y, seen_classes, early_classes, late_classes)["paired"]["macro_f1"]),
        "retrieval": eval_retrieval_r1(dev_t, dev_i, ref_t=eval0_t, ref_i=eval0_i),
        "retrieval_reanchored": eval_retrieval_r1(dev_t_re, dev_i_re, ref_t=eval0_t, ref_i=eval0_i),
    }
    out_arm: dict[str, Any] = {"cone_drift": {"text": measure_cone_drift(dev_t, eval0_t), "image": measure_cone_drift(dev_i, eval0_i)}, "regimes": regimes, "encoder_preservation": enc_pres}
    if collect_uid_preds:
        out_arm["_uid_preds"] = uid_preds
    if mg_heads is not None and getattr(mg_heads.get("text"), "mgp_trace", None):
        out_arm["mgp_trace"] = dict(mg_heads["text"].mgp_trace)
    return out_arm, boot_p
