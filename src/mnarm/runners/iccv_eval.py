"""Arm evaluation orchestration across dev/test splits with shared lossless calibration & fits."""

from __future__ import annotations

from typing import Any

import torch

from mnarm.data import PreprocessedTensorStore
from mnarm.eval import (
    Profiler,
    eval_retrieval_r1,
    eval_view_suite,
    evaluate_predictions_by_disagreement,
    holm_bonferroni_adjust,
    paired_bootstrap_diff,
    paired_bootstrap_interaction_diff,
)
from mnarm.eval.label_disagreement import evaluate_unseen_image_content
from mnarm.methods import (
    ALL_MERGE_METHODS,
    PALRLSClassifier,
    StreamingClassBank,
    apply_bias,
    apply_reanchor,
    fit_cal_bias,
    fit_unlabeled_center,
    merge_task_deltas,
)
from mnarm.models import MultimodalVLM, proto_logits
from mnarm.runners.pgm_arms import pgm_variants, run_pgm_arms
from mnarm.runners.iccv_arm_fit import (
    ABLATION_SPECS,
    fit_arm_bundle,
    fit_css_ct_with_reanchor,
    score_arm_on_split,
)
from mnarm.runners.iccv_uid_and_ckpt import (
    build_uid_predictions_artifact,
    compute_factorial_contrasts,
    compute_stream_exposure_stats,
    compute_theta0_preservation,
    fit_pal_cal_biases,
)
from mnarm.runners.stage_ops import extract_paired_features_cached


def evaluate_arm_all_regimes(
    *,
    arm_name: str, kind: str, payload: dict[str, torch.Tensor], vlm: MultimodalVLM,
    orig_prompts: list[str], protos_full: torch.Tensor, unseen_protos_full: torch.Tensor,
    seen_classes: list[int], early_classes: list[int], late_classes: list[int],
    dev_rows: list[dict[str, Any]], cal_recs: list[dict[str, Any]], dev_cache: dict[tuple[str, ...], torch.Tensor],
    dev0_t: torch.Tensor, dev0_i: torch.Tensor, train_recs: list[dict[str, Any]],
    streaming_bank: StreamingClassBank | None, cal0_fx: dict[str, torch.Tensor] | None,
    store: PreprocessedTensorStore, eval_batch_size: int, use_amp: bool,
    shrinkage: float | None, profiler: Profiler, mg_heads: dict[str, Any] | None = None,
    unseen_prompts: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Evaluate one merged/continual arm across all regimes on a single split."""
    fitted = fit_arm_bundle(
        arm_name=arm_name, kind=kind, payload=payload, vlm=vlm, orig_prompts=orig_prompts,
        protos_full=protos_full, seen_classes=seen_classes, cal_recs=cal_recs, train_recs=train_recs,
        streaming_bank=streaming_bank, cal0_fx=cal0_fx, store=store, eval_batch_size=eval_batch_size,
        use_amp=use_amp, shrinkage=shrinkage, profiler=profiler, mg_heads=mg_heads,
        unseen_prompts=unseen_prompts,
    )
    return score_arm_on_split(
        fitted, arm_name=arm_name, kind=kind, payload=payload, vlm=vlm, unseen_protos_full=unseen_protos_full,
        seen_classes=seen_classes, early_classes=early_classes, late_classes=late_classes,
        eval_rows=dev_rows, eval_cache=dev_cache, eval0_t=dev0_t, eval0_i=dev0_i, store=store,
        eval_batch_size=eval_batch_size, use_amp=use_amp, profiler=profiler, mg_heads=mg_heads,
    )


def _score_pal_rls_on_split(
    pal: PALRLSClassifier, dev0_t: torch.Tensor, dev0_i: torch.Tensor, dev_y: torch.Tensor,
    seen: list[int], early: list[int], late: list[int], unseen_protos: torch.Tensor, scale: float,
    unlab_b: dict[str, torch.Tensor], cal_b: dict[str, torch.Tensor],
    zs_by_tw: dict[str, list[int]] | None = None, sensitivity_excluded_class: int | None = None,
    initial_incomplete_classes: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    pal_raw = pal.predict_views(dev0_t, dev0_i, seen)
    groups = dict(missing_mod_classes=initial_incomplete_classes, zero_support_by_tower=zs_by_tw,
                  sensitivity_excluded_class=sensitivity_excluded_class)
    regimes: dict[str, Any] = {"raw": eval_view_suite(pal_raw, dev_y, seen, early, late, **groups)}
    boot_p: dict[str, torch.Tensor] = {"raw": pal_raw["paired"]}
    uid_p: dict[str, dict[str, list[int]]] = {"raw": {vw: [seen[i] for i in pal_raw[vw].argmax(-1).tolist()] for vw in ("text", "image", "paired")}}
    if unlab_b and cal_b:
        unlab_p = {vw: (apply_bias(pal_raw[vw], unlab_b[vw]) if vw in unlab_b else pal_raw[vw]) for vw in ("text", "image", "paired")}
        cal_p = {vw: (apply_bias(pal_raw[vw], cal_b[vw]) if vw in cal_b else pal_raw[vw]) for vw in ("text", "image", "paired")}
        regimes["unlab_center"] = eval_view_suite(unlab_p, dev_y, seen, early, late, **groups)
        regimes["cal_bias"] = eval_view_suite(cal_p, dev_y, seen, early, late, **groups)
        boot_p["unlab_center"], boot_p["cal_bias"] = unlab_p["paired"], cal_p["paired"]
        for regime, scores in (("unlab_center", unlab_p), ("cal_bias", cal_p)):
            uid_p[regime] = {vw: [seen[i] for i in z.argmax(-1).tolist()] for vw, z in scores.items()}
    zt_u, zi_u = proto_logits(dev0_t, unseen_protos, seen, scale), proto_logits(dev0_i, unseen_protos, seen, scale)
    r1 = eval_retrieval_r1(dev0_t, dev0_i)
    ood_f1 = float(eval_view_suite({"text": zt_u, "image": zi_u, "paired": 0.5 * (zt_u + zi_u)}, dev_y, seen, early, late)["paired"]["macro_f1"])
    enc = {"unseen_prompt_paired_f1": ood_f1, "unseen_prompt_vs_theta0_f1": ood_f1, "unseen_prompt_reanchored_f1": ood_f1, "retrieval": r1, "retrieval_reanchored": r1}
    return {"cone_drift": {"text": {"theta_deg": 0.0}, "image": {"theta_deg": 0.0}}, "regimes": regimes, "encoder_preservation": enc, "_uid_preds": uid_p}, boot_p


def eval_pal_rls_arm(
    pal: PALRLSClassifier, dev0_t: torch.Tensor, dev0_i: torch.Tensor, dev_y: torch.Tensor,
    seen: list[int], early: list[int], late: list[int], unseen_protos: torch.Tensor, scale: float,
    cal_recs: list[dict[str, Any]], vlm: MultimodalVLM, store: PreprocessedTensorStore, eval_bs: int, use_amp: bool,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Evaluate frozen-feature PAL-RLS analytic baseline across raw and masked cal regimes."""
    unlab_b, cal_b = fit_pal_cal_biases(pal, seen, cal_recs, vlm, store, eval_bs, use_amp)
    return _score_pal_rls_on_split(pal, dev0_t, dev0_i, dev_y, seen, early, late, unseen_protos, scale, unlab_b, cal_b)


def evaluate_protocol_splits(
    *,
    splits: list[tuple[str, list[dict[str, Any]], dict[str, Any], dict[tuple[str, ...], torch.Tensor]]],
    ds: dict[str, Any], seen: list[int], exp_deltas: list[dict[str, torch.Tensor]], bank: StreamingClassBank,
    seq_ft_state: dict[str, torch.Tensor] | None, seq_bank: StreamingClassBank,
    seq_mm_deltas: list[dict[str, torch.Tensor]], seq_mm_bank: StreamingClassBank,
    seq_lmnar_state: dict[str, torch.Tensor] | None, seq_lmnar_bank: StreamingClassBank,
    seq_rep_state: dict[str, torch.Tensor] | None, seq_rep_bank: StreamingClassBank,
    mg_state: dict[str, torch.Tensor] | None, mg_bank: StreamingClassBank, mg_heads: dict[str, Any],
    joint_state: dict[str, torch.Tensor], joint_recs: list[dict[str, Any]], joint_bank: StreamingClassBank, pal: PALRLSClassifier,
    cal0_fx: dict[str, torch.Tensor], vlm: MultimodalVLM, protos_full: torch.Tensor, unseen_protos_full: torch.Tensor,
    store: PreprocessedTensorStore, eff_eval_bs: int, use_amp: bool,
    theta0_bank: StreamingClassBank | None = None,
    seq_tce_state: dict[str, torch.Tensor] | None = None,
    seq_tce_bank: StreamingClassBank | None = None,
    provenance: dict[str, Any] | None = None,
    stage_trajectory: dict[str, Any] | None = None,
    arms_subset: set[str] | None = None,
    v5_extras: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Merge & fit once per arm, then score identically across all requested splits (dev and/or test)."""
    del joint_recs
    cal_recs = ds["stages"][-1]["calibration_latest_views"]
    base_cfg = splits[0][2]
    lora_rank_eff = int(getattr(vlm, "rank", base_cfg.get("lora_rank", 8)))
    fit_uids_all = [str(r["uid"]) for st in ds["stages"] for r in st.get("fit", ())]
    bm_all = [r for st in ds["stages"] for r in st.get("bank_new_mod", st.get("fit", ()))]
    bt_uids = {str(r["uid"]) for r in bm_all if "text" in r.get("mask", ())}
    bi_uids = {str(r["uid"]) for r in bm_all if "image" in r.get("mask", ())}
    obs_t_c = {int(r["label"]) for r in bm_all if "text" in r.get("mask", ())}
    obs_i_c = {int(r["label"]) for r in bm_all if "image" in r.get("mask", ())}
    paired_fit_complete = bool(fit_uids_all) and set(fit_uids_all) == bt_uids == bi_uids
    zs_by_tw = {"text": sorted(set(seen) - obs_t_c), "image": sorted(set(seen) - obs_i_c)}
    init_inc_cls = sorted({int(r["label"]) for st in ds["stages"] for r in st.get("fit", ()) if int(r["label"]) in set(seen) and len(r.get("mask", ())) < 2})
    proto_stats = {
        "unique_fit_uids": len(set(fit_uids_all)), "total_fit_observations": len(fit_uids_all),
        "stage_fit_counts": [len(st.get("fit", ())) for st in ds["stages"]],
        "new_classes_per_stage": [len(st.get("new_classes", ())) for st in ds["stages"]],
        "bank_mod_rows": len(bm_all), "bank_text_uids": len(bt_uids), "bank_image_uids": len(bi_uids),
        "initial_incomplete_classes": init_inc_cls, "zero_support_classes_by_tower": zs_by_tw, "cal_count": len(cal_recs),
        **compute_stream_exposure_stats(ds, seen),
        **({"event_overlap": ds["event_overlap"]} if ds.get("event_overlap") else {}),
    }
    cal_cache: dict[tuple[str, ...], torch.Tensor] = {}
    shared_zn_cache: dict[Any, Any] = {}

    sp_state: dict[str, dict[str, Any]] = {}
    for sp_name, rows, cfg, cache in splits:
        prof = Profiler()
        e0_t, e0_i, e_y = extract_paired_features_cached(
            vlm=vlm, kind="lora", payload={}, records=rows, tensor_store=store, batch_size=eff_eval_bs, cache=cache, use_amp=use_amp,
        )
        sp_state[sp_name] = {
            "rows": rows, "cfg": cfg, "cache": cache, "prof": prof, "e0_t": e0_t, "e0_i": e0_i, "y": e_y,
            "arms": {}, "boot": {}, "ablation": {}, "uid_preds": {},
        }

    fit_prof = sp_state[splits[0][0]]["prof"]

    def _run_arm(aname: str, akind: str, apayload: dict[str, torch.Tensor], bnk: StreamingClassBank | None, mgh: dict[str, Any] | None) -> None:
        sigs_pair = (vlm.tower_digest("text", akind, apayload), vlm.tower_digest("image", akind, apayload))
        if akind == "lora":
            vlm.restore_base_weights()
            vlm.load_lora_state(apayload)
        else:
            vlm.apply_dense_delta(apayload)
        has_cur_p = callable(getattr(vlm, "encode_prompts_current", None))
        sbn_flag = str(base_cfg.get("recipe_version", "v4")).lower() not in ("v5", "v6")
        fitted = fit_arm_bundle(
            arm_name=aname, kind=akind, payload=apayload, vlm=vlm, orig_prompts=ds["orig_prompts"],
            protos_full=protos_full, seen_classes=seen, cal_recs=cal_recs, train_recs=[],
            streaming_bank=bnk, cal0_fx=cal0_fx, store=store, eval_batch_size=eff_eval_bs, use_amp=use_amp,
            shrinkage=base_cfg.get("shrinkage"), profiler=fit_prof, mg_heads=mgh, cal_cache=cal_cache,
            include_ablations=(aname == "tsvm"), theta0_bank=theta0_bank if aname == "tsvm" else None,
            precomputed_sigs=sigs_pair, already_loaded=has_cur_p, unseen_prompts=ds.get("unseen_prompts"),
            shared_zn_cache=shared_zn_cache, scale_by_n=sbn_flag,
        )
        fit_rec = fit_prof.records.get(f"fit_zero_mnar:{aname}")
        for sp_name, st in sp_state.items():
            if fit_rec is not None and f"fit_zero_mnar:{aname}" not in st["prof"].records:
                st["prof"].records[f"fit_zero_mnar:{aname}"] = dict(fit_rec)
            arec, blogits = score_arm_on_split(
                fitted, arm_name=aname, kind=akind, payload=apayload, vlm=vlm, unseen_protos_full=unseen_protos_full,
                seen_classes=seen, early_classes=ds["early_classes"], late_classes=ds["late_classes"],
                eval_rows=st["rows"], eval_cache=st["cache"], eval0_t=st["e0_t"], eval0_i=st["e0_i"],
                store=store, eval_batch_size=eff_eval_bs, use_amp=use_amp, profiler=st["prof"], mg_heads=mgh,
                precomputed_sigs=sigs_pair, already_loaded=has_cur_p, zero_support_by_tower=zs_by_tw,
                initial_incomplete_classes=init_inc_cls, collect_uid_preds=True, sensitivity_excluded_class=sensitivity_excluded_class,
            )
            for regime, views in arec.pop("_uid_preds").items():
                st["uid_preds"][f"{aname}:{regime}"] = views
            st["arms"][aname], st["boot"][aname] = arec, blogits
            if aname == "tsvm":
                tsvm_t, tsvm_i, _ = extract_paired_features_cached(
                    vlm=vlm, kind="delta", payload=apayload, records=st["rows"], tensor_store=store,
                    batch_size=eff_eval_bs, cache=st["cache"], use_amp=use_amp,
                    precomputed_sigs=sigs_pair, already_loaded=has_cur_p,
                )
                for ab_name, (ab_h, use_re) in fitted["ablation_heads"].items():
                    tx_ab, ix_ab = (apply_reanchor(tsvm_t, fitted["re_t"]), apply_reanchor(tsvm_i, fitted["re_i"])) if use_re else (tsvm_t, tsvm_i)
                    st["ablation"][ab_name] = eval_view_suite(ab_h.predict_views(tx_ab, ix_ab), st["y"], seen, ds["early_classes"], ds["late_classes"], missing_mod_classes=init_inc_cls, zero_support_by_tower=zs_by_tw, sensitivity_excluded_class=sensitivity_excluded_class)

    sensitivity_excluded_class = 7 if ds.get("name") == "crisismmd" else None
    for m in ALL_MERGE_METHODS:
        if arms_subset is not None and m not in arms_subset:
            continue
        with fit_prof.track(f"merge:{m}"):
            delta_m = merge_task_deltas(exp_deltas, m, rank_per_task=lora_rank_eff)
        m_rec = fit_prof.records[f"merge:{m}"]
        for st in sp_state.values():
            st["prof"].records[f"merge:{m}"] = dict(m_rec)
        _run_arm(m, "delta", delta_m, bank, None)
        del delta_m

    pgm_specs = pgm_variants(base_cfg)
    if pgm_specs:
        run_pgm_arms(
            variants=pgm_specs, ds=ds, exp_deltas=exp_deltas, bank=bank, cal_recs=cal_recs, vlm=vlm, store=store,
            eff_eval_bs=eff_eval_bs, lora_rank_eff=lora_rank_eff, zs_by_tw=zs_by_tw, fit_prof=fit_prof,
            sp_state=sp_state, run_arm_fn=_run_arm, want_arm=lambda a: arms_subset is None or a in arms_subset,
        )

    want_arm = lambda a: arms_subset is None or a in arms_subset
    seq_mm_merged = merge_task_deltas(seq_mm_deltas, "magmax", rank_per_task=lora_rank_eff) if (want_arm("seq_magmax") and seq_mm_deltas) else {}
    traj_specs: list[tuple[str, str, dict[str, torch.Tensor], StreamingClassBank | None, dict[str, Any] | None]] = [
        *([("theta0_frozen", "lora", {}, theta0_bank, None)] if theta0_bank is not None and want_arm("theta0_frozen") else []),
        *([("seq_ft", "lora", seq_ft_state or {}, seq_bank, None)] if want_arm("seq_ft") else []),
        *([("seq_magmax", "delta", seq_mm_merged, seq_mm_bank, None)] if want_arm("seq_magmax") else []),
        *([("seq_tower_ce", "lora", seq_tce_state or {}, seq_tce_bank, None)] if seq_tce_bank is not None and want_arm("seq_tower_ce") else []),
        *([("seq_lmnar", "lora", seq_lmnar_state or {}, seq_lmnar_bank, None)] if want_arm("seq_lmnar") else []),
        *([("seq_replay256", "lora", seq_rep_state or {}, seq_rep_bank, None)] if want_arm("seq_replay256") else []),
        *([("mg_clip", "lora", mg_state, mg_bank, mg_heads)] if want_arm("mg_clip") and bool(base_cfg.get("include_mg_clip", True)) and mg_state is not None else []),
        *([("joint_oracle", "lora", joint_state, joint_bank, None)] if want_arm("joint_oracle") else []),
    ]
    for aname, akind, apayload, bnk, mgh in traj_specs:
        _run_arm(aname, akind, apayload, bnk, mgh)

    if bool(base_cfg.get("include_author_sota_v5", False)) or bool(base_cfg.get("val_scale_mergers", False)) or bool(base_cfg.get("include_cs2_cl_v6", False)) or str(base_cfg.get("recipe_version", "")).lower() == "v6":
        from mnarm.runners.iccv_v5_helpers import run_v5_optin_arms

        if v5_extras and v5_extras.get("v6") and want_arm("theta0_frozen") and want_arm("cs2_cl"):
            v5_extras["v6"]["frozen_bank"] = theta0_bank
        run_v5_optin_arms(
            v5_extras=v5_extras or {}, base_cfg=base_cfg, ds=ds, seen=seen, exp_deltas=exp_deltas, bank=bank,
            cal_recs=cal_recs, vlm=vlm, protos_full=protos_full, unseen_protos_full=unseen_protos_full, store=store,
            eff_eval_bs=eff_eval_bs, use_amp=use_amp, lora_rank_eff=lora_rank_eff, sp_state=sp_state,
            run_arm_fn=_run_arm, want_arm=want_arm, zs_by_tw=zs_by_tw, init_inc_cls=init_inc_cls,
            sensitivity_excluded_class=sensitivity_excluded_class, cal0_fx=cal0_fx,
        )

    run_pal = want_arm("pal_rls")
    unlab_pal, cal_pal = fit_pal_cal_biases(pal, seen, cal_recs, vlm, store, eff_eval_bs, use_amp) if run_pal else ({}, {})
    out_by_split: dict[str, dict[str, Any]] = {}
    for sp_name, _, cfg, _ in splits:
        st = sp_state[sp_name]
        if run_pal:
            pal_rec, pal_boot = _score_pal_rls_on_split(
                pal, st["e0_t"], st["e0_i"], st["y"], seen, ds["early_classes"], ds["late_classes"],
                unseen_protos_full, vlm.logit_scale, unlab_pal, cal_pal, zs_by_tw=zs_by_tw,
                sensitivity_excluded_class=sensitivity_excluded_class, initial_incomplete_classes=init_inc_cls,
            )
            u_pal = pal_rec.pop("_uid_preds", None)
            if u_pal:
                for rk, rv in u_pal.items():
                    st["uid_preds"][f"pal_rls:{rk}"] = rv
            st["arms"]["pal_rls"], st["boot"]["pal_rls"] = pal_rec, pal_boot
        enc_pres_sp = compute_theta0_preservation(
            st["e0_t"], st["e0_i"], st["y"], unseen_protos_full, seen, ds["early_classes"], ds["late_classes"], vlm.logit_scale,
        )
        boot_map = st["boot"]
        boot_in: dict[str, dict[str, Any]] = {}
        if "tsvm" in boot_map and "zero_mnar" in boot_map["tsvm"]:
            anchor = boot_map["tsvm"]["zero_mnar"]
            boot_refs = [
                ("tsvm:zero_mnar_vs_tsvm:raw", boot_map["tsvm"].get("raw")), ("tsvm:zero_mnar_vs_tsvm:gr_clip", boot_map["tsvm"].get("gr_clip")),
                ("tsvm:zero_mnar_vs_tsvm:cal_bias", boot_map["tsvm"].get("cal_bias")), ("tsvm:zero_mnar_vs_knots:cal_bias", boot_map.get("knots", {}).get("cal_bias")),
                ("tsvm:zero_mnar_vs_iso_c:cal_bias", boot_map.get("iso_c", {}).get("cal_bias")), ("tsvm:zero_mnar_vs_iso_cts:cal_bias", boot_map.get("iso_cts", {}).get("cal_bias")),
                ("tsvm:zero_mnar_vs_wudi:cal_bias", boot_map.get("wudi", {}).get("cal_bias")), ("tsvm:zero_mnar_vs_dop:cal_bias", boot_map.get("dop", {}).get("cal_bias")),
                ("tsvm:zero_mnar_vs_dc_lora:cal_bias", boot_map.get("dc_lora", {}).get("cal_bias")), ("tsvm:zero_mnar_vs_tsvm:ncm", boot_map["tsvm"].get("ncm")),
                ("tsvm:zero_mnar_vs_tsvm:oas_lda", boot_map["tsvm"].get("oas_lda")),
                ("tsvm:zero_mnar_vs_mean:zero_mnar", boot_map.get("mean", {}).get("zero_mnar")),
                ("tsvm:zero_mnar_vs_seq_magmax:ncm", boot_map.get("seq_magmax", {}).get("ncm")),
                ("tsvm:zero_mnar_vs_seq_tower_ce:raw", boot_map.get("seq_tower_ce", {}).get("raw")),
                ("tsvm:zero_mnar_vs_seq_lmnar:raw", boot_map.get("seq_lmnar", {}).get("raw")),
                ("tsvm:zero_mnar_vs_theta0_frozen:zero_mnar", boot_map.get("theta0_frozen", {}).get("zero_mnar")),
                ("tsvm:zero_mnar_vs_mg_clip:raw", boot_map.get("mg_clip", {}).get("raw")), ("tsvm:zero_mnar_vs_pal_rls:raw", boot_map.get("pal_rls", {}).get("raw")),
            ]
            cl_ids = [str(r.get("group_id") or r.get("uid")) for r in st["rows"]]
            boot_in = {lbl: paired_bootstrap_diff(anchor, ref, st["y"], seen, seed=int(cfg["seed"]), cluster_ids=cl_ids) for lbl, ref in boot_refs if ref is not None}
            if "ncm" in boot_map["tsvm"] and "mean" in boot_map and "zero_mnar" in boot_map["mean"] and "ncm" in boot_map["mean"]:
                boot_in["did_tsvm_vs_mean_css_minus_ncm"] = paired_bootstrap_interaction_diff(
                    boot_map["tsvm"]["zero_mnar"], boot_map["tsvm"]["ncm"],
                    boot_map["mean"]["zero_mnar"], boot_map["mean"]["ncm"], st["y"], seen, seed=int(cfg["seed"]), cluster_ids=cl_ids,
                )
        bootstrap = holm_bonferroni_adjust(boot_in)
        mod_lbls = ds.get("modality_labels", {}).get(sp_name)
        disagree = evaluate_predictions_by_disagreement(st["uid_preds"], st["rows"], mod_lbls, seen) if mod_lbls else None
        shared_uids = ds.get("shared_image_uids", {}).get(sp_name)
        sensitivity = evaluate_unseen_image_content(st["uid_preds"], st["rows"], shared_uids, seen) if shared_uids is not None else None
        out_by_split[sp_name] = {
            **({"unseen_image_content": sensitivity} if sensitivity is not None else {}),
            "schema": "mnarm-iccv-protocol-v4", "split": sp_name, "config": cfg, "protocol_stats": proto_stats,
            "provenance": dict(provenance or {}), **({"stage_trajectory": {**stage_trajectory, "split": "dev"}} if stage_trajectory is not None else {}),
            "arms": st["arms"], "ablation_tsvm": st["ablation"], "bootstrap": bootstrap,
            "factorial_contrasts": compute_factorial_contrasts(st["arms"], zs_by_tw, bootstrap,
                completed_paired=cfg.get("protocol") in ("P1", "P2") and paired_fit_complete),
            **({"label_disagreement_analysis": disagree} if disagree is not None else {}),
            "uid_predictions_file": f"UID_PREDICTIONS_{sp_name}.json",
            "_uid_predictions_artifact": build_uid_predictions_artifact(sp_name, st["rows"], st["uid_preds"], provenance),
            "theta0_preservation": enc_pres_sp, "profiling": st["prof"].records,
        }
    return out_by_split


def evaluate_protocol_split(
    *,
    config: dict[str, Any], ds: dict[str, Any], eval_rows: list[dict[str, Any]], split_name: str,
    seen: list[int], exp_deltas: list[dict[str, torch.Tensor]], bank: StreamingClassBank,
    seq_ft_state: dict[str, torch.Tensor] | None, seq_bank: StreamingClassBank,
    seq_mm_deltas: list[dict[str, torch.Tensor]], seq_mm_bank: StreamingClassBank,
    seq_lmnar_state: dict[str, torch.Tensor] | None, seq_lmnar_bank: StreamingClassBank,
    seq_rep_state: dict[str, torch.Tensor] | None, seq_rep_bank: StreamingClassBank,
    mg_state: dict[str, torch.Tensor] | None, mg_bank: StreamingClassBank, mg_heads: dict[str, Any],
    joint_state: dict[str, torch.Tensor], joint_recs: list[dict[str, Any]], joint_bank: StreamingClassBank, pal: PALRLSClassifier,
    cal0_fx: dict[str, torch.Tensor], vlm: MultimodalVLM, protos_full: torch.Tensor, unseen_protos_full: torch.Tensor,
    store: PreprocessedTensorStore, feat_cache: dict[tuple[str, ...], torch.Tensor], eff_eval_bs: int, use_amp: bool,
) -> dict[str, Any]:
    """Evaluate all 14 mergers + continual/SOTA tracks + ablations + bootstrap on one split (dev or test)."""
    return evaluate_protocol_splits(
        splits=[(split_name, eval_rows, config, feat_cache)], ds=ds, seen=seen, exp_deltas=exp_deltas, bank=bank,
        seq_ft_state=seq_ft_state, seq_bank=seq_bank, seq_mm_deltas=seq_mm_deltas, seq_mm_bank=seq_mm_bank,
        seq_lmnar_state=seq_lmnar_state, seq_lmnar_bank=seq_lmnar_bank, seq_rep_state=seq_rep_state, seq_rep_bank=seq_rep_bank,
        mg_state=mg_state, mg_bank=mg_bank, mg_heads=mg_heads, joint_state=joint_state, joint_recs=joint_recs, joint_bank=joint_bank,
        pal=pal, cal0_fx=cal0_fx, vlm=vlm, protos_full=protos_full, unseen_protos_full=unseen_protos_full, store=store,
        eff_eval_bs=eff_eval_bs, use_amp=use_amp,
    )[split_name]
