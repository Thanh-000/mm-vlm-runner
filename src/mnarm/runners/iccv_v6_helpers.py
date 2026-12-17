"""V6 Closed-Loop CS2-CL stage orchestration, Gram-Fisher evaluation, and paired bootstrap."""

from __future__ import annotations

from typing import Any, Callable

import torch

from mnarm.core.recipe import v6_enabled, v6_parameters
from mnarm.data import PreprocessedTensorStore
from mnarm.eval import holm_bonferroni_adjust, paired_bootstrap_diff
from mnarm.methods.closed_loop_v6 import (
    GramFisherConsolidator,
    build_stage_posterior_targets,
    train_closed_loop_v6_stage,
)
from mnarm.methods.merging import merge_task_deltas
from mnarm.methods.streaming_bank import StreamingClassBank
from mnarm.models.vlm import MultimodalVLM
from mnarm.runners.iccv_v6_controls import describe_swaps, matched_head
from mnarm.runners.iccv_arm_fit import fit_arm_bundle, score_arm_on_split
from mnarm.runners.stage_ops import collect_train_features_by_modality, encode_prompts_under_payload

CS2_CL_V6_ARMS = ("cs2_cl", "cs2_cl_em_opcm", "cs2_cl_gram_only")


def init_v6_state(config: dict[str, Any], vlm: MultimodalVLM) -> dict[str, Any]:
    """Initialize V6 closed-loop consolidator and canonical bank when enabled."""
    if not v6_enabled(config):
        return {}
    return {
        "consolidator": GramFisherConsolidator(vlm),
        "v6_bank": StreamingClassBank(),
        "v6_deltas": [],
        "v6_updates": [],
    }


def step_v6_stage(
    v6_state: dict[str, Any],
    *,
    config: dict[str, Any],
    want: Callable[[str], bool],
    vlm: MultimodalVLM,
    st: dict[str, Any],
    tf_b0_mod: dict[str, Any],
    tf_b0_pair: dict[str, Any],
    b0_cache: dict[str, dict[str, torch.Tensor]],
    protos_full: torch.Tensor,
    orig_prompts: list[str],
    new_c: list[int],
    seen_so_far: list[int],
    stage_idx: int,
    eff_bs_cfg: int,
    eff_micro_bs: int,
    eff_eval_bs: int,
    seed: int,
    use_amp: bool,
    store: PreprocessedTensorStore,
) -> None:
    """Capture frozen theta_0 layer Grams and run E->M closed-loop stage adaptation."""
    if not v6_state or not any(want(a) for a in CS2_CL_V6_ARMS):
        return
    mod_recs = st.get("bank_new_mod", st["fit"])
    pair_recs = st.get("bank_new_pair", st["fit"])
    consolidator: GramFisherConsolidator = v6_state["consolidator"]
    consolidator.record_stage(
        vlm=vlm, store=store, fit_records=st["fit"], mod_records=mod_recs,
        seen_so_far=seen_so_far, new_classes=new_c, stage_idx=stage_idx,
        is_completion=bool(st.get("is_completion", False)), batch_size=eff_eval_bs, use_amp=use_amp,
    )
    if not (want("cs2_cl") or want("cs2_cl_em_opcm")):
        return

    v6_bank: StreamingClassBank = v6_state["v6_bank"]
    targets = build_stage_posterior_targets(
        prev_bank=v6_bank, tf_b0_mod=tf_b0_mod, tf_b0_pair=tf_b0_pair,
        records=st["fit"], protos_full=protos_full, seen_so_far=seen_so_far,
        fallback_scale=vlm.logit_scale, shrinkage=config.get("shrinkage"),
    )
    params = v6_parameters(config)
    v6_s, meta = train_closed_loop_v6_stage(
        vlm=vlm, records=st["fit"], posterior_targets=targets, base0_cache=b0_cache,
        stage_idx=stage_idx, epochs=int(config["epochs"]),
        effective_batch_size=eff_bs_cfg, micro_batch_size=eff_micro_bs,
        lr=float(config["lr"]), weight_decay=float(config["weight_decay"]),
        seed=int(seed) + 5000, use_amp=use_amp, tensor_store=store,
        lam_par=params["v6_lam_par"],
        lam_perp=params["v6_lam_perp"],
        lam_bridge=params["v6_lam_bridge"],
    )
    v6_state["v6_updates"].append(meta)
    v6_state["v6_deltas"].append(vlm.extract_lora_delta(v6_s))

    tf_v6 = collect_train_features_by_modality(
        vlm=vlm, kind="lora", payload=v6_s, records=mod_recs,
        tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp,
    )
    tf_v6_pair = (
        tf_v6
        if pair_recs is mod_recs
        else collect_train_features_by_modality(
            vlm=vlm, kind="lora", payload=v6_s, records=pair_recs,
            tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp,
        )
    )
    pm = encode_prompts_under_payload(vlm=vlm, kind="lora", payload=v6_s, prompts=orig_prompts)
    idx_seen = [int(c) for c in seen_so_far]
    v6_bank.update_stage(
        u_expert_t=tf_v6["text_x"], u_base_t=tf_b0_mod["text_x"], y_t=tf_v6["text_y"],
        u_expert_i=tf_v6["image_x"], u_base_i=tf_b0_mod["image_x"], y_i=tf_v6["image_y"],
        paired_base_t=tf_b0_pair["paired_t"], paired_base_i=tf_b0_pair["paired_i"],
        paired_expert_t=tf_v6_pair.get("paired_t"), paired_expert_i=tf_v6_pair.get("paired_i"),
        protos_0=protos_full[idx_seen], protos_m=pm[idx_seen],
        reanchor_scale_by_n=True, reanchor_loo_guard=True,
    )


def eval_v6_arms(
    *,
    v6_state: dict[str, Any],
    base_cfg: dict[str, Any],
    ds: dict[str, Any],
    seen: list[int],
    exp_deltas: list[dict[str, torch.Tensor]],
    bank: StreamingClassBank,
    cal_recs: list[dict[str, Any]],
    cal0_fx: dict[str, torch.Tensor] | None,
    vlm: MultimodalVLM,
    protos_full: torch.Tensor,
    unseen_protos_full: torch.Tensor,
    store: PreprocessedTensorStore,
    eff_eval_bs: int,
    use_amp: bool,
    lora_rank_eff: int,
    sp_state: dict[str, dict[str, Any]],
    want_arm: Callable[[str], bool],
    zs_by_tw: dict[str, list[int]],
    init_inc_cls: list[int],
    sensitivity_excluded_class: int | None,
) -> None:
    """Evaluate CS2-CL V6 full arm and its 2x2 factorial ablations with paired bootstrap."""
    if not v6_state or not any(want_arm(a) for a in CS2_CL_V6_ARMS):
        return
    consolidator: GramFisherConsolidator = v6_state["consolidator"]
    params = v6_parameters(base_cfg)
    prior_a, ridge_f = params["v6_prior_alpha"], params["v6_ridge_frac"]
    fit_prof = sp_state[next(iter(sp_state))]["prof"]
    cal_cache: dict[tuple[str, ...], torch.Tensor] = {}
    shared_zn_cache: dict[Any, Any] = {}

    arm_specs: list[tuple[str, dict[str, torch.Tensor], StreamingClassBank]] = []
    if want_arm("cs2_cl") and v6_state["v6_deltas"]:
        with fit_prof.track("merge:cs2_cl"):
            d_cs2 = consolidator.consolidate(v6_state["v6_deltas"], prior_alpha=prior_a, ridge_frac=ridge_f)
        arm_specs.append(("cs2_cl", d_cs2, v6_state["v6_bank"]))
    if want_arm("cs2_cl_em_opcm") and v6_state["v6_deltas"]:
        with fit_prof.track("merge:cs2_cl_em_opcm"):
            d_em_op = merge_task_deltas(v6_state["v6_deltas"], "opcm", rank_per_task=lora_rank_eff)
        arm_specs.append(("cs2_cl_em_opcm", d_em_op, v6_state["v6_bank"]))
    if want_arm("cs2_cl_gram_only") and exp_deltas:
        with fit_prof.track("merge:cs2_cl_gram_only"):
            d_gr = consolidator.consolidate(exp_deltas, prior_alpha=prior_a, ridge_frac=ridge_f)
        arm_specs.append(("cs2_cl_gram_only", d_gr, bank))

    has_cur_p = callable(getattr(vlm, "encode_prompts_current", None))
    for aname, apayload, bnk in arm_specs:
        sigs_pair = (vlm.tower_digest("text", "delta", apayload), vlm.tower_digest("image", "delta", apayload))
        vlm.apply_dense_delta(apayload)
        fitted = fit_arm_bundle(
            arm_name=aname, kind="delta", payload=apayload, vlm=vlm, orig_prompts=ds["orig_prompts"],
            protos_full=protos_full, seen_classes=seen, cal_recs=cal_recs, train_recs=[],
            streaming_bank=bnk, cal0_fx=cal0_fx, store=store, eval_batch_size=eff_eval_bs, use_amp=use_amp,
            shrinkage=base_cfg.get("shrinkage"), profiler=fit_prof, mg_heads=None, cal_cache=cal_cache,
            precomputed_sigs=sigs_pair, already_loaded=has_cur_p, unseen_prompts=ds.get("unseen_prompts"),
            shared_zn_cache=shared_zn_cache, scale_by_n=True,
            bridge_mode="conjugate_bayes_v6", reanchor_loo_guard=True,
        )
        m_rec = fit_prof.records.get(f"merge:{aname}")
        for split, st in sp_state.items():
            if split == "dev" and aname == "cs2_cl" and v6_state.get("frozen_bank") is not None:
                head0 = matched_head(v6_state["frozen_bank"], protos_full, seen, vlm.logit_scale, base_cfg.get("shrinkage"))
                split_fit = {**fitted, "control_head": head0, "gda_controls": st.get("gda_controls", {})}
            else:
                split_fit = fitted
            if m_rec is not None:
                st["prof"].records[f"merge:{aname}"] = dict(m_rec)
            arec, blogits = score_arm_on_split(
                split_fit, arm_name=aname, kind="delta", payload=apayload, vlm=vlm, unseen_protos_full=unseen_protos_full,
                seen_classes=seen, early_classes=ds["early_classes"], late_classes=ds["late_classes"],
                eval_rows=st["rows"], eval_cache=st["cache"], eval0_t=st["e0_t"], eval0_i=st["e0_i"],
                store=store, eval_batch_size=eff_eval_bs, use_amp=use_amp, profiler=st["prof"], mg_heads=None,
                precomputed_sigs=sigs_pair, already_loaded=has_cur_p, zero_support_by_tower=zs_by_tw,
                initial_incomplete_classes=init_inc_cls, collect_uid_preds=True,
                sensitivity_excluded_class=sensitivity_excluded_class,
            )
            if "control_head" in split_fit:
                legacy = st["arms"]["theta0_frozen"]["regimes"]["zero_mnar"]["paired"]["macro_f1"]
                arec["matched_controls"] = describe_swaps(arec["regimes"], legacy)
            for rg, vws in arec.pop("_uid_preds").items():
                st["uid_preds"][f"{aname}:{rg}"] = vws
            st["arms"][aname], st["boot"][aname] = arec, blogits

    for st in sp_state.values():
        bmap = st["boot"]
        if "cs2_cl" not in bmap or "zero_mnar" not in bmap["cs2_cl"]:
            continue
        anc = bmap["cs2_cl"]["zero_mnar"]
        cl_ids = [str(r.get("group_id") or r.get("uid")) for r in st["rows"]]
        seed_i = int(st["cfg"]["seed"])
        refs = [
            ("cs2_cl_vs_theta0_frozen", bmap.get("theta0_frozen", {}).get("zero_mnar")),
            ("cs2_cl_vs_opcm", bmap.get("opcm", {}).get("zero_mnar")),
            ("cs2_cl_vs_tsvm", bmap.get("tsvm", {}).get("zero_mnar")),
            ("cs2_cl_vs_cs2_cl_em_opcm", bmap.get("cs2_cl_em_opcm", {}).get("zero_mnar")),
            ("cs2_cl_vs_cs2_cl_gram_only", bmap.get("cs2_cl_gram_only", {}).get("zero_mnar")),
            ("cs2_cl_vs_ranpac", bmap.get("ranpac", {}).get("raw")),
            ("cs2_cl_vs_fecam", bmap.get("fecam", {}).get("raw")),
        ]
        if "matched_controls" in st["arms"]["cs2_cl"]:
            refs.extend((f"cs2_cl_vs_{key}", bmap.get(key, {}).get("raw"))
                        for key in ("gda_clip_ks", "gda_clip_oas", "gda_clip_ks_val_a", "gda_clip_oas_val_a"))
            refs.extend((f"cs2_cl_vs_{key}", bmap["cs2_cl"][key])
                        for key in ("swap_b0t0i0", "swap_b1t0i0", "swap_b0t1i1"))
        b_raw = {lbl: paired_bootstrap_diff(anc, ref, st["y"], seen, seed=seed_i, cluster_ids=cl_ids) for lbl, ref in refs if ref is not None}
        st["arms"]["cs2_cl"]["v6_bootstrap"] = holm_bonferroni_adjust(b_raw)
