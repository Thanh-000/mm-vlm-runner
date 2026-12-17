"""Recipe v5 distillation helpers and opt-in verbatim author SOTA arm evaluators."""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch.nn import functional as F

from mnarm.data import PreprocessedTensorStore
from mnarm.runners.iccv_gda import init_gda, score_gda
from mnarm.eval import eval_retrieval_r1, eval_view_suite
from mnarm.methods.author_analytic_cl import (
    MultimodalFeCAMClassifier,
    MultimodalRanPACClassifier,
    analytic_model_cal_biases,
)
from mnarm.methods.l_mnar import analyze_co_observation_graph
from mnarm.methods.logit_controls import apply_bias, fit_cal_bias, fit_unlabeled_center
from mnarm.methods.merging import merge_task_deltas
from mnarm.methods.mg_clip_verbatim import (
    extract_mgclip_verbatim_features,
    mg_clip_verbatim_eval_logits,
    train_mg_clip_verbatim_stage,
)
from mnarm.methods.streaming_bank import StreamingClassBank
from mnarm.methods.val_scaled_merging import merge_dc_lora_strict, precollate_cal_batches, select_val_scaling_alpha
from mnarm.models.vlm import MultimodalVLM, l2_normalize, proto_logits

VAL_SCALED_SPECS = (
    ("opcm_val_a", "opcm"),
    ("tsvm_val_a", "tsvm"),
    ("iso_cts_val_a", "iso_cts"),
    ("dc_lora_val_a", "dc_lora"),
    ("ta_sum_val_a", "ta_sum"),
)


def compute_anchor_distill_loss(
    feats: dict[str, torch.Tensor],
    sample_ids: list[Any],
    base0_cache: dict[str, dict[str, torch.Tensor]] | None,
    device: str | torch.device,
    lam: float,
) -> torch.Tensor | None:
    """Isometric cosine-preservation penalty keeping adapted embeddings anchored to frozen theta_0."""
    if float(lam) <= 0.0 or not base0_cache:
        return None
    losses: list[torch.Tensor] = []
    for tw, feat in feats.items():
        tw_cache = base0_cache.get(tw)
        if feat is None or feat.shape[0] == 0 or not tw_cache:
            continue
        ref_rows = [tw_cache.get(str(sid)) for sid in sample_ids]
        if any(r is None for r in ref_rows):
            continue
        u0 = F.normalize(torch.stack(ref_rows, dim=0).to(device=device, dtype=torch.float32), dim=-1)  # type: ignore[arg-type]
        um = F.normalize(feat.float(), dim=-1)
        losses.append((1.0 - (um * u0).sum(dim=-1)).mean())
    if not losses:
        return None
    return float(lam) * torch.stack(losses).mean()


def update_stage_bank_v5(
    *, bank_obj: StreamingClassBank, tf_st: dict[str, torch.Tensor | None], tf_b0_mod: dict[str, Any], tf_b0_pair: dict[str, Any],
    is_v5: bool, vlm: MultimodalVLM | None = None, payload: dict[str, torch.Tensor] | None = None,
    protos_full: torch.Tensor | None = None, orig_prompts: list[str] | None = None, seen_so_far: list[int] | None = None,
    tf_pair_exp: dict[str, torch.Tensor | None] | None = None,
) -> None:
    """Update StreamingClassBank with exact v4 semantics or v5 adapted cross-moments & prompt anchors."""
    kw: dict[str, Any] = dict(
        u_expert_t=tf_st["text_x"], u_base_t=tf_b0_mod["text_x"], y_t=tf_st["text_y"],
        u_expert_i=tf_st["image_x"], u_base_i=tf_b0_mod["image_x"], y_i=tf_st["image_y"],
        paired_base_t=tf_b0_pair["paired_t"], paired_base_i=tf_b0_pair["paired_i"],
    )
    if is_v5:
        kw["reanchor_scale_by_n"] = False
        if tf_pair_exp is not None and tf_pair_exp.get("paired_t") is not None and tf_pair_exp.get("paired_i") is not None:
            kw["paired_expert_t"] = tf_pair_exp["paired_t"]
            kw["paired_expert_i"] = tf_pair_exp["paired_i"]
        elif tf_st.get("paired_t") is not None and tf_st.get("paired_i") is not None:
            kw["paired_expert_t"] = tf_st["paired_t"]
            kw["paired_expert_i"] = tf_st["paired_i"]
        if vlm is not None and payload is not None and protos_full is not None and orig_prompts is not None and seen_so_far:
            from mnarm.runners.stage_ops import encode_prompts_under_payload

            pm = encode_prompts_under_payload(vlm=vlm, kind="lora", payload=payload, prompts=orig_prompts)
            idx = [int(c) for c in seen_so_far]
            kw["protos_0"] = protos_full[idx]
            kw["protos_m"] = pm[idx]
    bank_obj.update_stage(**kw)


def _score_frozen_analytic_split(
    model: MultimodalRanPACClassifier | MultimodalFeCAMClassifier, dev0_t: torch.Tensor, dev0_i: torch.Tensor, dev_y: torch.Tensor,
    seen: list[int], early: list[int], late: list[int], unseen_protos: torch.Tensor, scale: float,
    unlab_b: dict[str, torch.Tensor], cal_b: dict[str, torch.Tensor], zs_by_tw: dict[str, list[int]],
    sensitivity_excluded_class: int | None, initial_incomplete_classes: list[int],
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    raw = model.predict_views(dev0_t, dev0_i, seen)
    groups = dict(missing_mod_classes=initial_incomplete_classes, zero_support_by_tower=zs_by_tw, sensitivity_excluded_class=sensitivity_excluded_class)
    regimes: dict[str, Any] = {"raw": eval_view_suite(raw, dev_y, seen, early, late, **groups)}
    boot_p: dict[str, torch.Tensor] = {"raw": raw["paired"]}
    uid_p: dict[str, dict[str, list[int]]] = {"raw": {vw: [seen[i] for i in raw[vw].argmax(-1).tolist()] for vw in ("text", "image", "paired")}}
    if unlab_b and cal_b:
        unlab_p = {vw: (apply_bias(raw[vw], unlab_b[vw]) if vw in unlab_b else raw[vw]) for vw in ("text", "image", "paired")}
        cal_p = {vw: (apply_bias(raw[vw], cal_b[vw]) if vw in cal_b else raw[vw]) for vw in ("text", "image", "paired")}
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


def _eval_mgclip_verbatim_splits(
    *, mgv_state: dict[str, torch.Tensor], mgv_heads: dict[str, Any], vlm: MultimodalVLM, ds: dict[str, Any],
    seen: list[int], cal_recs: list[dict[str, Any]], sp_state: dict[str, dict[str, Any]], store: PreprocessedTensorStore,
    eff_eval_bs: int, use_amp: bool, rank: int, zs_by_tw: dict[str, list[int]], init_inc_cls: list[int],
    sensitivity_excluded_class: int | None,
) -> None:
    unlab_b: dict[str, torch.Tensor] = {}
    cal_b: dict[str, torch.Tensor] = {}
    if cal_recs:
        ct, ci, cy, p_cal = extract_mgclip_verbatim_features(
            vlm=vlm, state=mgv_state, records=cal_recs, store=store, orig_prompts=ds["orig_prompts"],
            batch_size=eff_eval_bs, use_amp=use_amp, rank=rank, lora_alpha=1,
        )
        specs = store.make_batch_specs(cal_recs, batch_size=eff_eval_bs, shuffle=False)
        sc_p: dict[str, list[torch.Tensor]] = {"text": [], "image": [], "paired": []}
        lb_p: dict[str, list[torch.Tensor]] = {"text": [], "image": [], "paired": []}
        to = io = 0
        for views, chunk in specs:
            nc = len(chunk)
            lbl = torch.tensor([int(r["label"]) for r in chunk], dtype=torch.long)
            ut = ct[to : to + nc] if "text" in views else None
            ui = ci[io : io + nc] if "image" in views else None
            to += nc if "text" in views else 0
            io += nc if "image" in views else 0
            zt = proto_logits(ut, p_cal, seen, vlm.logit_scale) if ut is not None else None
            zi = proto_logits(ui, p_cal, seen, vlm.logit_scale) if ui is not None else None
            zp = 0.5 * (zt + zi) if (zt is not None and zi is not None) else (zt if zt is not None else zi)
            cross = {k: v for k, v in (("text", zt), ("image", zi), ("paired", zp)) if v is not None}
            mg_c = mg_clip_verbatim_eval_logits(ut, ui, cross, mgv_heads, seen)
            for vw, ten in mg_c.items():
                sc_p[vw].append(ten); lb_p[vw].append(lbl)
        cal_sc = {vw: torch.cat(ps, 0) for vw, ps in sc_p.items() if ps}
        cal_lb = {vw: torch.cat(ls, 0) for vw, ls in lb_p.items() if ls}
        unlab_b = {vw: fit_unlabeled_center(cal_sc[vw])["bias"] for vw in cal_sc}
        cal_b = {vw: fit_cal_bias(cal_sc[vw], cal_lb[vw], seen)["bias"] for vw in cal_sc}

    groups = dict(missing_mod_classes=init_inc_cls, zero_support_by_tower=zs_by_tw, sensitivity_excluded_class=sensitivity_excluded_class)
    for st in sp_state.values():
        dt, di, dy, p_m = extract_mgclip_verbatim_features(
            vlm=vlm, state=mgv_state, records=st["rows"], store=store, orig_prompts=ds["orig_prompts"],
            batch_size=eff_eval_bs, use_amp=use_amp, rank=rank, lora_alpha=1,
        )
        zt, zi = proto_logits(dt, p_m, seen, vlm.logit_scale), proto_logits(di, p_m, seen, vlm.logit_scale)
        raw_l = mg_clip_verbatim_eval_logits(dt, di, {"text": zt, "image": zi, "paired": 0.5 * (zt + zi)}, mgv_heads, seen)
        regimes: dict[str, Any] = {"raw": eval_view_suite(raw_l, dy, seen, ds["early_classes"], ds["late_classes"], **groups)}
        boot_p = {"raw": raw_l["paired"]}
        uid_p = {"raw": {vw: [seen[i] for i in raw_l[vw].argmax(-1).tolist()] for vw in ("text", "image", "paired")}}
        if unlab_b and cal_b:
            for rg, bmap in (("unlab_center", unlab_b), ("cal_bias", cal_b)):
                lg = {vw: (apply_bias(raw_l[vw], bmap[vw]) if vw in bmap else raw_l[vw]) for vw in ("text", "image", "paired")}
                regimes[rg] = eval_view_suite(lg, dy, seen, ds["early_classes"], ds["late_classes"], **groups)
                boot_p[rg] = lg["paired"]
                uid_p[rg] = {vw: [seen[i] for i in z.argmax(-1).tolist()] for vw, z in lg.items()}
        for rg, vws in uid_p.items():
            st["uid_preds"][f"mg_clip_verbatim:{rg}"] = vws
        st["arms"]["mg_clip_verbatim"] = {"regimes": regimes, "mgp_trace": dict(mgv_heads["text"].mgp_trace)}
        st["boot"]["mg_clip_verbatim"] = boot_p


def run_v5_optin_arms(
    *, v5_extras: dict[str, Any], base_cfg: dict[str, Any], ds: dict[str, Any], seen: list[int],
    exp_deltas: list[dict[str, torch.Tensor]], bank: StreamingClassBank, cal_recs: list[dict[str, Any]],
    vlm: MultimodalVLM, protos_full: torch.Tensor, unseen_protos_full: torch.Tensor, store: PreprocessedTensorStore,
    eff_eval_bs: int, use_amp: bool, lora_rank_eff: int, sp_state: dict[str, dict[str, Any]],
    run_arm_fn: Callable[[str, str, dict[str, torch.Tensor], StreamingClassBank | None, dict[str, Any] | None], None],
    want_arm: Callable[[str], bool], zs_by_tw: dict[str, list[int]], init_inc_cls: list[int],
    sensitivity_excluded_class: int | None, cal0_fx: dict[str, torch.Tensor] | None = None,
) -> None:
    """Evaluate opt-in v5 baselines (GDA-CLIP, RanPAC, FeCAM, MG-CLIP verbatim, DC-strict, val-scaled)."""
    if bool(base_cfg.get("include_author_sota_v5", False)):
        score_gda(
            v5_extras, want_arm, cal0_fx or {}, protos_full, seen, sp_state, ds,
            missing_mod_classes=init_inc_cls, zero_support_by_tower=zs_by_tw,
            sensitivity_excluded_class=sensitivity_excluded_class,
        )
        if want_arm("dc_lora_strict"):
            run_arm_fn("dc_lora_strict", "delta", merge_dc_lora_strict(exp_deltas, rank_per_task=lora_rank_eff), bank, None)
        if want_arm("joint_oracle_lmnar") and v5_extras.get("joint_lmnar_state") is not None:
            run_arm_fn("joint_oracle_lmnar", "lora", v5_extras["joint_lmnar_state"], v5_extras["joint_lmnar_bank"], None)
        for aname in ("ranpac", "fecam"):
            mdl = v5_extras.get(aname)
            if mdl is None or not want_arm(aname):
                continue
            ub, cb = analytic_model_cal_biases(mdl, seen, cal_recs, vlm, store, eff_eval_bs, use_amp)
            for st in sp_state.values():
                rec, boot = _score_frozen_analytic_split(
                    mdl, st["e0_t"], st["e0_i"], st["y"], seen, ds["early_classes"], ds["late_classes"],
                    unseen_protos_full, vlm.logit_scale, ub, cb, zs_by_tw, sensitivity_excluded_class, init_inc_cls,
                )
                for rg, vws in rec.pop("_uid_preds").items():
                    st["uid_preds"][f"{aname}:{rg}"] = vws
                st["arms"][aname], st["boot"][aname] = rec, boot
        if want_arm("mg_clip_verbatim") and v5_extras.get("mgv_state") is not None:
            _eval_mgclip_verbatim_splits(
                mgv_state=v5_extras["mgv_state"], mgv_heads=v5_extras["mgv_heads"], vlm=vlm, ds=ds, seen=seen,
                cal_recs=cal_recs, sp_state=sp_state, store=store, eff_eval_bs=eff_eval_bs, use_amp=use_amp,
                rank=lora_rank_eff, zs_by_tw=zs_by_tw, init_inc_cls=init_inc_cls,
                sensitivity_excluded_class=sensitivity_excluded_class,
            )

    if bool(base_cfg.get("val_scale_mergers", False)):
        alphas_cfg = base_cfg.get("val_scale_alphas")
        pre_cal = precollate_cal_batches(cal_recs, store, eff_eval_bs, vlm.device) if any(want_arm(a) for a, _ in VAL_SCALED_SPECS) else None
        for arm_lbl, base_m in VAL_SCALED_SPECS:
            if not want_arm(arm_lbl):
                continue
            d_raw = merge_task_deltas(exp_deltas, base_m, rank_per_task=lora_rank_eff)
            best_a, d_scaled, trace = select_val_scaling_alpha(
                vlm=vlm, delta_m=d_raw, cal_recs=cal_recs, store=store, protos_full=protos_full,
                seen_classes=seen, batch_size=eff_eval_bs, use_amp=use_amp, alphas=alphas_cfg, precollated_cal=pre_cal,
            )
            run_arm_fn(arm_lbl, "delta", d_scaled, bank, None)
            for st in sp_state.values():
                if arm_lbl in st["arms"]:
                    st["arms"][arm_lbl]["val_scaling"] = {"best_alpha": best_a, "n_cal": trace["n_cal"], "val_macro_f1": trace["val_macro_f1"]}

    if v5_extras.get("v6"):
        from mnarm.runners.iccv_v6_helpers import eval_v6_arms

        eval_v6_arms(
            v6_state=v5_extras["v6"], base_cfg=base_cfg, ds=ds, seen=seen, exp_deltas=exp_deltas, bank=bank,
            cal_recs=cal_recs, cal0_fx=cal0_fx, vlm=vlm, protos_full=protos_full, unseen_protos_full=unseen_protos_full,
            store=store, eff_eval_bs=eff_eval_bs, use_amp=use_amp, lora_rank_eff=lora_rank_eff, sp_state=sp_state,
            want_arm=want_arm, zs_by_tw=zs_by_tw, init_inc_cls=init_inc_cls, sensitivity_excluded_class=sensitivity_excluded_class,
        )


def init_v5_extras(config: dict[str, Any], vlm: MultimodalVLM, num_classes: int, seed: int) -> dict[str, Any]:
    """Initialize opt-in v5 baseline adaptations and v6 closed-loop state."""
    from mnarm.runners.iccv_v6_helpers import init_v6_state, v6_enabled

    extras: dict[str, Any] = {}
    if bool(config.get("include_author_sota_v5", False)):
        m_dim = int(config.get("ranpac_m_dim", 10000))
        subset = config.get("arms_subset")
        if not subset or "ranpac" in subset:
            extras["ranpac"] = MultimodalRanPACClassifier(vlm.embed_dim, num_classes, m_dim=m_dim, seed=seed, use_input_norm=True)
        if not subset or "fecam" in subset:
            extras["fecam"] = MultimodalFeCAMClassifier(vlm.embed_dim, alpha1=1.0, alpha2=0.0, shrink=True, norm_cov=True)
        extras.update({
            "gda": init_gda(vlm.embed_dim, subset),
            "mgv_state": None, "mgv_heads": {}, "joint_lmnar_state": None, "joint_lmnar_bank": StreamingClassBank(),
        })
    if v6_enabled(config):
        extras["v6"] = init_v6_state(config, vlm)
    return extras


def step_v5_extras(
    extras: dict[str, Any], *, config: dict[str, Any], want: Callable[[str], bool], vlm: MultimodalVLM,
    tf_b0_mod: dict[str, Any], records: list[dict[str, Any]], protos_full: torch.Tensor, orig_prompts: list[str],
    old_c: list[int], new_c: list[int], seen_so_far: list[int], stage_idx: int, eff_bs_cfg: int,
    eff_micro_bs: int, eff_eval_bs: int, seed: int, use_amp: bool, store: PreprocessedTensorStore,
    st_dict: dict[str, Any] | None = None, tf_b0_pair: dict[str, Any] | None = None,
    b0_cache: dict[str, dict[str, torch.Tensor]] | None = None,
) -> None:
    """Update RanPAC, FeCAM (from bank_new_mod only), verbatim MG-CLIP, and V6 closed-loop stage."""
    if not extras:
        return
    for model in extras.get("gda", {}).values():
        model.update_stage(tf_b0_mod["text_x"], tf_b0_mod["text_y"], tf_b0_mod["image_x"], tf_b0_mod["image_y"])
    if want("ranpac") and "ranpac" in extras:
        extras["ranpac"].update_stage(tf_b0_mod["text_x"], tf_b0_mod["text_y"], tf_b0_mod["image_x"], tf_b0_mod["image_y"])
    if want("fecam") and "fecam" in extras:
        extras["fecam"].update_stage(tf_b0_mod["text_x"], tf_b0_mod["text_y"], tf_b0_mod["image_x"], tf_b0_mod["image_y"])
    if want("mg_clip_verbatim") and "mgv_heads" in extras:
        extras["mgv_state"], extras["mgv_heads"] = train_mg_clip_verbatim_stage(
            vlm=vlm, prev_state=extras["mgv_state"], mg_heads=extras["mgv_heads"], records=records,
            protos_full=protos_full, old_classes=(old_c if new_c else []), new_classes=(new_c if new_c else seen_so_far),
            stage_idx=stage_idx, max_epochs=int(config.get("mg_verbatim_max_epochs", 1)),
            effective_batch_size=eff_bs_cfg, micro_batch_size=eff_micro_bs,
            lr=float(config.get("mg_verbatim_lr", 1e-3)), seed=seed + 3500, use_amp=use_amp,
            tensor_store=store, rank=int(getattr(vlm, "rank", config.get("lora_rank", 8))),
            lora_alpha=1, eval_batch_size=eff_eval_bs, orig_prompts=orig_prompts,
        )
    if extras.get("v6") and st_dict is not None and tf_b0_pair is not None and b0_cache is not None:
        from mnarm.runners.iccv_v6_helpers import step_v6_stage

        step_v6_stage(
            extras["v6"], config=config, want=want, vlm=vlm, st=st_dict, tf_b0_mod=tf_b0_mod,
            tf_b0_pair=tf_b0_pair, b0_cache=b0_cache, protos_full=protos_full, orig_prompts=orig_prompts,
            new_c=new_c, seen_so_far=seen_so_far, stage_idx=stage_idx, eff_bs_cfg=eff_bs_cfg,
            eff_micro_bs=eff_micro_bs, eff_eval_bs=eff_eval_bs, seed=seed, use_amp=use_amp, store=store,
        )


def finish_v5_joint_lmnar(
    extras: dict[str, Any], *, want: Callable[[str], bool], tr_fn: Callable[..., dict[str, torch.Tensor]],
    vlm: MultimodalVLM, joint_recs: list[dict[str, Any]], seen: list[int], n_stages: int, tf_b0_jn: dict[str, Any],
    store: PreprocessedTensorStore, eff_eval_bs: int, use_amp: bool, is_v5: bool, protos_full: torch.Tensor, orig_prompts: list[str],
) -> None:
    """Train unbiased joint_oracle_lmnar upper bound when include_author_sota_v5 is enabled."""
    if not extras or not want("joint_oracle_lmnar"):
        return
    from mnarm.runners.stage_ops import collect_train_features_by_modality

    st_j = tr_fn("joint_oracle_lmnar", None, joint_recs, seen, "l_mnar", n_stages, 4500, grp=joint_recs)
    extras["joint_lmnar_state"] = st_j
    tf_j = collect_train_features_by_modality(vlm=vlm, kind="lora", payload=st_j, records=joint_recs, tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp)
    update_stage_bank_v5(
        bank_obj=extras["joint_lmnar_bank"], tf_st=tf_j, tf_b0_mod=tf_b0_jn, tf_b0_pair=tf_b0_jn,
        is_v5=is_v5, vlm=vlm, payload=st_j, protos_full=protos_full, orig_prompts=orig_prompts, seen_so_far=seen,
    )


def _lmnar_matches_tower_ce(graph_records: list[dict[str, Any]], fit_records: list[dict[str, Any]], seen_classes: list[int]) -> bool:
    """Return True iff L_MNAR loss equals per-tower CE identically on every active tower in fit_records."""
    seen_s = sorted({int(c) for c in seen_classes})
    if len(seen_s) < 2:
        return True
    act_tws = {tw for r in fit_records for tw in r.get("mask", ()) if tw in ("text", "image")}
    if not act_tws:
        return True
    g = analyze_co_observation_graph(graph_records, seen_s)
    for tw in act_tws:
        if g["tower_supports"][tw] != seen_s:
            return False
        ps = [float(g["tower_propensities"][tw].get(c, 0.0)) for c in seen_s]
        if min(ps) <= 0.0 or (max(ps) - min(ps)) > 1e-12:
            return False
    return True
