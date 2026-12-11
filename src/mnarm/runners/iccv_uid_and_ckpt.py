"""Shared base0 caching, stream-exposure ledgers, 2x2 factorial contrasts, and UID prediction export."""

from __future__ import annotations

from typing import Any

import torch

from mnarm.core.determinism import hw_bf16_supported
from mnarm.data import PreprocessedTensorStore
from mnarm.eval import eval_retrieval_r1, eval_view_suite
from mnarm.methods import PALRLSClassifier, StreamingClassBank, fit_cal_bias, fit_unlabeled_center
from mnarm.models import MultimodalVLM, proto_logits
from mnarm.runners.stage_ops import collect_train_features_by_modality

def cached_base0_features(
    vlm: MultimodalVLM, records: list[dict[str, Any]], store: PreprocessedTensorStore, eval_bs: int, use_amp: bool,
    cache: dict[str, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    """Encode frozen theta_0 features keyed strictly by sample_id + modality mask."""
    uncached = [
        r for r in records
        if ("text" in r["mask"] and r["uid"] not in cache["text"])
        or ("image" in r["mask"] and r["uid"] not in cache["image"])
    ]
    if uncached:
        vlm.restore_base_weights()
        vlm.load_lora_state({})
        vlm.clip.eval()
        amp_on = bool(use_amp and vlm.device == "cuda")
        amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
        with torch.inference_mode():
            for views, batch in store.iter_batches(uncached, batch_size=eval_bs, shuffle=False):
                dev_inp = {k: v.to(vlm.device, non_blocking=True) for k, v in batch.items() if k not in ("label", "sample_id")}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                    ut = vlm.encode_text(dev_inp).float().cpu() if "text" in views else None
                    ui = vlm.encode_image(dev_inp).float().cpu() if "image" in views else None
                for pos, sid in enumerate(batch["sample_id"]):
                    uid_s = str(sid)
                    if ut is not None:
                        cache["text"].setdefault(uid_s, ut[pos])
                    if ui is not None:
                        cache["image"].setdefault(uid_s, ui[pos])
    tx, ty, ix, iy, pt, pi = [], [], [], [], [], []
    by_mask: dict[tuple[str, ...], tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]] = {}
    for views, grp in store.make_batch_specs(records, batch_size=max(1, len(records)), shuffle=False):
        gt = torch.stack([cache["text"][r["uid"]] for r in grp], 0) if "text" in views else None
        gi = torch.stack([cache["image"][r["uid"]] for r in grp], 0) if "image" in views else None
        gy = torch.tensor([int(r["label"]) for r in grp], dtype=torch.long)
        by_mask[views] = (gt, gi, gy)
        if gt is not None:
            tx.append(gt); ty.append(gy)
        if gi is not None:
            ix.append(gi); iy.append(gy)
        if gt is not None and gi is not None:
            pt.append(gt); pi.append(gi)
    return {
        "text_x": torch.cat(tx, 0) if tx else None, "text_y": torch.cat(ty, 0) if ty else None,
        "image_x": torch.cat(ix, 0) if ix else None, "image_y": torch.cat(iy, 0) if iy else None,
        "paired_t": torch.cat(pt, 0) if pt else None, "paired_i": torch.cat(pi, 0) if pi else None,
        "by_mask": by_mask,
    }


def accumulate_stage_bank(
    bank_obj: StreamingClassBank, vlm: MultimodalVLM, payload: dict[str, torch.Tensor],
    mod_recs: list[dict[str, Any]], b0_mod: dict[str, Any], b0_pair: dict[str, Any],
    store: PreprocessedTensorStore, eval_bs: int, use_amp: bool,
) -> None:
    tf_st = collect_train_features_by_modality(
        vlm=vlm, kind="lora", payload=payload, records=mod_recs, tensor_store=store, batch_size=eval_bs, use_amp=use_amp,
    )
    bank_obj.update_stage(
        u_expert_t=tf_st["text_x"], u_base_t=b0_mod["text_x"], y_t=tf_st["text_y"],
        u_expert_i=tf_st["image_x"], u_base_i=b0_mod["image_x"], y_i=tf_st["image_y"],
        paired_base_t=b0_pair["paired_t"], paired_base_i=b0_pair["paired_i"],
    )


def compute_stream_exposure_stats(ds: dict[str, Any], seen: list[int]) -> dict[str, Any]:
    """Compute per-modality observation counts across fit stages and unique fitted UIDs."""
    obs_cnt = {"text_only": 0, "image_only": 0, "paired": 0}
    uid_mods: dict[str, set[str]] = {}
    for st in ds.get("stages", []):
        for r in st.get("fit", ()):
            ms = sorted(set(r.get("mask", ())))
            if ms == ["text"]:
                obs_cnt["text_only"] += 1
            elif ms == ["image"]:
                obs_cnt["image_only"] += 1
            elif ms == ["image", "text"]:
                obs_cnt["paired"] += 1
            uid_mods.setdefault(str(r["uid"]), set()).update(ms)
    uid_cnt = {"text_only": 0, "image_only": 0, "paired": 0}
    for ms in uid_mods.values():
        s = sorted(ms)
        if s == ["text"]:
            uid_cnt["text_only"] += 1
        elif s == ["image"]:
            uid_cnt["image_only"] += 1
        elif s == ["image", "text"]:
            uid_cnt["paired"] += 1
    tot_obs = max(sum(obs_cnt.values()), 1)
    tot_uid = max(len(uid_mods), 1)
    return {
        "early_classes": [int(c) for c in ds.get("early_classes", [])],
        "late_classes": [int(c) for c in ds.get("late_classes", [])],
        "class_order": [int(c) for c in ds.get("class_order", seen)],
        "fit_obs_modality_counts": {**obs_cnt, "total": sum(obs_cnt.values())},
        "fit_obs_modality_shares": {k: round(v / tot_obs, 6) for k, v in obs_cnt.items()},
        "bank_uid_modality_counts": {**uid_cnt, "total": len(uid_mods)},
        "bank_uid_modality_shares": {k: round(v / tot_uid, 6) for k, v in uid_cnt.items()},
    }


def _arm_val(arms: dict[str, Any], arm: str, reg: str, key: str = "paired_f1") -> float | None:
    rg = arms.get(arm, {}).get("regimes", {}).get(reg)
    if not rg:
        return None
    if key == "paired_f1":
        v = rg.get("paired", {}).get("macro_f1")
    elif key in ("text", "image", "paired"):
        v = rg.get(key, {}).get("macro_f1")
    elif key == "view3_mean_f1":
        v = rg.get("summary", {}).get("view3_mean_f1")
    elif key == "zero_support_unimodal_recall":
        v = rg.get("summary", {}).get("zero_support_unimodal_recall")
    else:
        v = rg.get("paired", {}).get(key)
    return float(v) if v is not None else None


def _diff(a: float | None, b: float | None) -> float | None:
    return round(a - b, 6) if (a is not None and b is not None) else None


def compute_factorial_contrasts(
    arms: dict[str, Any],
    zero_support_by_tower: dict[str, list[int]],
    bootstrap: dict[str, Any] | None = None,
    *, completed_paired: bool = False,
) -> dict[str, Any]:
    """Compute the 2x2 Merge x Readout factorial contrasts within the exact same protocol/seed/bank."""
    has_zs = bool(zero_support_by_tower.get("text") or zero_support_by_tower.get("image"))
    zs_status = "not_applicable_completed_paired" if completed_paired else "not_applicable_all_towers_supported"
    if has_zs:
        zs_status = "active"
    boot = bootstrap or {}

    def _pair_contrast(a1: str, r1: str, a0: str, r0: str, bkey: str | None = None) -> dict[str, Any]:
        pf1 = _diff(_arm_val(arms, a1, r1, "paired_f1"), _arm_val(arms, a0, r0, "paired_f1"))
        return {
            "lhs": f"{a1}:{r1}",
            "rhs": f"{a0}:{r0}",
            "paired_f1": pf1,
            "macro_f1_by_view": {v: _diff(_arm_val(arms, a1, r1, v), _arm_val(arms, a0, r0, v))
                                 for v in ("text", "image", "paired")},
            "macro_f1_7cls": _diff(_arm_val(arms, a1, r1, "macro_f1_7cls"), _arm_val(arms, a0, r0, "macro_f1_7cls")),
            "view3_mean_f1": _diff(_arm_val(arms, a1, r1, "view3_mean_f1"), _arm_val(arms, a0, r0, "view3_mean_f1")),
            "zero_support_unimodal_recall": _diff(
                _arm_val(arms, a1, r1, "zero_support_unimodal_recall"),
                _arm_val(arms, a0, r0, "zero_support_unimodal_recall"),
            ) if has_zs else None,
            **({"bootstrap": boot[bkey]} if bkey and bkey in boot else {}),
        }

    t_z, t_n = _arm_val(arms, "tsvm", "zero_mnar"), _arm_val(arms, "tsvm", "ncm")
    m_z, m_n = _arm_val(arms, "mean", "zero_mnar"), _arm_val(arms, "mean", "ncm")
    did_f1 = round((t_z - t_n) - (m_z - m_n), 6) if None not in (t_z, t_n, m_z, m_n) else None
    did_v3 = _diff(
        _diff(_arm_val(arms, "tsvm", "zero_mnar", "view3_mean_f1"), _arm_val(arms, "tsvm", "ncm", "view3_mean_f1")),
        _diff(_arm_val(arms, "mean", "zero_mnar", "view3_mean_f1"), _arm_val(arms, "mean", "ncm", "view3_mean_f1")),
    )
    return {
        "zero_support_status": zs_status,
        "active_average_controls": {
            f"{lhs}_minus_{rhs}": _pair_contrast(lhs, "zero_mnar", rhs, "zero_mnar")
            for lhs, rhs in (("exposure", "mean"), ("tsvm", "exposure"), ("opcm", "exposure"))
        },
        "readout_css_minus_raw": {
            arm: _pair_contrast(arm, "zero_mnar", arm, "raw") for arm in ("tsvm", "mean")
        },
        "interaction_css_minus_raw_by_view": {
            v: _diff(_diff(_arm_val(arms, "tsvm", "zero_mnar", v), _arm_val(arms, "tsvm", "raw", v)),
                     _diff(_arm_val(arms, "mean", "zero_mnar", v), _arm_val(arms, "mean", "raw", v)))
            for v in ("text", "image", "paired")
        },
        "readout_gain_under_tsvm": {
            **_pair_contrast("tsvm", "zero_mnar", "tsvm", "ncm", "tsvm:zero_mnar_vs_tsvm:ncm"),
            "vs_oas_lda": _pair_contrast("tsvm", "zero_mnar", "tsvm", "oas_lda", "tsvm:zero_mnar_vs_tsvm:oas_lda"),
        },
        "merge_gain_under_css_ct": {
            **_pair_contrast("tsvm", "zero_mnar", "mean", "zero_mnar", "tsvm:zero_mnar_vs_mean:zero_mnar"),
            "under_ncm": _pair_contrast("tsvm", "ncm", "mean", "ncm"),
            "under_raw": _pair_contrast("tsvm", "raw", "mean", "raw"),
        },
        "system_gain_over_theta0_frozen": {
            **_pair_contrast("tsvm", "zero_mnar", "theta0_frozen", "zero_mnar", "tsvm:zero_mnar_vs_theta0_frozen:zero_mnar"),
            "vs_pal_rls_raw": _pair_contrast("tsvm", "zero_mnar", "pal_rls", "raw", "tsvm:zero_mnar_vs_pal_rls:raw"),
            "scope": "adapted_system_and_bank_vs_frozen_theta0",
        },
        "merge_readout_interaction_did": {
            "formula": "(tsvm:zero_mnar - tsvm:ncm) - (mean:zero_mnar - mean:ncm)",
            "paired_f1": did_f1,
            "view3_mean_f1": did_v3,
            **({"bootstrap": boot["did_tsvm_vs_mean_css_minus_ncm"]} if "did_tsvm_vs_mean_css_minus_ncm" in boot else {}),
        },
    }


def build_uid_predictions_artifact(
    split_name: str,
    eval_rows: list[dict[str, Any]],
    uid_preds_map: dict[str, dict[str, list[int]]],
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact per-UID discrete class-ID prediction artifact for post-hoc disagreement audits."""
    return {
        "schema": "mnarm-uid-predictions-v1",
        "split": str(split_name),
        "provenance": dict(provenance or {}),
        "uids": [str(r["uid"]) for r in eval_rows],
        "labels": [int(r["label"]) for r in eval_rows],
        "predictions": uid_preds_map,
    }


def compute_theta0_preservation(
    e0_t: torch.Tensor, e0_i: torch.Tensor, y: torch.Tensor,
    unseen_protos_full: torch.Tensor, seen: list[int], early: list[int], late: list[int], scale: float,
) -> dict[str, Any]:
    """Compute true frozen pretrained theta_0 encoder preservation metrics independent of adapted arms."""
    zt_u, zi_u = proto_logits(e0_t, unseen_protos_full, seen, scale), proto_logits(e0_i, unseen_protos_full, seen, scale)
    r1 = eval_retrieval_r1(e0_t, e0_i)
    ood_f1 = float(eval_view_suite({"text": zt_u, "image": zi_u, "paired": 0.5 * (zt_u + zi_u)}, y, seen, early, late)["paired"]["macro_f1"])
    return {"unseen_prompt_paired_f1": ood_f1, "unseen_prompt_vs_theta0_f1": ood_f1, "unseen_prompt_reanchored_f1": ood_f1, "retrieval": r1, "retrieval_reanchored": r1}


def fit_pal_cal_biases(
    pal: PALRLSClassifier, seen: list[int], cal_recs: list[dict[str, Any]],
    vlm: MultimodalVLM, store: PreprocessedTensorStore, eval_bs: int, use_amp: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if not cal_recs:
        return {}, {}
    vlm.restore_base_weights()
    vlm.zero_lora()
    vlm.clip.eval()
    amp_on = bool(use_amp and vlm.device == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and hw_bf16_supported()) else torch.float16
    cal_sc_p: dict[str, list[torch.Tensor]] = {"text": [], "image": [], "paired": []}
    cal_lb_p: dict[str, list[torch.Tensor]] = {"text": [], "image": [], "paired": []}
    with torch.inference_mode():
        for views, batch in store.iter_batches(cal_recs, batch_size=eval_bs, shuffle=False):
            dev_inp = {k: v.to(vlm.device, non_blocking=True) for k, v in batch.items() if k not in ("label", "sample_id")}
            lbl = batch["label"].clone()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_on):
                ut = vlm.encode_text(dev_inp).float().cpu() if "text" in views else None
                ui = vlm.encode_image(dev_inp).float().cpu() if "image" in views else None
            if ut is not None:
                cal_sc_p["text"].append(pal.predict_batch(ut, None, ("text",), seen)); cal_lb_p["text"].append(lbl)
            if ui is not None:
                cal_sc_p["image"].append(pal.predict_batch(None, ui, ("image",), seen)); cal_lb_p["image"].append(lbl)
            if ut is not None or ui is not None:
                cal_sc_p["paired"].append(pal.predict_batch(ut, ui, views, seen)); cal_lb_p["paired"].append(lbl)
    if not cal_sc_p["paired"]:
        return {}, {}
    cal_sc = {vw: torch.cat(ps, dim=0) for vw, ps in cal_sc_p.items() if ps}
    cal_lb = {vw: torch.cat(ls, dim=0) for vw, ls in cal_lb_p.items() if ls}
    return (
        {vw: fit_unlabeled_center(cal_sc[vw])["bias"] for vw in cal_sc},
        {vw: fit_cal_bias(cal_sc[vw], cal_lb[vw], seen)["bias"] for vw in cal_sc},
    )
