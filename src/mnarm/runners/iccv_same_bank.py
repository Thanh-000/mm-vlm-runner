"""Same-bank evaluation of merging operators, continual learners and analytic controls with CSS-CT."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import torch

from mnarm.core import _git_metadata, build_run_lock, compute_code_tree_sha256, current_hardware_signature, load_yaml, seed_everything, write_json_atomic
from mnarm.core.recipe import method_freeze
from mnarm.data import PreprocessedTensorStore, load_benchmark_contracts
from mnarm.methods import PALRLSClassifier, StreamingClassBank, train_mg_clip_stage
from mnarm.methods.pal_downdate import pal_replace_completion
from mnarm.models import MultimodalVLM
from mnarm.runners.iccv_eval import evaluate_protocol_splits
from mnarm.runners.iccv_report import render_protocol_report, write_ecosystem_master_summary, write_same_bank_suite_outputs
from mnarm.runners.iccv_gda import GDA_ARMS
from mnarm.runners.iccv_resume import _is_v21_valid, _requested_arms
from mnarm.runners.iccv_trajectory import record_stage_dev_snapshot, summarize_stage_trajectory
from mnarm.runners.iccv_uid_and_ckpt import accumulate_stage_bank, cached_base0_features
from mnarm.runners.iccv_v5_helpers import _lmnar_matches_tower_ce, finish_v5_joint_lmnar, init_v5_extras, step_v5_extras, update_stage_bank_v5
from mnarm.runners.stage_ops import collect_masked_cal_bundle, collect_train_features_by_modality, train_lora_stage

_cached_base0_features = cached_base0_features
_accumulate_stage_bank = accumulate_stage_bank


def run_single_protocol_same_bank(
    config: dict[str, Any], seq_inputs: Path, images_dir: Path, out_dir: Path,
    vlm: MultimodalVLM, protos_full: torch.Tensor, unseen_protos_full: torch.Tensor,
    store: PreprocessedTensorStore, dev_cache: dict[tuple[str, ...], torch.Tensor],
    base0_cache: dict[str, dict[str, torch.Tensor]] | None = None,
    confirm_freeze: bool = False,
) -> dict[str, Any]:
    """Run the configured same-bank mergers + seq_ft(CSS-CT) + seq_replay256 + MG-CLIP + PAL-RLS + joint_oracle."""
    allow_test = bool(confirm_freeze or config.get("confirm_freeze", False))
    if bool(config.get("allow_test", False)) and not allow_test:
        raise ValueError("ICCV Same-Bank benchmark forbids allow_test=True prior to final freeze.")
    seed = int(config["seed"])
    seed_everything(seed, deterministic=bool(config.get("deterministic", True)))
    use_amp = bool(config.get("use_amp", True)) and vlm.device == "cuda"
    vram_bytes = torch.cuda.get_device_properties(0).total_memory if (vlm.device == "cuda" and torch.cuda.is_available()) else 0
    is_l14 = str(config.get("backbone", "")).endswith("_l14")
    auto_eval_cap = (768 if is_l14 else 1536) if vram_bytes >= 75 * (1024 ** 3) else ((512 if is_l14 else 1024) if vram_bytes >= 36 * (1024 ** 3) else ((256 if is_l14 else 512) if vram_bytes >= 14 * (1024 ** 3) else int(config["eval_batch_size"])))
    eff_eval_bs = max(int(config["eval_batch_size"]), auto_eval_cap)
    eff_bs_cfg, cfg_mbs = int(config["effective_batch_size"]), int(config["micro_batch_size"])
    eff_micro_bs = eff_bs_cfg if (vram_bytes >= 36 * (1024 ** 3) and eff_bs_cfg <= 64 and eff_bs_cfg % max(cfg_mbs, 1) == 0) else cfg_mbs
    b0_cache = base0_cache if base0_cache is not None else {"text": {}, "image": {}}
    ds = load_benchmark_contracts(
        str(config.get("dataset", "crisismmd")), seq_inputs, images_dir, config["protocol"], allow_test=allow_test, seed=seed,
        split_seed=config.get("split_seed"), class_order_seed=config.get("class_order_seed"), mnar_missing_rate=float(config.get("mnar_missing_rate", 1.0)),
        text_source_mode=str(config.get("text_source_mode", "annotated_report")),
    )
    _requested_arms(config)
    if allow_test and not ds.get("test"):
        raise ValueError("Confirmatory evaluation requires a nonempty test split")
    repo_root = Path(__file__).resolve().parents[3]
    lock_cfg = {**config, "use_amp": bool(config.get("use_amp", True)), "allow_test": allow_test, **({"method_freeze": method_freeze(config)} if allow_test else {})}
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_start = build_run_lock(lock_cfg, repo_root=repo_root, dataset_hashes=ds["hashes"], status="in_progress")
    write_json_atomic(out_dir / "RUN_LOCK.json", lock_start)
    prov = {
        "run_id": lock_start["run_id"], "run_fingerprint": lock_start["run_fingerprint"],
        "git_commit": lock_start["git_commit"], "git_dirty": lock_start.get("git_dirty"),
        "code_tree_sha256": lock_start.get("code_tree_sha256"), "effective_deterministic": lock_start["effective_deterministic"],
        "turbo_kernels": lock_start["turbo_kernels"], "effective_use_amp": bool(use_amp),
        "has_uid_predictions": True, "optimizer_batch_policy": lock_start["optimizer_batch_policy"], "effective_micro_batch_size": eff_micro_bs, "effective_eval_batch_size": eff_eval_bs,
        **{k: lock_start.get(k) for k in ("amp_dtype", "bf16_supported", "gpu_name", "torch_version", "cuda_version", "svd_device", "mnarm_active_slots")},
        **{k: ds["hashes"].get(k) for k in ("dataset_manifest_sha256", "stage_contract_sha256", "observed_schedule_sha256", "exposure_schedule_sha256")},
    }
    arms_subset = {str(a) for a in config["arms_subset"]} if config.get("arms_subset") else None
    want = lambda a: arms_subset is None or a in arms_subset
    st4 = ds["stages"][-1]
    seen = st4["seen_classes"]
    dev_rows = [r for r in ds["dev"] if int(r["label"]) in set(seen)]

    exp_deltas: list[dict[str, torch.Tensor]] = []
    seq_mm_deltas: list[dict[str, torch.Tensor]] = []
    bank, b0_bank, seq_bank, seq_mm_bank, seq_tce_bank, seq_lmnar_bank, seq_rep_bank, mg_bank, joint_bank = (StreamingClassBank() for _ in range(9))
    pal = PALRLSClassifier(vlm.embed_dim, len(ds["orig_prompts"]), lam=1.0, seed=seed, auto_lam=True)
    is_v5 = str(config.get("recipe_version", "v4")).lower() in ("v5", "v6")
    exp_obj = str(config.get("expert_objective", "l_mnar" if is_v5 else "std_ce"))
    distill_lam = float(config.get("anchor_distill_lambda", 0.25 if is_v5 else 0.0))
    v5_extras = init_v5_extras(config, vlm, len(ds["orig_prompts"]), seed)
    seq_ft_state = seq_mm_state = seq_tce_state = seq_lmnar_state = seq_rep_state = mg_state = None
    tce_lmnar_synced = True
    mg_heads: dict[str, Any] = {}
    seen_so_far: list[int] = []
    fit_mask_by_uid: dict[str, dict[str, Any]] = {}
    stage_snaps, training_updates = [], []
    t0 = time.perf_counter()

    def _tr(arm_lbl: str, init_s: dict[str, torch.Tensor] | None, recs: list[dict[str, Any]], cls_l: list[int], obj: str, t_idx: int, s_off: int, grp: list[dict[str, Any]] | None = None, d_lam: float = 0.0) -> dict[str, torch.Tensor]:
        state, meta = train_lora_stage(
            vlm=vlm, init_lora=init_s, records=recs, protos_full=protos_full, seen_classes=cls_l, objective=obj, stage_idx=t_idx,
            epochs=int(config["epochs"]), effective_batch_size=eff_bs_cfg, micro_batch_size=eff_micro_bs, lr=float(config["lr"]),
            weight_decay=float(config["weight_decay"]), seed=seed + s_off, use_amp=use_amp, tensor_store=store, graph_records=grp,
            anchor_distill_lambda=d_lam, base0_cache=(b0_cache if d_lam > 0.0 else None),
        )
        training_updates.append({"arm": arm_lbl, "stage": t_idx, "seed_offset": s_off, "n_records": len(recs), **meta})
        return state

    for st in ds["stages"]:
        t = int(st["stage"])
        new_c = [int(c) for c in st["new_classes"]]
        old_c = [c for c in seen_so_far if c not in set(new_c)]
        seen_so_far = [int(c) for c in st["seen_classes"]]
        fit_cls = new_c if new_c else seen_so_far
        mod_recs, pair_recs = st.get("bank_new_mod", st["fit"]), st.get("bank_new_pair", st["fit"])
        for r in st["fit"]:
            fit_mask_by_uid[str(r["uid"])] = {"label": int(r["label"]), "mask": list(r["mask"])}

        tf_b0 = _cached_base0_features(vlm, st["fit"], store, eff_eval_bs, use_amp, b0_cache)
        tf_b0_mod = tf_b0 if mod_recs is st["fit"] else _cached_base0_features(vlm, mod_recs, store, eff_eval_bs, use_amp, b0_cache)
        tf_b0_pair = tf_b0 if pair_recs is st["fit"] else _cached_base0_features(vlm, pair_recs, store, eff_eval_bs, use_amp, b0_cache)
        def _upd_b(b_obj: StreamingClassBank, tf_st: dict[str, torch.Tensor | None], pl: dict[str, torch.Tensor] | None = None, tf_pr: dict[str, torch.Tensor | None] | None = None) -> None:
            update_stage_bank_v5(
                bank_obj=b_obj, tf_st=tf_st, tf_b0_mod=tf_b0_mod, tf_b0_pair=tf_b0_pair, is_v5=(is_v5 and b_obj is not b0_bank),
                vlm=vlm, payload=pl, protos_full=protos_full, orig_prompts=ds["orig_prompts"], seen_so_far=seen_so_far, tf_pair_exp=tf_pr,
            )

        _upd_b(b0_bank, tf_b0_mod)
        if st.get("is_completion") and t >= 2:
            old_b0 = _cached_base0_features(vlm, ds["stages"][t - 2]["fit"], store, eff_eval_bs, use_amp, b0_cache)
            pal_replace_completion(pal, old_b0["by_mask"], tf_b0["by_mask"])
        else:
            for m_views, (m_t, m_i, m_y) in tf_b0_mod["by_mask"].items():
                pal.update(m_t, m_i, m_y, m_views)
        step_v5_extras(
            v5_extras, config=config, want=want, vlm=vlm, tf_b0_mod=tf_b0_mod, records=st["fit"], protos_full=protos_full,
            orig_prompts=ds["orig_prompts"], old_c=old_c, new_c=new_c, seen_so_far=seen_so_far, stage_idx=t,
            eff_bs_cfg=eff_bs_cfg, eff_micro_bs=eff_micro_bs, eff_eval_bs=eff_eval_bs, seed=seed, use_amp=use_amp, store=store,
            st_dict=st, tf_b0_pair=tf_b0_pair, b0_cache=b0_cache,
        )

        need_exp = (not is_v5) or arms_subset is None or bool(arms_subset - {*GDA_ARMS, "theta0_frozen", "ranpac", "fecam", "pal_rls", "cs2_cl", "cs2_cl_em_opcm", "seq_ft", "seq_magmax", "seq_replay256", "seq_tower_ce", "seq_lmnar", "mg_clip", "mg_clip_verbatim", "joint_oracle", "joint_oracle_lmnar"})
        if need_exp:
            exp_s = _tr("stage_expert", None, st["fit"], fit_cls, exp_obj, t, 0, grp=(st["fit"] if exp_obj == "l_mnar" else None), d_lam=distill_lam)
            exp_deltas.append(vlm.extract_lora_delta(exp_s))
            tf_exp = collect_train_features_by_modality(vlm=vlm, kind="lora", payload=exp_s, records=mod_recs, tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp)
            tf_exp_pair = tf_exp if pair_recs is mod_recs else (collect_train_features_by_modality(vlm=vlm, kind="lora", payload=exp_s, records=pair_recs, tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp) if is_v5 else None)
            _upd_b(bank, tf_exp, pl=exp_s, tf_pr=tf_exp_pair)

        if t == 1 and not st["buffer_before"] and not st.get("is_completion", False) and not is_v5:
            if want("seq_ft"):
                seq_ft_state = {k: v.clone() for k, v in exp_s.items()}; _upd_b(seq_bank, tf_exp)
            if want("seq_magmax"):
                seq_mm_state = {k: v.clone() for k, v in exp_s.items()}; seq_mm_deltas.append(vlm.extract_lora_delta(seq_mm_state)); _upd_b(seq_mm_bank, tf_exp)
            if want("seq_replay256"):
                seq_rep_state = {k: v.clone() for k, v in exp_s.items()}; _upd_b(seq_rep_bank, tf_exp)
        else:
            if want("seq_ft"):
                seq_ft_state = _tr("seq_ft", seq_ft_state, st["fit"], seen_so_far, "std_ce", t, 1000)
                _accumulate_stage_bank(seq_bank, vlm, seq_ft_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)
            if want("seq_magmax"):
                seq_mm_state = _tr("seq_magmax", seq_mm_state, st["fit"], fit_cls, "std_ce", t, 1250); seq_mm_deltas.append(vlm.extract_lora_delta(seq_mm_state))
                _accumulate_stage_bank(seq_mm_bank, vlm, seq_mm_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)
            if want("seq_replay256"):
                fit_uids_t = {str(r["uid"]) for r in st["fit"]}
                rep_recs = st["fit"] + [r for r in st["buffer_before"] if str(r["uid"]) not in fit_uids_t]
                seq_rep_state = _tr("seq_replay256", seq_rep_state, rep_recs, seen_so_far, "std_ce", t, 2000)
                _accumulate_stage_bank(seq_rep_bank, vlm, seq_rep_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)

        tf_tce: dict[str, torch.Tensor | None] | None = None
        if want("seq_tower_ce"):
            seq_tce_state = _tr("seq_tower_ce", seq_tce_state, st["fit"], seen_so_far, "tower_ce", t, 1500)
            tf_tce = collect_train_features_by_modality(vlm=vlm, kind="lora", payload=seq_tce_state, records=mod_recs, tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp)
            _upd_b(seq_tce_bank, tf_tce)
        if want("seq_lmnar"):
            if want("seq_tower_ce") and tce_lmnar_synced and seq_tce_state is not None and _lmnar_matches_tower_ce(list(fit_mask_by_uid.values()), st["fit"], seen_so_far):
                seq_lmnar_state = {k: v.clone() for k, v in seq_tce_state.items()}
                assert tf_tce is not None
                _upd_b(seq_lmnar_bank, tf_tce)
                training_updates.append({**training_updates[-1], "arm": "seq_lmnar", "objective": "l_mnar", "reused_from": "seq_tower_ce"})
            else:
                tce_lmnar_synced = False
                seq_lmnar_state = _tr("seq_lmnar", seq_lmnar_state, st["fit"], seen_so_far, "l_mnar", t, 1500, grp=list(fit_mask_by_uid.values()))
                _accumulate_stage_bank(seq_lmnar_bank, vlm, seq_lmnar_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)
        if want("mg_clip") and bool(config.get("include_mg_clip", True)):
            mg_lr = float(config.get("mg_clip_lr", max(float(config["lr"]), 5e-4)))
            mg_tf: dict[str, Any] = {}
            mg_state, mg_heads = train_mg_clip_stage(
                vlm=vlm, prev_state=mg_state, mg_heads=mg_heads, records=st["fit"], protos_full=protos_full,
                old_classes=old_c if new_c else [], new_classes=new_c if new_c else seen_so_far, stage_idx=t, epochs=int(config["epochs"]),
                effective_batch_size=eff_bs_cfg, micro_batch_size=eff_micro_bs,
                lr=mg_lr, weight_decay=float(config["weight_decay"]), seed=seed + 3000, use_amp=use_amp, tensor_store=store,
                eval_batch_size=eff_eval_bs, orig_prompts=ds["orig_prompts"],
                out_train_feats=(mg_tf if mod_recs is st["fit"] else None),
            )
            tr_m = mg_heads["text"].mgp_trace.get(t, {})
            training_updates.append({"arm": "mg_clip", "stage": t, "seed_offset": 3000, "n_records": len(st["fit"]), "objective": "mg_clip", "optimizer_steps": tr_m.get("optimizer_steps", 0), "amp_overflow_retries": tr_m.get("amp_overflow_retries", 0)})
            if mg_tf and mod_recs is st["fit"]:
                _upd_b(mg_bank, mg_tf)
            else:
                _accumulate_stage_bank(mg_bank, vlm, mg_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)
        stage_snaps.append(record_stage_dev_snapshot(
            stage_idx=t, ds=ds, seen_so_far=seen_so_far, old_classes=old_c, cal_recs_t=st["calibration_latest_views"],
            exp_deltas=exp_deltas, bank=bank, seq_ft_state=seq_ft_state, seq_bank=seq_bank, seq_tce_state=seq_tce_state,
            seq_lmnar_state=seq_lmnar_state, seq_lmnar_bank=seq_lmnar_bank, seq_rep_state=seq_rep_state,
            mg_state=mg_state, mg_heads=mg_heads, vlm=vlm, protos_full=protos_full, store=store,
            dev_cache=dev_cache, eff_eval_bs=eff_eval_bs, use_amp=use_amp, shrinkage=config.get("shrinkage"),
        ))
        print(f"[{config['backbone']} {config['protocol']}] trained stage {t}/{len(ds['stages'])} ({time.perf_counter() - t0:.1f}s)", flush=True)

    joint_recs = st4["fit"] + st4["joint_before"]
    tf_b0_jn = _cached_base0_features(vlm, joint_recs, store, eff_eval_bs, use_amp, b0_cache) if (want("joint_oracle") or want("joint_oracle_lmnar")) else {}
    if want("joint_oracle"):
        joint_state = _tr("joint_oracle", None, joint_recs, seen, "std_ce", len(ds["stages"]), 4000)
        tf_jn = collect_train_features_by_modality(vlm=vlm, kind="lora", payload=joint_state, records=joint_recs, tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp)
        update_stage_bank_v5(bank_obj=joint_bank, tf_st=tf_jn, tf_b0_mod=tf_b0_jn, tf_b0_pair=tf_b0_jn, is_v5=is_v5, vlm=vlm, payload=joint_state, protos_full=protos_full, orig_prompts=ds["orig_prompts"], seen_so_far=seen)
    else:
        joint_state = {}
    finish_v5_joint_lmnar(v5_extras, want=want, tr_fn=_tr, vlm=vlm, joint_recs=joint_recs, seen=seen, n_stages=len(ds["stages"]), tf_b0_jn=tf_b0_jn, store=store, eff_eval_bs=eff_eval_bs, use_amp=use_amp, is_v5=is_v5, protos_full=protos_full, orig_prompts=ds["orig_prompts"])

    _, cal0_labels, cal0_fx = collect_masked_cal_bundle(
        vlm=vlm, kind="lora", payload={}, cal_recs=st4["calibration_latest_views"], store=store,
        protos_full=protos_full, seen_classes=seen, batch_size=eff_eval_bs, use_amp=use_amp,
    )
    v5_extras["cal0_labels"] = cal0_labels
    common_eval = dict(
        ds=ds, seen=seen, exp_deltas=exp_deltas, bank=bank, seq_ft_state=seq_ft_state, seq_bank=seq_bank,
        seq_mm_deltas=seq_mm_deltas, seq_mm_bank=seq_mm_bank, seq_lmnar_state=seq_lmnar_state, seq_lmnar_bank=seq_lmnar_bank,
        seq_rep_state=seq_rep_state, seq_rep_bank=seq_rep_bank, mg_state=mg_state, mg_bank=mg_bank, mg_heads=mg_heads,
        joint_state=joint_state, joint_recs=joint_recs, joint_bank=joint_bank, pal=pal, cal0_fx=cal0_fx,
        vlm=vlm, protos_full=protos_full, unseen_protos_full=unseen_protos_full, store=store, eff_eval_bs=eff_eval_bs, use_amp=use_amp,
        theta0_bank=b0_bank, seq_tce_state=seq_tce_state, seq_tce_bank=seq_tce_bank,
    )
    splits_spec: list[tuple[str, list[dict[str, Any]], dict[str, Any], dict[tuple[str, ...], torch.Tensor]]] = [
        ("dev", dev_rows, {**config, "use_amp": bool(config.get("use_amp", True)), "allow_test": False}, dev_cache),
    ]
    if allow_test and ds.get("test"):
        splits_spec.append(("test", [r for r in ds["test"] if int(r["label"]) in set(seen)], lock_cfg, {}))
    split_outs = evaluate_protocol_splits(
        splits=splits_spec, provenance=prov, stage_trajectory=summarize_stage_trajectory(stage_snaps),
        arms_subset=arms_subset, v5_extras=v5_extras, **common_eval,
    )
    if v5_extras.get("v6"):
        training_updates.extend(v5_extras["v6"].get("v6_updates", []))
    for result in split_outs.values():
        result["training_updates"] = training_updates
    payload_out = split_outs["dev"]
    u_dev = payload_out.pop("_uid_predictions_artifact", None)
    if u_dev is not None:
        write_json_atomic(out_dir / "UID_PREDICTIONS_dev.json", u_dev)
    write_json_atomic(out_dir / "ICCV_PROTOCOL_RESULTS.json", payload_out)
    render_protocol_report(payload_out, out_dir / "ICCV_PROTOCOL_REPORT.md")
    if "test" in split_outs:
        u_tst = split_outs["test"].pop("_uid_predictions_artifact", None)
        if u_tst is not None:
            write_json_atomic(out_dir / "UID_PREDICTIONS_test.json", u_tst)
        write_json_atomic(out_dir / "ICCV_PROTOCOL_TEST_RESULTS.json", split_outs["test"])
        render_protocol_report(split_outs["test"], out_dir / "ICCV_PROTOCOL_TEST_REPORT.md")
    if bool(config.get("save_checkpoints", False)):
        torch.save({"exp_deltas": exp_deltas, "provenance": prov}, out_dir / "STAGE_EXPERT_DELTAS.pt")
    write_json_atomic(out_dir / "RUN_LOCK.json", {**lock_start, "status": "completed", "completed_splits": list(split_outs.keys())})
    return payload_out


def run_iccv_same_bank(
    config: dict[str, Any], seq_inputs: Path, images_dir: Path, out_dir: Path,
    protocols: list[str] | tuple[str, ...] | None = None, resume: bool = False,
    model_override: str | None = None, vlm: MultimodalVLM | None = None, store: PreprocessedTensorStore | None = None,
    write_suite: bool = True, confirm_freeze: bool = False,
) -> dict[str, Any]:
    """Run unified Same-Bank ICCV evaluation across requested protocols sharing 1 VLM and cache."""
    allow_test = bool(confirm_freeze or config.get("confirm_freeze", False))
    if bool(config.get("allow_test", False)) and not allow_test:
        raise ValueError("ICCV Same-Bank benchmark forbids allow_test=True prior to final freeze.")
    protos = [str(p).upper() for p in (protocols or ("P4", "P3", "P2", "P1"))]
    device, backbone = str(config.get("device", "cuda" if torch.cuda.is_available() else "cpu")), str(config["backbone"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_name, seed_i, mnar_r, txt_mode = str(config.get("dataset", "crisismmd")), int(config.get("seed", 11)), float(config.get("mnar_missing_rate", 1.0)), str(config.get("text_source_mode", "annotated_report"))
    seed_everything(seed_i, deterministic=bool(config.get("deterministic", True)))
    base_ds = load_benchmark_contracts(ds_name, seq_inputs, images_dir, "P4", allow_test=allow_test, seed=seed_i, split_seed=config.get("split_seed"), class_order_seed=config.get("class_order_seed"), mnar_missing_rate=mnar_r, text_source_mode=txt_mode)
    _requested_arms(config)
    if allow_test and not base_ds.get("test"):
        raise ValueError("Confirmatory evaluation requires a nonempty test split")
    eff_rev = None if model_override else config.get("revision")
    protos_full: torch.Tensor | None = None
    unseen_protos: torch.Tensor | None = None
    dev_cache, base0_cache, per_proto, per_proto_test = {}, {"text": {}, "image": {}}, {}, {}
    repo_root = Path(__file__).resolve().parents[3]
    git_c, code_sha, turbo_b = _git_metadata(repo_root)["git_commit"], compute_code_tree_sha256(repo_root), os.environ.get("MNARM_TURBO_KERNELS", "0") == "1"
    exp_hw = current_hardware_signature(bool(config.get("use_amp", True)))

    for p in protos:
        p_out = out_dir / f"{backbone}_{p.lower()}"
        pcfg = {**config, "protocol": p, "revision": eff_rev, "use_amp": bool(config.get("use_amp", True)), "experiment": f"iccv_same_bank_{ds_name}_{backbone}_{p.lower()}", **({"model_override": model_override} if model_override else {})}
        p_hashes = base_ds["hashes"] if p == "P4" else load_benchmark_contracts(ds_name, seq_inputs, images_dir, p, allow_test=allow_test, seed=seed_i, split_seed=config.get("split_seed"), class_order_seed=config.get("class_order_seed"), mnar_missing_rate=mnar_r, text_source_mode=txt_mode)["hashes"]
        c_dev = _is_v21_valid(p_out / "ICCV_PROTOCOL_RESULTS.json", pcfg, p_hashes, p_out / "RUN_LOCK.json", expected_split="dev", expected_git_commit=git_c, expected_turbo=turbo_b, expected_code_tree_sha256=code_sha, expected_hw=exp_hw) if resume else None
        tcfg = {**pcfg, "allow_test": True, "method_freeze": method_freeze(pcfg)}
        c_tst = _is_v21_valid(p_out / "ICCV_PROTOCOL_TEST_RESULTS.json", tcfg, p_hashes, p_out / "RUN_LOCK.json", expected_split="test", expected_git_commit=git_c, expected_turbo=turbo_b, expected_code_tree_sha256=code_sha, expected_hw=exp_hw) if (resume and allow_test) else None
        if c_dev is not None and ((not allow_test) or (c_tst is not None)):
            per_proto[p] = c_dev
            if c_tst is not None:
                per_proto_test[p] = c_tst
        else:
            if vlm is None:
                vlm = MultimodalVLM(backbone, model_override or config["model_id"], device=device, rank=int(config["lora_rank"]), alpha=int(config["lora_alpha"]), revision=eff_rev, local_files_only=bool(model_override))
            if protos_full is None or unseen_protos is None:
                protos_full, unseen_protos = vlm.encode_prompts(base_ds["orig_prompts"]), vlm.encode_prompts(base_ds["unseen_prompts"])
            if store is None:
                store = PreprocessedTensorStore(base_ds["lookup"], vlm, max_cached_images=int(config.get("max_cached_images", 25000)), workers=int(config.get("workers", 0)), allow_bf16=bool(config.get("use_amp", True)))
            per_proto[p] = run_single_protocol_same_bank(pcfg, seq_inputs, images_dir, p_out, vlm, protos_full, unseen_protos, store, dev_cache, base0_cache=base0_cache, confirm_freeze=allow_test)
            if allow_test:
                loaded_t = _is_v21_valid(p_out / "ICCV_PROTOCOL_TEST_RESULTS.json", tcfg, p_hashes, p_out / "RUN_LOCK.json", expected_split="test", expected_git_commit=git_c, expected_turbo=turbo_b, expected_code_tree_sha256=code_sha, expected_hw=exp_hw)
                if loaded_t is None:
                    raise RuntimeError(f"{p}: confirmatory test result is missing or failed validation in {p_out}")
                per_proto_test[p] = loaded_t
        if write_suite:
            write_same_bank_suite_outputs(config, per_proto, out_dir, split_name="dev")
            if allow_test and per_proto_test:
                write_same_bank_suite_outputs({**config, "allow_test": True}, per_proto_test, out_dir, split_name="test")
    if write_suite:
        if allow_test and per_proto_test:
            write_same_bank_suite_outputs({**config, "allow_test": True}, per_proto_test, out_dir, split_name="test")
        return write_same_bank_suite_outputs(config, per_proto, out_dir, split_name="dev")
    return {"schema": "mnarm-iccv-same-bank-v4", "backbone": backbone, "allow_test": allow_test, "protocols": list(per_proto.keys())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for req_arg in ("--config", "--seq-inputs", "--images", "--out"):
        ap.add_argument(req_arg, type=Path, required=True)
    ap.add_argument("--protocols", nargs="+", default=["P4", "P3", "P2", "P1"])
    for flag in ("--resume", "--skip-suite-summary", "--confirm-freeze", "--save-checkpoints"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--arms-subset", nargs="+", type=str, default=None)
    ap.add_argument("--model-path", type=str, default=None)
    for int_arg in ("--seed", "--split-seed", "--class-order-seed"):
        ap.add_argument(int_arg, type=int, default=None)
    ap.add_argument("--mnar-missing-rate", type=float, default=None)
    ap.add_argument("--text-source-mode", type=str, default=None, choices=["annotated_report", "pre_annotation_only"])
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    for k_arg, k_cfg in (("seed", "seed"), ("split_seed", "split_seed"), ("class_order_seed", "class_order_seed"), ("mnar_missing_rate", "mnar_missing_rate"), ("text_source_mode", "text_source_mode"), ("arms_subset", "arms_subset")):
        if getattr(args, k_arg) is not None:
            cfg[k_cfg] = getattr(args, k_arg)
    if args.save_checkpoints:
        cfg["save_checkpoints"] = True
    summary = run_iccv_same_bank(cfg, args.seq_inputs, args.images, args.out, protocols=args.protocols, resume=args.resume, model_override=args.model_path, write_suite=not args.skip_suite_summary, confirm_freeze=args.confirm_freeze)
    print(f"[ICCV SAME-BANK DONE] {summary['backbone']} -> {list(summary['protocols'].keys()) if isinstance(summary['protocols'], dict) else list(summary['protocols'])}")


if __name__ == "__main__":
    main()
