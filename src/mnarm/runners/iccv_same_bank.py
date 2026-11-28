"""Unified ICCV Same-Bank benchmark runner: 14 verbatim mergers + VLM-CL/Analytic SOTA vs CSS-CT."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from mnarm.core import _git_metadata, build_run_lock, load_yaml, seed_everything, write_json_atomic
from mnarm.data import PreprocessedTensorStore, load_benchmark_contracts
from mnarm.data.replay_and_hashes import is_resume_config_and_lock_valid
from mnarm.methods import PALRLSClassifier, StreamingClassBank, train_mg_clip_stage
from mnarm.models import MultimodalVLM
from mnarm.runners.iccv_eval import evaluate_protocol_splits
from mnarm.runners.iccv_report import render_protocol_report, write_ecosystem_master_summary, write_same_bank_suite_outputs
from mnarm.runners.iccv_trajectory import record_stage_dev_snapshot, summarize_stage_trajectory
from mnarm.runners.stage_ops import collect_masked_cal_bundle, collect_train_features_by_modality, train_lora_stage


def _cached_base0_features(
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
        amp_dtype = torch.bfloat16 if (amp_on and torch.cuda.is_bf16_supported()) else torch.float16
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


def _accumulate_stage_bank(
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


def run_single_protocol_same_bank(
    config: dict[str, Any], seq_inputs: Path, images_dir: Path, out_dir: Path,
    vlm: MultimodalVLM, protos_full: torch.Tensor, unseen_protos_full: torch.Tensor,
    store: PreprocessedTensorStore, dev_cache: dict[tuple[str, ...], torch.Tensor],
    base0_cache: dict[str, dict[str, torch.Tensor]] | None = None,
    confirm_freeze: bool = False,
) -> dict[str, Any]:
    """Run all 14 author mergers + seq_ft(CSS-CT) + seq_replay256 + MG-CLIP + PAL-RLS + joint_oracle."""
    allow_test = bool(confirm_freeze or config.get("confirm_freeze", False))
    if bool(config.get("allow_test", False)) and not allow_test:
        raise ValueError("ICCV Same-Bank benchmark forbids allow_test=True prior to final freeze.")
    seed = int(config["seed"])
    seed_everything(seed, deterministic=bool(config.get("deterministic", True)))
    use_amp = bool(config.get("use_amp", True)) and vlm.device == "cuda"
    vram_bytes = torch.cuda.get_device_properties(0).total_memory if (vlm.device == "cuda" and torch.cuda.is_available()) else 0
    is_l14 = str(config.get("backbone", "")).endswith("_l14")
    auto_eval_cap = (512 if is_l14 else 1024) if vram_bytes >= 40 * (1024 ** 3) else ((256 if is_l14 else 512) if vram_bytes >= 14 * (1024 ** 3) else int(config["eval_batch_size"]))
    eff_eval_bs = max(int(config["eval_batch_size"]), auto_eval_cap)
    b0_cache = base0_cache if base0_cache is not None else {"text": {}, "image": {}}
    ds = load_benchmark_contracts(
        str(config.get("dataset", "crisismmd")), seq_inputs, images_dir, config["protocol"], allow_test=allow_test, seed=seed,
        split_seed=config.get("split_seed"), class_order_seed=config.get("class_order_seed"), mnar_missing_rate=float(config.get("mnar_missing_rate", 1.0)),
    )
    repo_root = Path(__file__).resolve().parents[3]
    lock_cfg = {**config, "use_amp": bool(config.get("use_amp", True)), "allow_test": allow_test, **({"method_freeze": "CSS-CT-v4"} if allow_test else {})}
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_start = build_run_lock(lock_cfg, repo_root=repo_root, dataset_hashes=ds["hashes"], status="in_progress")
    write_json_atomic(out_dir / "RUN_LOCK.json", lock_start)
    prov = {
        "run_id": lock_start["run_id"], "run_fingerprint": lock_start["run_fingerprint"],
        "git_commit": lock_start["git_commit"], "effective_deterministic": lock_start["effective_deterministic"],
        "turbo_kernels": lock_start["turbo_kernels"], "effective_use_amp": bool(use_amp),
        "dataset_manifest_sha256": ds["hashes"].get("dataset_manifest_sha256"),
        "stage_contract_sha256": ds["hashes"].get("stage_contract_sha256"),
    }

    st4 = ds["stages"][-1]
    seen = st4["seen_classes"]
    dev_rows = [r for r in ds["dev"] if int(r["label"]) in set(seen)]

    exp_deltas: list[dict[str, torch.Tensor]] = []
    seq_mm_deltas: list[dict[str, torch.Tensor]] = []
    bank, b0_bank, seq_bank, seq_mm_bank, seq_tce_bank, seq_lmnar_bank, seq_rep_bank, mg_bank, joint_bank = (StreamingClassBank() for _ in range(9))
    pal = PALRLSClassifier(vlm.embed_dim, len(ds["orig_prompts"]), lam=1.0, seed=seed, auto_lam=True)
    seq_ft_state = seq_mm_state = seq_tce_state = seq_lmnar_state = seq_rep_state = mg_state = None
    mg_heads: dict[str, Any] = {}
    seen_so_far: list[int] = []
    fit_mask_hist: list[dict[str, Any]] = []
    stage_snaps: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _tr(init_s: dict[str, torch.Tensor] | None, recs: list[dict[str, Any]], cls_l: list[int], obj: str, t_idx: int, s_off: int, grp: list[dict[str, Any]] | None = None) -> dict[str, torch.Tensor]:
        return train_lora_stage(
            vlm=vlm, init_lora=init_s, records=recs, protos_full=protos_full, seen_classes=cls_l,
            objective=obj, stage_idx=t_idx, epochs=int(config["epochs"]),
            effective_batch_size=int(config["effective_batch_size"]), micro_batch_size=int(config["micro_batch_size"]),
            lr=float(config["lr"]), weight_decay=float(config["weight_decay"]), seed=seed + s_off, use_amp=use_amp, tensor_store=store, graph_records=grp,
        )[0]

    for st in ds["stages"]:
        t = int(st["stage"])
        new_c = [int(c) for c in st["new_classes"]]
        old_c = [c for c in seen_so_far if c not in set(new_c)]
        seen_so_far = [int(c) for c in st["seen_classes"]]
        fit_cls = new_c if new_c else seen_so_far
        mod_recs, pair_recs = st.get("bank_new_mod", st["fit"]), st.get("bank_new_pair", st["fit"])
        fit_mask_hist.extend({"label": int(r["label"]), "mask": list(r["mask"])} for r in st["fit"])

        tf_b0 = _cached_base0_features(vlm, st["fit"], store, eff_eval_bs, use_amp, b0_cache)
        tf_b0_mod = tf_b0 if mod_recs is st["fit"] else _cached_base0_features(vlm, mod_recs, store, eff_eval_bs, use_amp, b0_cache)
        tf_b0_pair = tf_b0 if pair_recs is st["fit"] else _cached_base0_features(vlm, pair_recs, store, eff_eval_bs, use_amp, b0_cache)
        def _upd_b(b_obj: StreamingClassBank, tf_st: dict[str, torch.Tensor | None]) -> None:
            b_obj.update_stage(u_expert_t=tf_st["text_x"], u_base_t=tf_b0_mod["text_x"], y_t=tf_st["text_y"], u_expert_i=tf_st["image_x"], u_base_i=tf_b0_mod["image_x"], y_i=tf_st["image_y"], paired_base_t=tf_b0_pair["paired_t"], paired_base_i=tf_b0_pair["paired_i"])

        _upd_b(b0_bank, tf_b0_mod)
        for m_views, (m_t, m_i, m_y) in tf_b0["by_mask"].items():
            pal.update(m_t, m_i, m_y, m_views)

        exp_s = _tr(None, st["fit"], fit_cls, "std_ce", t, 0)
        exp_deltas.append(vlm.extract_lora_delta(exp_s))
        tf_exp = collect_train_features_by_modality(vlm=vlm, kind="lora", payload=exp_s, records=mod_recs, tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp)
        _upd_b(bank, tf_exp)

        if t == 1 and not st["buffer_before"] and not st.get("is_completion", False):
            seq_ft_state = {k: v.clone() for k, v in exp_s.items()}
            seq_mm_state = {k: v.clone() for k, v in exp_s.items()}
            seq_rep_state = {k: v.clone() for k, v in exp_s.items()}
            seq_mm_deltas.append(vlm.extract_lora_delta(seq_mm_state))
            for b_dst in (seq_bank, seq_mm_bank, seq_rep_bank):
                _upd_b(b_dst, tf_exp)
        else:
            seq_ft_state = _tr(seq_ft_state, st["fit"], seen_so_far, "std_ce", t, 1000)
            _accumulate_stage_bank(seq_bank, vlm, seq_ft_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)
            seq_mm_state = _tr(seq_mm_state, st["fit"], fit_cls, "std_ce", t, 1250)
            seq_mm_deltas.append(vlm.extract_lora_delta(seq_mm_state))
            _accumulate_stage_bank(seq_mm_bank, vlm, seq_mm_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)
            seq_rep_state = _tr(seq_rep_state, st["fit"] + st["buffer_before"], seen_so_far, "std_ce", t, 2000)
            _accumulate_stage_bank(seq_rep_bank, vlm, seq_rep_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)

        seq_tce_state = _tr(seq_tce_state, st["fit"], seen_so_far, "tower_ce", t, 1500)
        _accumulate_stage_bank(seq_tce_bank, vlm, seq_tce_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)

        seq_lmnar_state = _tr(seq_lmnar_state, st["fit"], seen_so_far, "l_mnar", t, 1500, grp=fit_mask_hist)
        _accumulate_stage_bank(seq_lmnar_bank, vlm, seq_lmnar_state, mod_recs, tf_b0_mod, tf_b0_pair, store, eff_eval_bs, use_amp)

        if bool(config.get("include_mg_clip", True)):
            mg_lr = float(config.get("mg_clip_lr", max(float(config["lr"]), 5e-4)))
            mg_state, mg_heads = train_mg_clip_stage(
                vlm=vlm, prev_state=mg_state, mg_heads=mg_heads, records=st["fit"], protos_full=protos_full,
                old_classes=old_c if new_c else [], new_classes=new_c if new_c else seen_so_far, stage_idx=t, epochs=int(config["epochs"]),
                effective_batch_size=int(config["effective_batch_size"]), micro_batch_size=int(config["micro_batch_size"]),
                lr=mg_lr, weight_decay=float(config["weight_decay"]), seed=seed + 3000, use_amp=use_amp, tensor_store=store,
                eval_batch_size=eff_eval_bs, orig_prompts=ds["orig_prompts"],
            )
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
    joint_state = _tr(None, joint_recs, seen, "std_ce", len(ds["stages"]), 4000)
    tf_jn = collect_train_features_by_modality(vlm=vlm, kind="lora", payload=joint_state, records=joint_recs, tensor_store=store, batch_size=eff_eval_bs, use_amp=use_amp)
    tf_b0_jn = _cached_base0_features(vlm, joint_recs, store, eff_eval_bs, use_amp, b0_cache)
    joint_bank.update_stage(u_expert_t=tf_jn["text_x"], u_base_t=tf_b0_jn["text_x"], y_t=tf_jn["text_y"], u_expert_i=tf_jn["image_x"], u_base_i=tf_b0_jn["image_x"], y_i=tf_jn["image_y"], paired_base_t=tf_b0_jn["paired_t"], paired_base_i=tf_b0_jn["paired_i"])

    _, _, cal0_fx = collect_masked_cal_bundle(
        vlm=vlm, kind="lora", payload={}, cal_recs=st4["calibration_latest_views"], store=store,
        protos_full=protos_full, seen_classes=seen, batch_size=eff_eval_bs, use_amp=use_amp,
    )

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
        splits=splits_spec, provenance=prov, stage_trajectory=summarize_stage_trajectory(stage_snaps), **common_eval,
    )
    payload_out = split_outs["dev"]
    write_json_atomic(out_dir / "ICCV_PROTOCOL_RESULTS.json", payload_out)
    render_protocol_report(payload_out, out_dir / "ICCV_PROTOCOL_REPORT.md")
    if "test" in split_outs:
        write_json_atomic(out_dir / "ICCV_PROTOCOL_TEST_RESULTS.json", split_outs["test"])
        render_protocol_report(split_outs["test"], out_dir / "ICCV_PROTOCOL_TEST_REPORT.md")
    write_json_atomic(out_dir / "RUN_LOCK.json", {**lock_start, "status": "completed", "completed_splits": list(split_outs.keys())})
    return payload_out


def _is_v21_valid(
    p_json: Path,
    expected_cfg: dict[str, Any] | None = None,
    expected_hashes: dict[str, Any] | None = None,
    run_lock_path: Path | None = None,
    *,
    expected_split: str | None = None,
    expected_git_commit: str | None = None,
    expected_turbo: bool | None = None,
) -> dict[str, Any] | None:
    if not p_json.is_file():
        return None
    cached_p = json.loads(p_json.read_text(encoding="utf8"))
    arms, tsvm_rg = cached_p.get("arms", {}), cached_p.get("arms", {}).get("tsvm", {}).get("regimes", {})
    ok = (
        cached_p.get("schema") == "mnarm-iccv-protocol-v4"
        and (expected_split is None or cached_p.get("split") == expected_split)
        and "seq_magmax" in arms and "seq_tower_ce" in arms and "theta0_frozen" in arms
        and "css_raw_frame" in cached_p.get("ablation_tsvm", {})
        and "ncm" in tsvm_rg and "oas_lda" in tsvm_rg
        and "balanced_ece" in tsvm_rg.get("raw", {}).get("paired", {})
        and "cone_scale_p" in tsvm_rg.get("zero_mnar", {}).get("diagnostics", {}).get("towers", {}).get("text", {})
    )
    if ok and not is_resume_config_and_lock_valid(cached_p.get("config", {}), expected_cfg, expected_hashes, run_lock_path, cached_provenance=cached_p.get("provenance"), expected_split=expected_split, expected_git_commit=expected_git_commit, expected_turbo=expected_turbo):
        return None
    return cached_p if ok else None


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
    ds_name, seed_i, mnar_r = str(config.get("dataset", "crisismmd")), int(config.get("seed", 11)), float(config.get("mnar_missing_rate", 1.0))
    base_ds = load_benchmark_contracts(ds_name, seq_inputs, images_dir, "P4", allow_test=allow_test, seed=seed_i, split_seed=config.get("split_seed"), class_order_seed=config.get("class_order_seed"), mnar_missing_rate=mnar_r)
    eff_rev = None if model_override else config.get("revision")
    vlm = vlm or MultimodalVLM(backbone, model_override or config["model_id"], device=device, rank=int(config["lora_rank"]), alpha=int(config["lora_alpha"]), revision=eff_rev, local_files_only=bool(model_override))
    protos_full, unseen_protos = vlm.encode_prompts(base_ds["orig_prompts"]), vlm.encode_prompts(base_ds["unseen_prompts"])
    store = store or PreprocessedTensorStore(base_ds["lookup"], vlm, max_cached_images=int(config.get("max_cached_images", 25000)), workers=int(config.get("workers", 0)))
    dev_cache, base0_cache, per_proto, per_proto_test = {}, {"text": {}, "image": {}}, {}, {}
    git_c, turbo_b = _git_metadata(Path(__file__).resolve().parents[3])["git_commit"], os.environ.get("MNARM_TURBO_KERNELS", "0") == "1"

    for p in protos:
        p_out = out_dir / f"{backbone}_{p.lower()}"
        pcfg = {**config, "protocol": p, "revision": eff_rev, "use_amp": bool(config.get("use_amp", True)), "experiment": f"iccv_same_bank_{ds_name}_{backbone}_{p.lower()}", **({"model_override": model_override} if model_override else {})}
        p_hashes = (base_ds["hashes"] if p == "P4" else load_benchmark_contracts(ds_name, seq_inputs, images_dir, p, allow_test=allow_test, seed=seed_i, split_seed=config.get("split_seed"), class_order_seed=config.get("class_order_seed"), mnar_missing_rate=mnar_r)["hashes"]) if resume else None
        c_dev = _is_v21_valid(p_out / "ICCV_PROTOCOL_RESULTS.json", pcfg, p_hashes, p_out / "RUN_LOCK.json", expected_split="dev", expected_git_commit=git_c, expected_turbo=turbo_b) if resume else None
        c_tst = _is_v21_valid(p_out / "ICCV_PROTOCOL_TEST_RESULTS.json", pcfg, p_hashes, p_out / "RUN_LOCK.json", expected_split="test", expected_git_commit=git_c, expected_turbo=turbo_b) if (resume and allow_test) else None
        if c_dev is not None and ((not allow_test) or (c_tst is not None)):
            per_proto[p] = c_dev
            if c_tst is not None:
                per_proto_test[p] = c_tst
        else:
            per_proto[p] = run_single_protocol_same_bank(pcfg, seq_inputs, images_dir, p_out, vlm, protos_full, unseen_protos, store, dev_cache, base0_cache=base0_cache, confirm_freeze=allow_test)
            if allow_test and (loaded_t := _is_v21_valid(p_out / "ICCV_PROTOCOL_TEST_RESULTS.json")):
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
    for flag in ("--resume", "--skip-suite-summary", "--confirm-freeze"):
        ap.add_argument(flag, action="store_true")
    ap.add_argument("--model-path", type=str, default=None)
    for int_arg in ("--seed", "--split-seed", "--class-order-seed"):
        ap.add_argument(int_arg, type=int, default=None)
    ap.add_argument("--mnar-missing-rate", type=float, default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    for k_arg, k_cfg in (("seed", "seed"), ("split_seed", "split_seed"), ("class_order_seed", "class_order_seed"), ("mnar_missing_rate", "mnar_missing_rate")):
        if getattr(args, k_arg) is not None:
            cfg[k_cfg] = getattr(args, k_arg)
    summary = run_iccv_same_bank(cfg, args.seq_inputs, args.images, args.out, protocols=args.protocols, resume=args.resume, model_override=args.model_path, write_suite=not args.skip_suite_summary, confirm_freeze=args.confirm_freeze)
    print(f"[ICCV SAME-BANK DONE] {summary['backbone']} -> {list(summary['protocols'].keys()) if isinstance(summary['protocols'], dict) else list(summary['protocols'])}")


if __name__ == "__main__":
    main()
