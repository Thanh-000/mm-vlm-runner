"""Native-architecture adapted RebQ (PromptedVilt) runner on P1-P4 MNAR protocols."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image

from mnarm.core import _git_metadata, build_run_lock, compute_code_tree_sha256, load_yaml, seed_everything, write_json_atomic
from mnarm.core.recipe import rebq_parameters
from mnarm.data import load_benchmark_contracts
from mnarm.eval import eval_view_suite
from mnarm.methods.rebq_official import (
    RebQConfig,
    RebQModel,
    eval_rebq_views,
    train_rebq_stage,
)
from mnarm.runners.iccv_resume import fast_lock_matches
from mnarm.runners.iccv_uid_and_ckpt import build_uid_predictions_artifact


def _mask_to_missing_type(mask: list[str] | tuple[str, ...]) -> int:
    s = set(mask)
    if not s or not s <= {"text", "image"}:
        raise ValueError(f"Invalid RebQ observation mask: {mask!r}")
    return 0 if len(s) == 2 else (1 if "image" in s else 2)


def _build_rebq_items(
    records: list[dict[str, Any]],
    lookup: dict[str, dict[str, Any]],
    cls_to_slot: dict[int, int],
    img_cache: dict[str, Image.Image] | None = None,
) -> list[dict[str, Any]]:
    """Only expose permitted fields. Decode observed images lazily unless explicitly cached."""
    items: list[dict[str, Any]] = []
    for rec in records:
        uid = str(rec["uid"])
        info = lookup[uid]
        mt = _mask_to_missing_type(rec.get("mask", ("text", "image")))
        item = {"uid": uid, "label": int(cls_to_slot[int(rec["label"])]), "missing_type": mt}
        if mt != 1:
            item["text"] = str(info["text"])
        if mt != 2:
            path = info.get("image") or info.get("image_path")
            if not path:
                raise ValueError(f"Missing observed image for {uid}")
            if img_cache is None:
                item["image_path"] = str(path)
            else:
                if str(path) not in img_cache:
                    with Image.open(path) as im:
                        img_cache[str(path)] = im.convert("RGB")
                item["image"] = img_cache[str(path)]
        items.append(item)
    return items


def run_iccv_rebq_protocol(
    config: dict[str, Any],
    seq_inputs: Path,
    images_dir: Path,
    out_dir: Path,
    *,
    confirm_freeze: bool = False,
    model_override: RebQModel | None = None,
    img_cache: dict[str, Image.Image] | None = None,
) -> dict[str, Any]:
    """Run verbatim native PromptedVilt RebQ across P1-P4 stages and evaluate dev/test splits."""
    allow_test = bool(confirm_freeze or config.get("confirm_freeze", False))
    if bool(config.get("allow_test", False)) and not allow_test:
        raise ValueError("ICCV RebQ runner forbids allow_test=True prior to final freeze.")
    seed = int(config.get("seed", 11))
    proto = str(config["protocol"]).upper()
    ds_name = str(config.get("dataset", "crisismmd"))
    split_seed = seed if config.get("split_seed") is None else int(config["split_seed"])
    cls_seed = 11 if config.get("class_order_seed") is None else int(config["class_order_seed"])
    mnar_r = float(config.get("mnar_missing_rate", 1.0))
    txt_mode = str(config.get("text_source_mode", "annotated_report"))
    seed_everything(seed, deterministic=bool(config.get("deterministic", True)))
    ds = load_benchmark_contracts(
        ds_name, seq_inputs, images_dir, proto, allow_test=allow_test, seed=seed,
        split_seed=split_seed, class_order_seed=cls_seed, mnar_missing_rate=mnar_r, text_source_mode=txt_mode,
    )
    stages = ds["stages"]
    seen_final = [int(c) for c in stages[-1]["seen_classes"]]
    discovery_order: list[int] = []
    n_distinct_tasks = 0
    for st in stages:
        new_c = [int(c) for c in st["new_classes"]]
        if new_c:
            n_distinct_tasks += 1
            for c in new_c:
                if c not in discovery_order:
                    discovery_order.append(c)
    for c in seen_final:
        if c not in discovery_order:
            discovery_order.append(c)
    cls_to_slot = {c: i for i, c in enumerate(discovery_order)}
    slot_order_for_seen = [cls_to_slot[c] for c in seen_final]

    device = str(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(config.get("use_amp", True)) and device == "cuda"
    recipe = rebq_parameters(config)
    if model_override is not None:
        model = model_override.to(device)
    else:
        rcfg = RebQConfig(total_labels=len(discovery_order), num_tasks=max(1, n_distinct_tasks), **recipe)
        model = RebQModel(rcfg).to(device)

    repo_root = Path(__file__).resolve().parents[3]
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_cfg = {
        **config, "dataset": ds_name, "protocol": proto, "backbone": "vilt_b32_rebq",
        "model_id": recipe["model_id"], "revision": None, "seed": seed, "split_seed": split_seed,
        "class_order_seed": cls_seed, "mnar_missing_rate": mnar_r, "text_source_mode": txt_mode,
        "allow_test": allow_test,
    }
    lock_start = build_run_lock(lock_cfg, repo_root=repo_root, dataset_hashes=ds["hashes"], status="in_progress")
    write_json_atomic(out_dir / "RUN_LOCK.json", lock_start)

    stage_traces: list[dict[str, Any]] = []
    next_task_id = seen_cnt = stage1_cnt = 0
    t0 = time.perf_counter()
    for st in stages:
        new_c = [int(c) for c in st["new_classes"]]
        items = _build_rebq_items(st["fit"], ds["lookup"], cls_to_slot, img_cache)
        if st.get("is_completion") and not new_c:
            tid, v_range = 0, (0, max(1, stage1_cnt))
        else:
            tid, lo, hi = next_task_id, seen_cnt, seen_cnt + len(new_c)
            if tid == 0:
                stage1_cnt = hi
            seen_cnt, next_task_id, v_range = hi, next_task_id + 1, (lo, hi)
        tr = train_rebq_stage(
            model, items, task_id=tid, valid_class_range=v_range, epochs=int(model.cfg.epochs),
            batch_size=int(model.cfg.batch_size), lr=float(model.cfg.lr),
            seed=seed + int(st["stage"]) * 17, use_amp=use_amp,
        )
        stage_traces.append({"stage": int(st["stage"]), "is_completion": bool(st.get("is_completion", False)), **tr})
        print(f"[vilt_b32_rebq {proto}] trained stage {st['stage']}/{len(stages)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    model.process_task_count(max(0, next_task_id - 1))

    bm_all = [r for st in stages for r in st.get("bank_new_mod", st.get("fit", ()))]
    zs_by_tw = {tw: sorted(set(seen_final) - {int(r["label"]) for r in bm_all if tw in r.get("mask", ())}) for tw in ("text", "image")}
    init_inc = sorted({int(r["label"]) for st in stages for r in st.get("fit", ()) if int(r["label"]) in set(seen_final) and len(r.get("mask", ())) < 2})
    ev_bs = int(config.get("rebq_eval_batch_size", config.get("eval_batch_size", 16)))
    results_by_split: dict[str, dict[str, Any]] = {}
    splits = [("dev", [r for r in ds["dev"] if int(r["label"]) in set(seen_final)])]
    if allow_test and ds.get("test"):
        splits.append(("test", [r for r in ds["test"] if int(r["label"]) in set(seen_final)]))

    for sp_name, rows in splits:
        ev_items = _build_rebq_items(rows, ds["lookup"], cls_to_slot, img_cache)
        logits = eval_rebq_views(
            model, ev_items, num_seen=len(seen_final), slot_order_for_seen=slot_order_for_seen, batch_size=ev_bs, use_amp=use_amp,
        )
        y_true = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)
        metrics = eval_view_suite(
            logits, y_true, classes=seen_final, early_classes=ds["early_classes"], late_classes=ds["late_classes"],
            missing_mod_classes=init_inc, zero_support_by_tower=zs_by_tw,
        )
        uid_preds = {"rebq_vilt:raw": {vw: [seen_final[i] for i in logits[vw].argmax(-1).tolist()] for vw in ("text", "image", "paired")}}
        write_json_atomic(out_dir / f"UID_PREDICTIONS_{sp_name}.json", build_uid_predictions_artifact(sp_name, rows, uid_preds, lock_start))
        payload = {
            "schema": "mnarm-iccv-rebq-v1", "split": sp_name, "backbone": "vilt_b32_rebq", "protocol": proto,
            "dataset": ds_name, "config": {**lock_cfg, "allow_test": (sp_name == "test")},
            "provenance": lock_start, "stage_traces": stage_traces,
            "arms": {"rebq_vilt": {"regimes": {"raw": metrics}}},
        }
        fname = "ICCV_REBQ_TEST_RESULTS.json" if sp_name == "test" else "ICCV_REBQ_RESULTS.json"
        write_json_atomic(out_dir / fname, payload)
        results_by_split[sp_name] = payload

    write_json_atomic(out_dir / "RUN_LOCK.json", {**lock_start, "status": "completed", "completed_splits": list(results_by_split.keys())})
    return results_by_split["dev"]


def is_rebq_protocol_valid(
    res_path: Path, expected_cfg: dict[str, Any], expected_hashes: dict[str, Any], run_lock_path: Path, *,
    expected_split: str = "dev", expected_git_commit: str | None = None, expected_code_tree_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Validate a completed ICCV RebQ artifact against lock, git/code hash, split, and dataset contract."""
    if not (res_path.is_file() and run_lock_path.is_file()):
        return None
    if not fast_lock_matches(run_lock_path, expected_git_commit=expected_git_commit, expected_code_tree_sha256=expected_code_tree_sha256):
        return None
    try:
        lk = json.loads(run_lock_path.read_text(encoding="utf8"))
        doc = json.loads(res_path.read_text(encoding="utf8"))
    except Exception:
        return None
    if doc.get("schema") != "mnarm-iccv-rebq-v1" or str(doc.get("split")) != expected_split:
        return None
    if lk.get("status") != "completed" or expected_split not in (lk.get("completed_splits") or []):
        return None
    if expected_split == "test" and not bool(lk.get("allow_test")):
        return None
    pv = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
    if not lk.get("run_id") or pv.get("run_id") != lk.get("run_id") or "rebq_vilt" not in (doc.get("arms") or {}):
        return None
    cfg_d = doc.get("config") if isinstance(doc.get("config"), dict) else (pv.get("config") if isinstance(pv.get("config"), dict) else {})
    if cfg_d.get("backbone") != "vilt_b32_rebq" or rebq_parameters(cfg_d) != rebq_parameters(expected_cfg):
        return None
    if pv.get("run_fingerprint") != lk.get("run_fingerprint") or not lk.get("run_fingerprint"):
        return None
    exp_seed = int(expected_cfg.get("seed", 11))
    exp_cos = 11 if expected_cfg.get("class_order_seed") is None else int(expected_cfg["class_order_seed"])
    got_cos = 11 if cfg_d.get("class_order_seed") is None else int(cfg_d["class_order_seed"])
    if str(cfg_d.get("dataset", doc.get("dataset", ""))).lower() != str(expected_cfg.get("dataset", "crisismmd")).lower():
        return None
    if str(cfg_d.get("protocol", doc.get("protocol", ""))).upper() != str(expected_cfg.get("protocol", "")).upper():
        return None
    if int(cfg_d.get("seed", -1)) != exp_seed or got_cos != exp_cos:
        return None
    if abs(float(cfg_d.get("mnar_missing_rate", 1.0)) - float(expected_cfg.get("mnar_missing_rate", 1.0))) > 1e-6:
        return None
    if str(cfg_d.get("text_source_mode", "annotated_report")) != str(expected_cfg.get("text_source_mode", "annotated_report")):
        return None
    dh = lk.get("dataset_hashes") if isinstance(lk.get("dataset_hashes"), dict) else {}
    for hk in ("dataset_manifest_sha256", "stage_contract_sha256"):
        if not expected_hashes.get(hk) or dh.get(hk) != expected_hashes.get(hk):
            return None
    return doc


def run_iccv_rebq_suite(
    config: dict[str, Any], seq_inputs: Path, images_dir: Path, out_dir: Path, *,
    protocols: list[str] | tuple[str, ...] | None = None, resume: bool = False,
    confirm_freeze: bool = False, model_factory: Callable[[dict[str, Any]], RebQModel] | None = None,
) -> dict[str, Any]:
    """Run native PromptedVilt RebQ across protocols with batch-local image decoding and fast lock-verified resume."""
    allow_test = bool(confirm_freeze or config.get("confirm_freeze", False))
    protos = [str(p).upper() for p in (protocols or ("P4", "P3", "P2", "P1"))]
    ds_name, seed_i = str(config.get("dataset", "crisismmd")), int(config.get("seed", 11))
    mnar_r, txt_mode = float(config.get("mnar_missing_rate", 1.0)), str(config.get("text_source_mode", "annotated_report"))
    repo_root = Path(__file__).resolve().parents[3]
    git_c, code_sha = _git_metadata(repo_root)["git_commit"], compute_code_tree_sha256(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_proto: dict[str, dict[str, Any]] = {}
    for p in protos:
        p_out = out_dir / f"vilt_b32_rebq_{p.lower()}"
        pcfg = {**config, "protocol": p}
        lk_p = p_out / "RUN_LOCK.json"
        if resume and fast_lock_matches(lk_p, expected_git_commit=git_c, expected_code_tree_sha256=code_sha):
            p_hashes = load_benchmark_contracts(
                ds_name, seq_inputs, images_dir, p, allow_test=allow_test, seed=seed_i,
                split_seed=config.get("split_seed"), class_order_seed=config.get("class_order_seed"),
                mnar_missing_rate=mnar_r, text_source_mode=txt_mode,
            )["hashes"]
            c_dev = is_rebq_protocol_valid(p_out / "ICCV_REBQ_RESULTS.json", pcfg, p_hashes, lk_p, expected_split="dev", expected_git_commit=git_c, expected_code_tree_sha256=code_sha)
            c_tst = is_rebq_protocol_valid(p_out / "ICCV_REBQ_TEST_RESULTS.json", pcfg, p_hashes, lk_p, expected_split="test", expected_git_commit=git_c, expected_code_tree_sha256=code_sha) if allow_test else True
            if c_dev is not None and c_tst is not None:
                per_proto[p] = c_dev
                continue
        mdl_ov = model_factory(pcfg) if model_factory is not None else None
        per_proto[p] = run_iccv_rebq_protocol(pcfg, seq_inputs, images_dir, p_out, confirm_freeze=allow_test, model_override=mdl_ov)
    return {"schema": "mnarm-iccv-rebq-suite-v1", "backbone": "vilt_b32_rebq", "allow_test": allow_test, "protocols": list(per_proto.keys())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for req in ("--config", "--seq-inputs", "--images", "--out"):
        ap.add_argument(req, type=Path, required=True)
    ap.add_argument("--protocol", type=str, default="P4")
    ap.add_argument("--protocols", nargs="+", default=None)
    for fl in ("--confirm-freeze", "--resume", "--skip-suite-summary"):
        ap.add_argument(fl, action="store_true")
    for int_arg in ("--seed", "--split-seed", "--class-order-seed"):
        ap.add_argument(int_arg, type=int, default=None)
    ap.add_argument("--mnar-missing-rate", type=float, default=None)
    ap.add_argument("--text-source-mode", type=str, default=None, choices=["annotated_report", "pre_annotation_only"])
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    for k_arg in ("seed", "split_seed", "class_order_seed", "mnar_missing_rate", "text_source_mode"):
        if getattr(args, k_arg) is not None:
            cfg[k_arg] = getattr(args, k_arg)
    if args.protocols:
        res = run_iccv_rebq_suite(cfg, args.seq_inputs, args.images, args.out, protocols=args.protocols, resume=args.resume, confirm_freeze=args.confirm_freeze)
        print(f"[ICCV REBQ DONE] {res['backbone']} -> {res['protocols']}", flush=True)
    else:
        cfg["protocol"] = str(args.protocol).upper()
        run_iccv_rebq_protocol(cfg, args.seq_inputs, args.images, args.out, confirm_freeze=args.confirm_freeze)


if __name__ == "__main__":
    main()
