"""Native-architecture official RebQ (PromptedVilt) runner on P1-P4 MNAR protocols."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from mnarm.core import build_run_lock, load_yaml, seed_everything, write_json_atomic
from mnarm.data import load_benchmark_contracts
from mnarm.eval import eval_view_suite
from mnarm.methods.rebq_official import (
    RebQConfig,
    RebQModel,
    eval_rebq_views,
    make_rebq_dummy_image,
    rebq_collate_fn,
    train_rebq_stage,
)
from mnarm.runners.iccv_uid_and_ckpt import build_uid_predictions_artifact


def _mask_to_missing_type(mask: list[str] | tuple[str, ...]) -> int:
    s = set(mask)
    if "text" in s and "image" in s:
        return 0
    if "image" in s:
        return 1
    return 2


def _build_rebq_items(
    records: list[dict[str, Any]],
    lookup: dict[str, dict[str, Any]],
    cls_to_slot: dict[int, int],
    img_cache: dict[str, Image.Image],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for rec in records:
        uid = str(rec["uid"])
        info = lookup[uid]
        im_path = str(info.get("image") or info.get("image_path"))
        if im_path not in img_cache:
            with Image.open(im_path) as im:
                img_cache[im_path] = im.convert("RGB")
        items.append(
            {
                "uid": uid,
                "image": img_cache[im_path],
                "text": str(info.get("text", "")),
                "label": int(cls_to_slot[int(rec["label"])]),
                "missing_type": _mask_to_missing_type(rec.get("mask", ("text", "image"))),
            }
        )
    return items


def run_iccv_rebq_protocol(
    config: dict[str, Any],
    seq_inputs: Path,
    images_dir: Path,
    out_dir: Path,
    *,
    confirm_freeze: bool = False,
    model_override: RebQModel | None = None,
) -> dict[str, Any]:
    """Run verbatim native PromptedVilt RebQ across P1-P4 stages and evaluate dev/test splits."""
    allow_test = bool(confirm_freeze or config.get("confirm_freeze", False))
    if bool(config.get("allow_test", False)) and not allow_test:
        raise ValueError("ICCV RebQ runner forbids allow_test=True prior to final freeze.")
    seed = int(config.get("seed", 11))
    seed_everything(seed, deterministic=bool(config.get("deterministic", True)))
    ds = load_benchmark_contracts(
        str(config.get("dataset", "crisismmd")),
        seq_inputs,
        images_dir,
        str(config["protocol"]).upper(),
        allow_test=allow_test,
        seed=seed,
        split_seed=config.get("split_seed"),
        class_order_seed=config.get("class_order_seed"),
        mnar_missing_rate=float(config.get("mnar_missing_rate", 1.0)),
        text_source_mode=str(config.get("text_source_mode", "annotated_report")),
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
    if model_override is not None:
        model = model_override.to(device)
    else:
        rcfg = RebQConfig(
            total_labels=len(discovery_order),
            num_tasks=max(1, n_distinct_tasks),
            model_id=str(config.get("rebq_model_id", "dandelin/vilt-b32-mlm")),
            max_length=int(config.get("rebq_max_length", 40)),
            pool_size=int(config.get("rebq_pool_size", 128)),
            alpha=float(config.get("rebq_alpha", 0.01)),
            epochs=int(config.get("rebq_epochs", 10)),
            batch_size=int(config.get("rebq_batch_size", 4)),
            lr=float(config.get("rebq_lr", 1e-4)),
            freeze_logits=bool(config.get("rebq_freeze_logits", True)),
        )
        model = RebQModel(rcfg).to(device)

    repo_root = Path(__file__).resolve().parents[3]
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_cfg = {**config, "backbone": "vilt_b32_rebq", "allow_test": allow_test}
    lock_start = build_run_lock(lock_cfg, repo_root=repo_root, dataset_hashes=ds["hashes"], status="in_progress")
    write_json_atomic(out_dir / "RUN_LOCK.json", lock_start)

    img_cache: dict[str, Image.Image] = {}
    stage_traces: list[dict[str, Any]] = []
    next_task_id = 0
    seen_cnt = 0
    stage1_cnt = 0
    for st in stages:
        new_c = [int(c) for c in st["new_classes"]]
        items = _build_rebq_items(st["fit"], ds["lookup"], cls_to_slot, img_cache)
        if st.get("is_completion") and not new_c:
            tid = 0
            v_range = (0, max(1, stage1_cnt))
        else:
            tid = next_task_id
            lo = seen_cnt
            hi = seen_cnt + len(new_c)
            if tid == 0:
                stage1_cnt = hi
            seen_cnt = hi
            next_task_id += 1
            v_range = (lo, hi)
        tr = train_rebq_stage(
            model,
            items,
            task_id=tid,
            valid_class_range=v_range,
            epochs=int(model.cfg.epochs),
            batch_size=int(model.cfg.batch_size),
            lr=float(model.cfg.lr),
            seed=seed + int(st["stage"]) * 17,
            use_amp=use_amp,
        )
        stage_traces.append({"stage": int(st["stage"]), "is_completion": bool(st.get("is_completion", False)), **tr})
    model.process_task_count(max(0, next_task_id - 1))

    bm_all = [r for st in stages for r in st.get("bank_new_mod", st.get("fit", ()))]
    zs_by_tw = {
        tw: sorted(set(seen_final) - {int(r["label"]) for r in bm_all if tw in r.get("mask", ())})
        for tw in ("text", "image")
    }
    init_inc = sorted({int(r["label"]) for st in stages for r in st.get("fit", ()) if int(r["label"]) in set(seen_final) and len(r.get("mask", ())) < 2})
    ev_bs = int(config.get("eval_batch_size", 16))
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
            "schema": "mnarm-iccv-rebq-v1",
            "split": sp_name,
            "backbone": "vilt_b32_rebq",
            "protocol": str(config["protocol"]).upper(),
            "dataset": str(config.get("dataset", "crisismmd")),
            "provenance": lock_start,
            "stage_traces": stage_traces,
            "arms": {"rebq_vilt": {"regimes": {"raw": metrics}}},
        }
        fname = "ICCV_REBQ_TEST_RESULTS.json" if sp_name == "test" else "ICCV_REBQ_RESULTS.json"
        write_json_atomic(out_dir / fname, payload)
        results_by_split[sp_name] = payload

    write_json_atomic(out_dir / "RUN_LOCK.json", {**lock_start, "status": "completed", "completed_splits": list(results_by_split.keys())})
    return results_by_split["dev"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for req in ("--config", "--seq-inputs", "--images", "--out"):
        ap.add_argument(req, type=Path, required=True)
    ap.add_argument("--protocol", type=str, default="P4")
    ap.add_argument("--confirm-freeze", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    cfg["protocol"] = str(args.protocol).upper()
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    run_iccv_rebq_protocol(cfg, args.seq_inputs, args.images, args.out, confirm_freeze=args.confirm_freeze)


if __name__ == "__main__":
    main()
