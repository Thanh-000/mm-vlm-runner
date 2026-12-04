"""Deterministic zero-leakage P1-P4 MNAR protocol builder across multimodal disaster datasets."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mnarm.core.io import sha256_bytes, sha256_file
from mnarm.data.crisismmd import assert_zero_split_overlap, uid_hash
from mnarm.data.replay_and_hashes import (
    cluster_by_identity,
    compute_contract_hashes,
    split_fit_cal_by_clusters,
    update_online_replay_buffer,
)


def _group_stratified_split(
    records: list[dict[str, Any]], num_classes: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(int(seed))
    clusters = cluster_by_identity(records)
    by_cls: dict[int, list[list[dict[str, Any]]]] = defaultdict(list)
    for cl in clusters:
        maj = Counter(int(r["label"]) for r in cl).most_common(1)[0][0]
        by_cls[int(maj)].append(cl)

    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for cls in range(int(num_classes)):
        cls_clusters = list(by_cls.get(cls, []))
        rng.shuffle(cls_clusters)
        k = len(cls_clusters)
        if k == 0:
            raise ValueError(f"Class {cls} has 0 clusters; cannot build valid P1-P4 split.")
        if k < 3:
            raise ValueError(f"Class {cls} has only {k} clusters (< 3); cannot populate train/dev/test splits.")
        n_dev = max(1, round(0.15 * k))
        n_test = max(1, round(0.15 * k))
        if n_dev + n_test >= k:
            n_dev, n_test = 1, 1
        n_tr = k - n_dev - n_test
        for cl in cls_clusters[:n_tr]:
            split_rows["train"].extend(cl)
        for cl in cls_clusters[n_tr : n_tr + n_dev]:
            split_rows["dev"].extend(cl)
        for cl in cls_clusters[n_tr + n_dev :]:
            split_rows["test"].extend(cl)

    return split_rows["train"], split_rows["dev"], split_rows["test"]


def _select_monotonic_cluster_mask(rows: list[dict[str, Any]], rate: float, rng_seed: int) -> set[int]:
    """Monotonic, cluster-preserving MNAR subset selection: r1 <= r2 => mask(r1) subseteq mask(r2)."""
    n = len(rows)
    if n == 0 or rate <= 1e-9:
        return set()
    if rate >= 1.0 - 1e-9:
        return set(range(n))
    by_gid: dict[str, list[int]] = defaultdict(list)
    for pos, r in enumerate(rows):
        by_gid[str(r.get("group_id") or r["uid"])].append(pos)
    groups = [by_gid[g] for g in sorted(by_gid)]
    random.Random(int(rng_seed)).shuffle(groups)
    thresh = float(rate) * float(n)
    selected: set[int] = set()
    cum = 0.0
    for grp in groups:
        if cum + 0.5 * len(grp) <= thresh + 1e-12:
            selected.update(grp)
        cum += len(grp)
    return selected


def build_stages_from_splits(
    *,
    dataset_name: str,
    tr_rows: list[dict[str, Any]],
    dev_rows_raw: list[dict[str, Any]],
    test_rows_raw: list[dict[str, Any]],
    class_names: list[str],
    orig_prompts: list[str],
    unseen_prompts: list[str],
    protocol: str,
    allow_test: bool = False,
    seed: int = 11,
    split_seed: int | None = None,
    class_order_seed: int | None = None,
    mnar_missing_rate: float = 1.0,
    text_source_mode: str = "annotated_report",
    overlap_audit: dict[str, int] | None = None,
    official_eval_splits: bool = False,
    allow_official_shared_views: bool = False,
    hash_test_image_sha: bool = True,
    lookup_override: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build P1-P4 continual stages & MNAR masks from cluster-disjoint train/fit/cal/dev/test splits."""
    if protocol not in ("P1", "P2", "P3", "P4"):
        raise ValueError(f"Unsupported protocol: {protocol}")
    miss_rate = float(mnar_missing_rate)
    if not (0.0 <= miss_rate <= 1.0):
        raise ValueError(f"mnar_missing_rate must be in [0.0, 1.0], got {mnar_missing_rate}")
    k_cls = len(class_names)
    if k_cls < 4:
        raise ValueError(f"Expected >= 4 classes, got {k_cls}")
    ov_audit = (
        overlap_audit
        if overlap_audit is not None
        else assert_zero_split_overlap(
            {"train": tr_rows, "dev": dev_rows_raw, "test": test_rows_raw},
            official_eval_splits=official_eval_splits,
            allow_official_shared_views=allow_official_shared_views,
        )
    )

    num_stages = max(3, k_cls // 2)
    is_delayed = protocol in ("P1", "P2")
    num_groups = (num_stages - 1) if is_delayed else num_stages
    n_early_st = 2 if (not is_delayed and num_stages >= 4) else 1

    cls_order = list(range(k_cls))
    if class_order_seed is not None and int(class_order_seed) != 11:
        ng_d, ne_d = num_stages - 1, 1
        ng_p, ne_p = num_stages, (2 if num_stages >= 4 else 1)
        len_d = sum(1 for c in range(k_cls) if min(ng_d - 1, c // 2 if k_cls // 2 == ng_d else (c * ng_d) // k_cls) < ne_d)
        len_p = sum(1 for c in range(k_cls) if min(ng_p - 1, c // 2 if k_cls // 2 == ng_p else (c * ng_p) // k_cls) < ne_p)
        rng_co = random.Random(int(class_order_seed) * 997 + k_cls)
        rng_co.shuffle(cls_order)
        for _ in range(32):
            if set(cls_order[:len_d]) != set(range(len_d)) and set(cls_order[:len_p]) != set(range(len_p)):
                break
            rng_co.shuffle(cls_order)

    group_cls: list[list[int]] = [[] for _ in range(num_groups)]
    for idx, c in enumerate(cls_order):
        group_cls[min(num_groups - 1, idx // 2 if k_cls // 2 == num_groups else (idx * num_groups) // k_cls)].append(c)

    if is_delayed:
        early_classes = list(group_cls[0])
        late_classes = [c for g in group_cls[1:] for c in g]
        stage_specs = [(group_cls[0], False), (group_cls[0], True)] + [(g, False) for g in group_cls[1:]]
    else:
        early_classes = [c for st_i in range(n_early_st) for c in group_cls[st_i]]
        late_classes = [c for st_i in range(n_early_st, num_stages) for c in group_cls[st_i]]
        stage_specs = [(g, False) for g in group_cls]

    cal_seed = int(split_seed if split_seed is not None else seed) + 71
    fit_by_cls, cal_by_cls = split_fit_cal_by_clusters(tr_rows, k_cls=k_cls, cal_ratio=0.12, seed=cal_seed)
    fit_all_rows = [r for rows in fit_by_cls.values() for r in rows]
    cal_all_rows = [r for rows in cal_by_cls.values() for r in rows]
    four_audit = assert_zero_split_overlap(
        {"fit": fit_all_rows, "cal": cal_all_rows, "dev": dev_rows_raw, "test": test_rows_raw},
        official_eval_splits=official_eval_splits, allow_official_shared_views=allow_official_shared_views,
    )
    ov_audit = {**ov_audit, **{f"four_split_{k}": v for k, v in four_audit.items()}}

    stage_plans: list[dict[str, Any]] = []
    seen_so_far: list[int] = []
    cal_hist: list[dict[str, Any]] = []
    joint_so_far: dict[str, dict[str, Any]] = {}
    buf_before: list[dict[str, Any]] = []
    stage1_fit_recs: list[dict[str, Any]] = []
    obs_mods: dict[str, set[str]] = defaultdict(set)
    obs_paired: set[str] = set()

    for s_idx, (cls_list, is_completion) in enumerate(stage_specs):
        st_num = s_idx + 1
        fit_t: list[dict[str, Any]] = []
        cal_t_new: list[dict[str, Any]] = []

        if is_completion:
            new_classes: list[int] = []
            fit_t = [{"uid": r["uid"], "label": int(r["label"]), "mask": ["text", "image"]} for r in stage1_fit_recs]
            cal_hist = [{"uid": r["uid"], "label": int(r["label"]), "mask": ["text", "image"]} for r in cal_hist]
        else:
            new_classes = sorted(cls_list)
            seen_so_far.extend(cls_list)
            is_early = s_idx < n_early_st
            for c in cls_list:
                c_fit = fit_by_cls[c]
                c_cal = cal_by_cls[c]
                miss_idx_f = _select_monotonic_cluster_mask(c_fit, miss_rate, int(seed) * 131 + int(c) * 17 + 1)
                miss_idx_c = _select_monotonic_cluster_mask(c_cal, miss_rate, int(seed) * 131 + int(c) * 17 + 2)

                def _stage_mask(pos: int, miss_idx: set[int]) -> list[str]:
                    if protocol == "P3":
                        return ["text"] if (is_early and pos in miss_idx) else ["text", "image"]
                    if protocol == "P4":
                        return ["image"] if (is_early and pos in miss_idx) else ["text", "image"]
                    if protocol == "P1":
                        return ["text"] if (is_early and pos in miss_idx) else ["text", "image"]
                    return ["image"] if (is_early and pos in miss_idx) else ["text", "image"]

                for pos, r in enumerate(c_fit):
                    fit_t.append({"uid": r["uid"], "label": int(r["label"]), "mask": _stage_mask(pos, miss_idx_f)})
                for pos, r in enumerate(c_cal):
                    cal_t_new.append({"uid": r["uid"], "label": int(r["label"]), "mask": _stage_mask(pos, miss_idx_c)})

            if is_delayed and s_idx == 0:
                stage1_fit_recs = [dict(r) for r in fit_t]
            cal_hist.extend(cal_t_new)

        bank_new_mod: list[dict[str, Any]] = []
        bank_new_pair: list[dict[str, Any]] = []
        for rec in fit_t:
            uid = str(rec["uid"])
            prev = obs_mods[uid]
            added = [m for m in rec["mask"] if m not in prev]
            if added:
                bank_new_mod.append({"uid": uid, "label": int(rec["label"]), "mask": added})
            prev.update(rec["mask"])
            if len(prev) == 2 and uid not in obs_paired:
                bank_new_pair.append({"uid": uid, "label": int(rec["label"]), "mask": ["text", "image"]})
                obs_paired.add(uid)

        buf_after = update_online_replay_buffer(buf_before, fit_t, 256, seed + st_num * 17)
        joint_before = [dict(v) for v in joint_so_far.values()]
        for rec in fit_t:
            joint_so_far[rec["uid"]] = dict(rec)

        stage_plans.append(
            {
                "stage": st_num,
                "new_classes": new_classes,
                "seen_classes": sorted(seen_so_far),
                "is_completion": bool(is_completion),
                "fit": fit_t,
                "bank_new_mod": bank_new_mod,
                "bank_new_pair": bank_new_pair,
                "buffer_before": [dict(r) for r in buf_before],
                "buffer_after": buf_after,
                "joint_before": joint_before,
                "calibration_latest_views": [dict(r) for r in cal_hist],
            }
        )
        buf_before = buf_after

    active_rows = tr_rows + dev_rows_raw + (test_rows_raw if allow_test else [])
    lookup = (
        lookup_override
        if lookup_override is not None
        else {r["uid"]: {"uid": r["uid"], "label": int(r["label"]), "text": r["text"], "image": r["image"]} for r in active_rows}
    )
    dev_out = [{"uid": r["uid"], "group_id": str(r.get("group_id") or r["uid"]), "label": int(r["label"]), "mask": ["text", "image"]} for r in dev_rows_raw]
    test_out = [{"uid": r["uid"], "group_id": str(r.get("group_id") or r["uid"]), "label": int(r["label"]), "mask": ["text", "image"]} for r in test_rows_raw] if allow_test else None
    meta_contract = {
        "dataset_name": dataset_name, "protocol": protocol, "class_names": list(class_names),
        "orig_prompts": list(orig_prompts), "unseen_prompts": list(unseen_prompts),
        "class_order": list(cls_order), "early_classes": list(early_classes), "late_classes": list(late_classes),
        "mnar_missing_rate": round(float(miss_rate), 8), "text_source_mode": str(text_source_mode),
    }
    hashes = compute_contract_hashes(
        tr_rows, dev_rows_raw, test_rows_raw, stage_plans, ov_audit,
        meta_contract=meta_contract, hash_test_image_sha=hash_test_image_sha,
    )
    return {
        "name": dataset_name, "protocol": protocol, "text_source_mode": str(text_source_mode), "allow_test": bool(allow_test),
        "num_classes": k_cls, "num_stages": num_stages, "class_names": list(class_names),
        "orig_prompts": list(orig_prompts), "unseen_prompts": list(unseen_prompts), "class_order": cls_order,
        "mnar_missing_rate": miss_rate, "early_classes": early_classes, "late_classes": late_classes,
        "stages": stage_plans, "dev": dev_out, "test": test_out, "lookup": lookup, "hashes": hashes,
    }


def build_p1_p4_contracts(
    *,
    dataset_name: str, raw_records: list[dict[str, Any]], class_names: list[str],
    orig_prompts: list[str], unseen_prompts: list[str], protocol: str, allow_test: bool = False,
    seed: int = 11, split_seed: int | None = None, class_order_seed: int | None = None,
    mnar_missing_rate: float = 1.0, text_source_mode: str = "annotated_report",
    preserve_official_splits: bool = False,
) -> dict[str, Any]:
    """Construct zero-leakage P1-P4 continual stages & MNAR modality contracts for any disaster dataset."""
    k_cls = len(class_names)
    if k_cls < 4:
        raise ValueError(f"Expected >= 4 classes, got {k_cls}")
    norm_recs = [
        {
            "uid": str(r.get("uid") or uid_hash(dataset_name, str(r["image"]), str(r["text"]).strip())),
            "sample_id": str(r.get("uid") or uid_hash(dataset_name, str(r["image"]), str(r["text"]).strip())),
            "group_id": str(r.get("group_id") or str(r.get("uid") or uid_hash(dataset_name, str(r["image"]), str(r["text"]).strip()))),
            "label": int(r["label"]), "text": str(r["text"]).strip(),
            "text_sha256": sha256_bytes(str(r["text"]).strip().encode("utf8")),
            "image": Path(r["image"]), "image_rel": r.get("image_rel") or Path(r["image"]).as_posix(),
            "shared_instruction_prompt": bool(r.get("shared_instruction_prompt", False)),
            **({"official_split": str(r["official_split"])} if r.get("official_split") else {}),
            **({"skill": str(r["skill"])} if r.get("skill") else {}),
        }
        for r in raw_records
    ]
    digests: dict[Path, str] = {}
    for source, row in zip(raw_records, norm_recs):
        path = row["image"]
        if path not in digests:
            digests[path] = sha256_file(path)
        row["partition_text_sha256"] = source.get("partition_text_sha256") or row["text_sha256"]
        row["partition_questions_sha256"] = source.get("partition_questions_sha256")
        row["image_sha256"] = digests[path]
        if source.get("image_sha256") and source["image_sha256"] != digests[path]:
            raise ValueError(f"Image SHA mismatch for {row['uid']}")
    sp_seed = int(seed if split_seed is None else split_seed)
    use_official = bool(preserve_official_splits and norm_recs and all(r.get("official_split") in {"train", "dev", "test"} for r in norm_recs))
    shared_uids: dict[str, list[str]] | None = None
    if use_official:
        tr_rows = [r for r in norm_recs if r["official_split"] == "train"]
        dev_rows_raw = [r for r in norm_recs if r["official_split"] == "dev"]
        test_rows_raw = [r for r in norm_recs if r["official_split"] == "test"]
        tr_imgs = {r["image_sha256"] for r in tr_rows if r.get("image_sha256")}
        dv_imgs = {r["image_sha256"] for r in dev_rows_raw if r.get("image_sha256")}
        shared_uids = {"train": [], "dev": [r["uid"] for r in dev_rows_raw if r.get("image_sha256") in tr_imgs]}
        if allow_test:
            shared_uids["test"] = [r["uid"] for r in test_rows_raw if r.get("image_sha256") in (tr_imgs | dv_imgs)]
    else:
        tr_rows, dev_rows_raw, test_rows_raw = _group_stratified_split(norm_recs, k_cls, seed=sp_seed)
    out = build_stages_from_splits(
        dataset_name=dataset_name, tr_rows=tr_rows, dev_rows_raw=dev_rows_raw, test_rows_raw=test_rows_raw,
        class_names=class_names, orig_prompts=orig_prompts, unseen_prompts=unseen_prompts,
        protocol=protocol, allow_test=allow_test, seed=seed, split_seed=sp_seed, class_order_seed=class_order_seed,
        mnar_missing_rate=mnar_missing_rate, text_source_mode=text_source_mode,
        official_eval_splits=use_official, allow_official_shared_views=use_official,
    )
    if shared_uids is not None:
        out["shared_image_uids"] = shared_uids
    return out
