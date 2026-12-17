"""Cluster-disjoint fit/cal partitioning, strict online replay, and split-locked contract hashes."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mnarm.core.determinism import compute_run_fingerprint
from mnarm.core.io import sha256_bytes
from mnarm.core.recipe import v6_enabled, v6_parameters


def cluster_by_identity(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group records sharing group_id, image path, exact image bytes, or text_sha256 via transitive union-find."""
    n = len(records)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    seen_gid: dict[str, int] = {}
    seen_img: dict[str, int] = {}
    seen_content: dict[str, int] = {}
    seen_txt: dict[str, int] = {}
    seen_questions: dict[str, int] = {}
    for idx, rec in enumerate(records):
        gid = str(rec["group_id"])
        img_k = str(Path(rec["image"]))
        txt_k = str(rec.get("partition_text_sha256") or rec["text_sha256"])
        identities = ((seen_gid, gid), (seen_img, img_k), (seen_txt, txt_k),
                      (seen_questions, rec.get("partition_questions_sha256")), (seen_content, rec.get("image_sha256")))
        for mp, key in identities:
            if not key:
                continue
            if key in mp:
                _union(idx, mp[key])
            else:
                mp[key] = idx

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        groups[_find(idx)].append(rec)
    return [sorted(g, key=lambda r: str(r["uid"])) for _, g in sorted(groups.items())]


def split_fit_cal_by_clusters(
    tr_rows: list[dict[str, Any]],
    k_cls: int,
    cal_ratio: float = 0.12,
    seed: int = 11,
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    """Partition training records into fit/cal at the identity-cluster level (0 shared text/image/group)."""
    rng = random.Random(int(seed))
    clusters = cluster_by_identity(tr_rows)
    by_maj: dict[int, list[list[dict[str, Any]]]] = defaultdict(list)
    for cl in clusters:
        maj = Counter(int(r["label"]) for r in cl).most_common(1)[0][0]
        by_maj[int(maj)].append(cl)

    cal_cls_ids: list[int] = []
    fit_cls_ids: list[int] = []
    cl_list_all: list[list[dict[str, Any]]] = []
    for c in range(int(k_cls)):
        grp = sorted(by_maj.get(c, []), key=lambda cl: str(cl[0]["uid"]))
        rng.shuffle(grp)
        n_cl = len(grp)
        if n_cl >= 5:
            n_cal = max(1, min(n_cl - 1, round(cal_ratio * n_cl)))
        elif n_cl >= 3:
            n_cal = 1
        else:
            n_cal = 0
        for cl in grp[:n_cal]:
            cal_cls_ids.append(len(cl_list_all))
            cl_list_all.append(cl)
        for cl in grp[n_cal:]:
            fit_cls_ids.append(len(cl_list_all))
            cl_list_all.append(cl)

    cal_set = set(cal_cls_ids)
    present_labels = {int(r["label"]) for r in tr_rows}
    fit_counts: Counter[int] = Counter(
        int(r["label"]) for idx, cl in enumerate(cl_list_all) if idx not in cal_set for r in cl
    )
    for lbl in sorted(present_labels):
        if fit_counts[lbl] == 0:
            for idx in list(cal_set):
                if any(int(r["label"]) == lbl for r in cl_list_all[idx]):
                    cal_set.remove(idx)
                    for r in cl_list_all[idx]:
                        fit_counts[int(r["label"])] += 1
                    break

    fit_by_cls: dict[int, list[dict[str, Any]]] = {c: [] for c in range(int(k_cls))}
    cal_by_cls: dict[int, list[dict[str, Any]]] = {c: [] for c in range(int(k_cls))}
    for idx, cl in enumerate(cl_list_all):
        dest = cal_by_cls if idx in cal_set else fit_by_cls
        for r in cl:
            dest[int(r["label"])].append(r)
    for c in range(int(k_cls)):
        fit_by_cls[c].sort(key=lambda r: str(r["uid"]))
        cal_by_cls[c].sort(key=lambda r: str(r["uid"]))
    return fit_by_cls, cal_by_cls


def update_online_replay_buffer(
    buf_before: list[dict[str, Any]],
    fit_t: list[dict[str, Any]],
    cap: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Strict online replay budget: candidates are ONLY buf_before + current fit_t (no evicted resurrection)."""
    by_uid: dict[str, dict[str, Any]] = {}
    for rec in buf_before:
        by_uid[str(rec["uid"])] = {"uid": str(rec["uid"]), "label": int(rec["label"]), "mask": list(rec["mask"])}
    for rec in fit_t:
        uid = str(rec["uid"])
        prev = by_uid.get(uid)
        merged_mask = list(dict.fromkeys([*(prev["mask"] if prev else []), *rec["mask"]]))
        by_uid[uid] = {"uid": uid, "label": int(rec["label"]), "mask": merged_mask}

    candidates = [by_uid[u] for u in sorted(by_uid)]
    if len(candidates) <= cap:
        return candidates

    rng = random.Random(int(seed))
    by_c: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in candidates:
        by_c[int(r["label"])].append(r)
    for vals in by_c.values():
        rng.shuffle(vals)
    out: list[dict[str, Any]] = []
    pos = 0
    while len(out) < cap:
        progressed = False
        for c in sorted(by_c):
            if pos < len(by_c[c]):
                out.append(dict(by_c[c][pos]))
                progressed = True
                if len(out) >= cap:
                    break
        if not progressed:
            break
        pos += 1
    return out


def _rec_tuples(recs: list[dict[str, Any]]) -> list[tuple[str, int, list[str]]]:
    return [(str(r["uid"]), int(r["label"]), [str(m) for m in r["mask"]]) for r in recs]


def compute_contract_hashes(
    tr_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    stage_plans: list[dict[str, Any]],
    ov_audit: dict[str, int],
    meta_contract: dict[str, Any] | None = None,
    *,
    hash_test_image_sha: bool = True,
) -> dict[str, Any]:
    """Compute split-locked manifest hash and full stage-contract hash (never invariant to image/bank/prompt edits)."""
    split_payload = {
        sp_name: [
            (
                str(r["uid"]),
                int(r["label"]),
                str(r["text_sha256"]),
                str(r.get("image_rel") or Path(r["image"]).as_posix()),
                str(r.get("group_id", "")),
                str(r.get("image_sha256", "")) if (sp_name != "test" or hash_test_image_sha) else "",
            )
            for r in sorted(rows, key=lambda x: str(x["uid"]))
        ]
        for sp_name, rows in (("train", tr_rows), ("dev", dev_rows), ("test", test_rows))
    }
    split_sig = sha256_bytes(json.dumps(split_payload, sort_keys=True).encode("utf8"))
    test_img_pairs = [(str(r["uid"]), str(r.get("image_sha256", ""))) for r in sorted(test_rows, key=lambda x: str(x["uid"])) if r.get("image_sha256")]
    test_img_sig = sha256_bytes(json.dumps(test_img_pairs, sort_keys=True).encode("utf8")) if test_img_pairs else None
    stages_payload = [
        {
            "stage": int(s["stage"]),
            "new_classes": [int(c) for c in s["new_classes"]],
            "seen_classes": [int(c) for c in s.get("seen_classes", [])],
            "is_completion": bool(s.get("is_completion", False)),
            "fit": _rec_tuples(s["fit"]),
            "bank_new_mod": _rec_tuples(s.get("bank_new_mod", s["fit"])),
            "bank_new_pair": _rec_tuples(s.get("bank_new_pair", s["fit"])),
            "buffer_before": _rec_tuples(s.get("buffer_before", [])),
            "buffer_after": _rec_tuples(s.get("buffer_after", [])),
            "joint_before": _rec_tuples(s.get("joint_before", [])),
            "cal": _rec_tuples(s["calibration_latest_views"]),
        }
        for s in stage_plans
    ]
    stage_sig = sha256_bytes(json.dumps({"stages": stages_payload, "meta": meta_contract or {}}, sort_keys=True).encode("utf8"))
    # Keep stage, class, UID, label, order and multiplicity fixed while allowing masks to vary.
    schedule = [
        {**{k: st[k] for k in ("stage", "new_classes", "seen_classes", "is_completion")},
         **{k: [(uid, label) for uid, label, _ in st[k]] for k in ("fit", "cal")}}
        for st in stages_payload
    ]
    exposure = {"stages": schedule, "meta": {k: v for k, v in (meta_contract or {}).items() if k != "mnar_missing_rate"}}
    exposure_sig = sha256_bytes(json.dumps(exposure, sort_keys=True).encode("utf8"))
    # Preserve the masks for fixed-order seed comparisons, excluding stochastic replay choices.
    observed = [{key: st[key] for key in ("stage", "new_classes", "seen_classes", "is_completion", "fit", "cal")}
                for st in stages_payload]
    observed_sig = sha256_bytes(json.dumps({"stages": observed, "meta": meta_contract or {}}, sort_keys=True).encode("utf8"))
    return {"observed_schedule_sha256": observed_sig, "dataset_manifest_sha256": split_sig, "stage_contract_sha256": stage_sig,
            "exposure_schedule_sha256": exposure_sig, **({"test_image_content_sha256": test_img_sig} if test_img_sig else {}), **ov_audit}


def _eff_seed(cfg: dict[str, Any], key: str) -> Any:
    val = cfg.get(key)
    if val is None and key == "class_order_seed":
        return 11
    return cfg.get("seed") if val is None else val


def is_resume_config_and_lock_valid(
    cached_cfg: dict[str, Any],
    expected_cfg: dict[str, Any] | None = None,
    expected_hashes: dict[str, Any] | None = None,
    run_lock_path: Path | None = None,
    *,
    cached_provenance: dict[str, Any] | None = None,
    expected_split: str | None = None,
    expected_git_commit: str | None = None,
    expected_turbo: bool | None = None,
    expected_code_tree_sha256: str | None = None,
    expected_hw: dict[str, Any] | None = None,
) -> bool:
    """Strictly validate cached run config, completed RUN_LOCK status, run_id, and run_fingerprint provenance."""
    if expected_cfg is not None:
        if v6_enabled(cached_cfg) != v6_enabled(expected_cfg):
            return False
        if v6_enabled(expected_cfg) and v6_parameters(cached_cfg) != v6_parameters(expected_cfg):
            return False
        if str(cached_cfg.get("dataset", "crisismmd")) != str(expected_cfg.get("dataset", "crisismmd")):
            return False
        if str(cached_cfg.get("protocol", "")).upper() != str(expected_cfg.get("protocol", "")).upper():
            return False
        for k in ("backbone", "model_id", "revision", "model_override", "seed", "lora_rank", "lora_alpha", "epochs", "effective_batch_size", "micro_batch_size", "objectives"):
            if cached_cfg.get(k) != expected_cfg.get(k):
                return False
        if _eff_seed(cached_cfg, "split_seed") != _eff_seed(expected_cfg, "split_seed"):
            return False
        if _eff_seed(cached_cfg, "class_order_seed") != _eff_seed(expected_cfg, "class_order_seed"):
            return False
        for bkey in ("deterministic", "use_amp", "include_mg_clip"):
            if bool(cached_cfg.get(bkey, True)) != bool(expected_cfg.get(bkey, True)):
                return False
        if str(cached_cfg.get("shrinkage", "oas")) != str(expected_cfg.get("shrinkage", "oas")):
            return False
        if abs(float(cached_cfg.get("mnar_missing_rate", 1.0)) - float(expected_cfg.get("mnar_missing_rate", 1.0))) > 1e-12:
            return False
        if str(cached_cfg.get("text_source_mode", "annotated_report")) != str(expected_cfg.get("text_source_mode", "annotated_report")):
            return False
        c_sub = sorted(str(a) for a in cached_cfg["arms_subset"]) if cached_cfg.get("arms_subset") else None
        e_sub = sorted(str(a) for a in expected_cfg["arms_subset"]) if expected_cfg.get("arms_subset") else None
        if c_sub != e_sub:
            return False
        if "lr" in cached_cfg or "lr" in expected_cfg:
            if abs(float(cached_cfg.get("lr", -1.0)) - float(expected_cfg.get("lr", -2.0))) > 1e-12:
                return False
        if abs(float(cached_cfg.get("weight_decay", 0.0)) - float(expected_cfg.get("weight_decay", 0.0))) > 1e-12:
            return False
        if "mg_clip_lr" in cached_cfg or "mg_clip_lr" in expected_cfg:
            eff_c = float(cached_cfg.get("mg_clip_lr", max(float(cached_cfg.get("lr", 0.0)), 5e-4)))
            eff_e = float(expected_cfg.get("mg_clip_lr", max(float(expected_cfg.get("lr", 0.0)), 5e-4)))
            if abs(eff_c - eff_e) > 1e-12:
                return False
    if expected_hashes is not None or run_lock_path is not None:
        if run_lock_path is None or not run_lock_path.is_file() or expected_hashes is None:
            return False
        lock = json.loads(run_lock_path.read_text(encoding="utf8"))
        if lock.get("status") != "completed":
            return False
        if expected_split is not None and expected_split not in (lock.get("completed_splits") or []):
            return False
        lock_rid, lock_fp = lock.get("run_id"), lock.get("run_fingerprint")
        if not (isinstance(lock_rid, str) and lock_rid and isinstance(lock_fp, str) and lock_fp):
            return False
        lh = lock.get("dataset_hashes", {})
        exp_m = expected_hashes.get("dataset_manifest_sha256")
        exp_s = expected_hashes.get("stage_contract_sha256")
        if not (isinstance(exp_m, str) and exp_m and isinstance(exp_s, str) and exp_s):
            return False
        if lh.get("dataset_manifest_sha256") != exp_m or lh.get("stage_contract_sha256") != exp_s:
            return False
        if not isinstance(cached_provenance, dict):
            return False
        if (
            cached_provenance.get("optimizer_batch_policy") != lock.get("optimizer_batch_policy")
            or cached_provenance.get("run_id") != lock_rid
            or cached_provenance.get("run_fingerprint") != lock_fp
            or cached_provenance.get("dataset_manifest_sha256") != exp_m
            or cached_provenance.get("stage_contract_sha256") != exp_s
        ):
            return False
        lk_ct, pv_ct = lock.get("code_tree_sha256"), cached_provenance.get("code_tree_sha256")
        if lk_ct is not None or pv_ct is not None:
            if not (isinstance(lk_ct, str) and lk_ct and lk_ct == pv_ct):
                return False
        if expected_code_tree_sha256 is not None and lk_ct != expected_code_tree_sha256:
            return False
        if expected_hw is not None:
            for hk, hv in expected_hw.items():
                if hk not in lock or lock.get(hk) != hv:
                    return False
                if hk in cached_provenance and cached_provenance.get(hk) != hv:
                    return False
        if expected_cfg is not None:
            eff_commit = lock.get("git_commit") if expected_git_commit is None else expected_git_commit
            eff_turbo = bool(lock.get("turbo_kernels", False)) if expected_turbo is None else bool(expected_turbo)
            if expected_git_commit is not None and lock.get("git_commit") != expected_git_commit:
                return False
            if expected_turbo is not None and bool(lock.get("turbo_kernels", False)) != bool(expected_turbo):
                return False
            exp_fp = compute_run_fingerprint(expected_cfg, expected_hashes, git_commit=eff_commit, turbo_kernels=eff_turbo)
            if lock_fp != exp_fp or cached_provenance.get("run_fingerprint") != exp_fp:
                return False
    return True
