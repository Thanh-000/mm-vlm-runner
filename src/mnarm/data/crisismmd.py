"""CrisisMMD P1-P4 contract loader with strict split-overlap and dev-only guards."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any

from mnarm.core.io import sha256_bytes, sha256_file
from mnarm.data.dataset_inventory import assert_zero_split_overlap
from mnarm.data.tensor_store import MaskedRowsDataset, PreprocessedTensorStore

CRISISMMD_CLASSES = [
    "not_humanitarian",
    "other_relevant_information",
    "rescue_volunteering_or_donation_effort",
    "infrastructure_and_utility_damage",
    "affected_individuals",
    "injured_or_dead_people",
    "vehicle_damage",
    "missing_or_found_people",
]

ORIGINAL_PROMPTS = [
    "a social media post unrelated to humanitarian disaster response.",
    "a social media post with other relevant information about a disaster.",
    "a social media post about rescue, volunteering or donation efforts.",
    "a social media post about damage to infrastructure and utilities.",
    "a social media post about people affected by a disaster.",
    "a social media post about injured or dead people.",
    "a social media post about damaged vehicles.",
    "a social media post about missing or found people.",
]

UNSEEN_PROMPTS = [
    "an ordinary photo or update not describing a crisis or emergency event",
    "general breaking news, alerts, or background details during a calamity",
    "volunteers, emergency responders, shelters, or charitable relief supplies",
    "collapsed buildings, broken bridges, flooded roads, or downed power lines",
    "displaced residents or survivors impacted by an emergency situation",
    "casualties, wounded victims, medical stretchers, or loss of life",
    "wrecked cars, crushed trucks, or damaged boats after a disaster",
    "missing persons alerts, search efforts, or reunited family members",
]


def uid_hash(*parts: Any) -> str:
    """Compute canonical SHA-256 sample identifier matching CrisisMMD manifests."""
    raw = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=False).encode("utf8")
    return sha256_bytes(raw)


def _read_crisismmd_tsv_texts(splits_zip: Path, split_name: str, rows: list[dict[str, Any]]) -> dict[str, str]:
    expected = {r["sample_id"]: r for r in rows}
    if len(expected) != len(rows):
        raise ValueError(f"Duplicate manifest UID in {split_name}")
    texts: dict[str, str] = {}
    with zipfile.ZipFile(splits_zip) as zf:
        matches = [
            name
            for name in zf.namelist()
            if not name.startswith("__MACOSX") and name.endswith(f"task_humanitarian_text_img_{split_name}.tsv")
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected 1 TSV for split={split_name} in {splits_zip}, found {matches}")
        with zf.open(matches[0]) as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t"):
                uid = uid_hash(row["tweet_id"], row["image_id"])
                if uid in texts or uid not in expected:
                    raise ValueError(f"Duplicate or unexpected TSV UID in {split_name}: {uid}")
                ref = expected[uid]
                if "image" in row and row["image"] != ref["image"]:
                    raise ValueError(f"Image path mismatch in {split_name}: {uid}")
                for field in ("label", "label_text", "label_image"):
                    if field in row and field in ref:
                        idx = int(ref[field])
                        if not 0 <= idx < len(CRISISMMD_CLASSES) or CRISISMMD_CLASSES[idx] != row[field]:
                            raise ValueError(f"Manifest/TSV {field} mismatch in {split_name}: {uid}")
                texts[uid] = row["tweet_text"]
    if texts.keys() != expected.keys():
        raise ValueError(f"Missing TSV UIDs in {split_name}")
    return texts


def extract_contracts_from_a2z_zip(a2z_zip: Path, dest_dir: Path) -> Path:
    """Extract and SHA-verify contract files from a full A2Z bundle or lite contract ZIP."""
    if not a2z_zip.is_file():
        raise FileNotFoundError(f"Contracts ZIP not found: {a2z_zip}")
    if not zipfile.is_zipfile(a2z_zip):
        size = a2z_zip.stat().st_size
        with a2z_zip.open("rb") as fh:
            head = fh.read(120)
        head_low = head.lower()
        if b"<html" in head_low or b"<!doctype" in head_low:
            raise zipfile.BadZipFile(
                f"{a2z_zip} is an HTML page (size={size} B), not a ZIP "
                "(common when curling a Google Drive share URL; use gdown or Drive mount)."
            )
        raise zipfile.BadZipFile(
            f"{a2z_zip} is not a valid ZIP file (size={size} B, header={head[:32]!r}); "
            "upload may be truncated or wrong file."
        )

    prefix = "dense_bundle/kit/inputs/"
    required = ("manifest.json", "PLANS.json", "partition_contract.json", "splits.zip")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a2z_zip) as zf:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX/") and not n.endswith("/")]
        if "BUNDLE_MANIFEST.json" in names:
            bm = json.loads(zf.read("BUNDLE_MANIFEST.json"))
            for rel, meta in bm["files"].items():
                if not rel.startswith(prefix):
                    continue
                blob = zf.read(f"blobs/{meta['sha256']}")
                if sha256_bytes(blob) != meta["sha256"]:
                    raise ValueError(f"SHA mismatch extracting {rel} from {a2z_zip}")
                sub = rel.split(prefix, 1)[1]
                out_path = dest_dir / sub
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(blob)
        else:
            by_base = {Path(n).name: n for n in names}
            expected_shas: dict[str, str] = {}
            if "CONTRACT_SHA256.json" in by_base:
                expected_shas = json.loads(zf.read(by_base["CONTRACT_SHA256.json"]))
            for req in required:
                member = by_base.get(req)
                if member is None:
                    raise FileNotFoundError(f"Missing {req} inside lightweight contracts ZIP {a2z_zip}")
                blob = zf.read(member)
                if req in expected_shas and sha256_bytes(blob) != expected_shas[req]:
                    raise ValueError(f"SHA mismatch extracting {req} from {a2z_zip}")
                (dest_dir / req).write_bytes(blob)

    missing = [req for req in required if not (dest_dir / req).is_file()]
    if missing:
        raise FileNotFoundError(f"Extraction from {a2z_zip} missing required files: {missing}")
    return dest_dir


def load_crisismmd_contracts(
    seq_inputs_dir: Path,
    images_dir: Path,
    protocol: str,
    allow_test: bool = False,
    seed: int = 11,
    split_seed: int | None = None,
    class_order_seed: int | None = None,
    mnar_missing_rate: float = 1.0,
    legacy_overlap_contract: bool = False,
) -> dict[str, Any]:
    """Preserve official evaluation splits and expose exact-image overlap for sensitivity analysis."""
    if protocol not in ("P1", "P2", "P3", "P4"):
        raise ValueError(f"Unsupported CrisisMMD protocol: {protocol}")

    manifest_bytes = (seq_inputs_dir / "manifest.json").read_bytes()
    plans_bytes = (seq_inputs_dir / "PLANS.json").read_bytes()
    pc_path = seq_inputs_dir / "partition_contract.json"
    if not pc_path.is_file():
        raise FileNotFoundError(f"Missing partition_contract.json in {seq_inputs_dir}")
    pc_bytes = pc_path.read_bytes()

    manifest = json.loads(manifest_bytes)
    pc = json.loads(pc_bytes)

    splits_zip = seq_inputs_dir / "splits.zip"
    if manifest.get("classes", CRISISMMD_CLASSES) != CRISISMMD_CLASSES or manifest.get("primary_target", "label_for_all_modes") != "label_for_all_modes":
        raise ValueError("CrisisMMD requires canonical class order and a common label for all views")
    if "annotation_sha256" in manifest and manifest["annotation_sha256"] != sha256_file(splits_zip):
        raise ValueError("CrisisMMD splits.zip differs from manifest annotation_sha256")
    active_splits = ("train", "dev", "test") if allow_test else ("train", "dev")
    texts_by_split = {sp: _read_crisismmd_tsv_texts(splits_zip, sp, manifest["rows"][sp]) for sp in active_splits}

    lookup: dict[str, dict[str, Any]] = {}
    earlier_images: set[str] = set()
    shared_image_uids: dict[str, list[str]] = {}
    for split_name in active_splits:
        tmap = texts_by_split[split_name]
        split_images: set[str] = set()
        shared_image_uids[split_name] = []
        for row in manifest["rows"][split_name]:
            sid = row["sample_id"]
            txt = tmap[sid]
            if sha256_bytes(txt.encode("utf8")) != row["text_sha256"]:
                raise ValueError(f"Text SHA mismatch on {split_name} uid={sid}")
            img_p = images_dir / row["image"]
            if not img_p.is_file():
                raise FileNotFoundError(f"Missing CrisisMMD image for {split_name}: {img_p}")
            digest = sha256_file(img_p)
            if row.get("image_sha256") and row["image_sha256"] != digest:
                raise ValueError(f"Image SHA mismatch on {split_name} uid={sid}")
            row["image_sha256"] = digest
            if digest in earlier_images:
                shared_image_uids[split_name].append(sid)
            split_images.add(digest)
            lookup[sid] = {"uid": sid, "label": int(row["label"]), "text": txt, "image": img_p}

        earlier_images.update(split_images)

    overlap_audit = assert_zero_split_overlap(manifest["rows"], official_eval_splits=True)
    dev_rows = [{"uid": r["sample_id"], "group_id": str(r.get("image_sha256") or r["sample_id"]), "label": int(r["label"]), "mask": ["text", "image"]} for r in manifest["rows"]["dev"]]
    test_rows = (
        [{"uid": r["sample_id"], "group_id": str(r.get("image_sha256") or r["sample_id"]), "label": int(r["label"]), "mask": ["text", "image"]} for r in manifest["rows"]["test"]]
        if allow_test
        else None
    )

    tr_ev = sorted({str(r["image"]).split("/")[1] for r in manifest["rows"]["train"] if "/" in str(r["image"])})
    dv_ev = sorted({str(r["image"]).split("/")[1] for r in manifest["rows"]["dev"] if "/" in str(r["image"])})
    ev_ov = {"train_events": tr_ev, "dev_events": dv_ev, "shared_events": sorted(set(tr_ev) & set(dv_ev)), "unseen_dev_events": sorted(set(dv_ev) - set(tr_ev)), "evaluation_regime": "new_samples_within_seen_events"}
    mod_lbls = {sp: {r["sample_id"]: {"label": int(r["label"]), "label_text": int(r["label_text"]), "label_image": int(r["label_image"]), "event": str(r["image"]).split("/")[1] if "/" in str(r["image"]) else ""} for r in manifest["rows"][sp] if "label_text" in r and "label_image" in r} for sp in active_splits}

    tr_by_uid = {r["sample_id"]: r for r in manifest["rows"]["train"]}
    is_frozen_default = (
        bool(legacy_overlap_contract)
        and (int(seed) == 11)
        and (class_order_seed is None)
        and (split_seed is None)
        and (float(mnar_missing_rate) >= 1.0 - 1e-9)
    )
    if not is_frozen_default:
        from mnarm.data.protocol_builder import build_stages_from_splits

        def _norm_split(rows_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "uid": r["sample_id"],
                    "sample_id": r["sample_id"],
                    "group_id": r["sample_id"],
                    "label": int(r["label"]),
                    "text": lookup[r["sample_id"]]["text"] if r["sample_id"] in lookup else "",
                    "text_sha256": r["text_sha256"],
                    "image": images_dir / r["image"], "image_rel": r["image"],
                    "image_sha256": str(r.get("image_sha256", "")),
                }
                for r in rows_raw
            ]

        dyn = build_stages_from_splits(
            dataset_name="crisismmd",
            tr_rows=_norm_split(manifest["rows"]["train"]),
            dev_rows_raw=_norm_split(manifest["rows"]["dev"]),
            test_rows_raw=_norm_split(manifest["rows"]["test"]),
            class_names=CRISISMMD_CLASSES,
            orig_prompts=ORIGINAL_PROMPTS,
            unseen_prompts=UNSEEN_PROMPTS,
            protocol=protocol,
            allow_test=allow_test,
            seed=int(seed),
            split_seed=split_seed,
            class_order_seed=class_order_seed,
            mnar_missing_rate=float(mnar_missing_rate),
            overlap_audit=overlap_audit,
            official_eval_splits=True,
            hash_test_image_sha=False,
            lookup_override=lookup,
        )
        dyn["hashes"] = {
            **dyn["hashes"],
            "manifest_sha256": sha256_bytes(manifest_bytes),
            "plans_sha256": sha256_bytes(plans_bytes),
            "partition_contract_sha256": sha256_bytes(pc_bytes),
        }
        dyn["modality_labels"], dyn["event_overlap"] = mod_lbls, ev_ov
        dyn["shared_image_uids"] = shared_image_uids
        sha_by_uid = {r["sample_id"]: str(r.get("image_sha256") or r["sample_id"]) for sp in active_splits for r in manifest["rows"][sp]}
        for r_d in dyn["dev"]:
            r_d["group_id"] = sha_by_uid.get(r_d["uid"], r_d["uid"])
        if dyn.get("test"):
            for r_t in dyn["test"]:
                r_t["group_id"] = sha_by_uid.get(r_t["uid"], r_t["uid"])
        return dyn
    plans = json.loads(plans_bytes)[protocol]
    stage_plans: list[dict[str, Any]] = []
    joint_so_far: dict[str, dict[str, Any]] = {}
    obs_mods: dict[str, set[str]] = {}
    obs_paired: set[str] = set()
    for t_idx in range(4):
        st = t_idx + 1
        pl = plans[t_idx]
        spec = pc["protocols"][protocol][t_idx]
        fit_t = [
            {"uid": uid, "label": int(tr_by_uid[uid]["label"]), "mask": list(spec["modalities"])}
            for uid in spec["train_ids"]
        ]
        bank_new_mod, bank_new_pair = [], []
        for rec in fit_t:
            uid = rec["uid"]
            prev = obs_mods.setdefault(uid, set())
            added = [m for m in rec["mask"] if m not in prev]
            if added:
                bank_new_mod.append({"uid": uid, "label": rec["label"], "mask": added})
            prev.update(rec["mask"])
            if len(prev) == 2 and uid not in obs_paired:
                bank_new_pair.append({"uid": uid, "label": rec["label"], "mask": ["text", "image"]})
                obs_paired.add(uid)
        buf_before = [
            {"uid": r["uid"], "label": int(r["label"]), "mask": list(r["mask"])}
            for r in (plans[t_idx - 1]["buffer"] if t_idx > 0 else [])
        ]
        buf_after = [{"uid": r["uid"], "label": int(r["label"]), "mask": list(r["mask"])} for r in pl["buffer"]]
        cal_latest = [
            {"uid": r["uid"], "label": int(r["label"]), "mask": list(r["mask"])}
            for r in pl["calibration_latest_views"]
        ]
        joint_before = [dict(v) for v in joint_so_far.values()]
        for rec in fit_t:
            joint_so_far[rec["uid"]] = dict(rec)
        if protocol in ("P1", "P2") and st >= 2:
            for rec in joint_so_far.values():
                rec["mask"] = ["text", "image"]
        stage_plans.append(
            {
                "stage": st,
                "new_classes": sorted({r["label"] for r in fit_t}) if not (protocol in ("P1", "P2") and st == 2) else [],
                "seen_classes": [int(c) for c in pl["seen_classes"]],
                "fit": fit_t,
                "bank_new_mod": bank_new_mod,
                "bank_new_pair": bank_new_pair,
                "buffer_before": buf_before,
                "buffer_after": buf_after,
                "joint_before": joint_before,
                "calibration_latest_views": cal_latest,
            }
        )

    from mnarm.data.replay_and_hashes import compute_contract_hashes
    leg_n = lambda rs: [{"uid": r["sample_id"], "label": int(r["label"]), "text_sha256": r["text_sha256"], "image": images_dir / r["image"], "image_rel": r["image"], "image_sha256": str(r.get("image_sha256", "")), "group_id": r["sample_id"]} for r in rs]
    leg_h = compute_contract_hashes(leg_n(manifest["rows"]["train"]), leg_n(manifest["rows"]["dev"]), leg_n(manifest["rows"]["test"]), stage_plans, overlap_audit, {"protocol": protocol, "legacy": True}, hash_test_image_sha=False)
    return {
        "name": "crisismmd", "protocol": protocol, "allow_test": bool(allow_test), "num_classes": 8, "num_stages": 4,
        "class_names": list(CRISISMMD_CLASSES), "orig_prompts": list(ORIGINAL_PROMPTS), "unseen_prompts": list(UNSEEN_PROMPTS),
        "early_classes": [0, 3, 5] if protocol in ("P1", "P2") else [0, 1, 4, 5],
        "late_classes": [1, 2, 4, 6, 7] if protocol in ("P1", "P2") else [2, 3, 6, 7],
        "shared_image_uids": shared_image_uids,
        "stages": stage_plans, "dev": dev_rows, "test": test_rows, "lookup": lookup, "modality_labels": mod_lbls, "event_overlap": ev_ov,
        "hashes": {"manifest_sha256": sha256_bytes(manifest_bytes), "plans_sha256": sha256_bytes(plans_bytes), "partition_contract_sha256": sha256_bytes(pc_bytes), **leg_h},
    }


__all__ = [
    "CRISISMMD_CLASSES", "ORIGINAL_PROMPTS", "UNSEEN_PROMPTS",
    "MaskedRowsDataset", "PreprocessedTensorStore", "assert_zero_split_overlap",
    "extract_contracts_from_a2z_zip", "load_crisismmd_contracts", "uid_hash",
]
