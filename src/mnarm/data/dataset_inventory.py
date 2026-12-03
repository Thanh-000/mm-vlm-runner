"""Strict dataset cache completeness and manifest inventory audits."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile

from mnarm.core.io import sha256_file, write_json_atomic


def valid_image_file(p: Path) -> bool:
    if not p.is_file() or p.stat().st_size <= 0:
        return False
    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        with Image.open(p) as im:
            im.load()
            return im.width > 0 and im.height > 0
    except Exception:
        return False


def audit_scienceqa_mm8_inventory(
    root: Path,
    *,
    strict: bool = True,
    expected_rows: int | None = None,
    min_complete_ratio: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit ScienceQA-MM8 manifest against on-disk PNGs and fail loudly when incomplete."""
    jsonl_p = root / "scienceqa_mm8.jsonl"
    if not jsonl_p.is_file():
        hits = sorted(root.rglob("scienceqa_mm8.jsonl"))
        if not hits:
            raise FileNotFoundError(f"scienceqa_mm8.jsonl not found under {root}")
        jsonl_p = hits[0]
    base = jsonl_p.parent
    inv_meta_p = base / "scienceqa_inventory.json"
    inv_meta = json.loads(inv_meta_p.read_text(encoding="utf8")) if inv_meta_p.is_file() else {}
    exp_n = expected_rows if expected_rows is not None else inv_meta.get("expected_rows")

    records: list[dict[str, Any]] = []
    class_counts: dict[str, int] = defaultdict(int)
    reasons_by_class: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    digests = {}
    total_rows = missing_rows = corrupt_rows = 0

    for ln in jsonl_p.read_text(encoding="utf8").splitlines():
        if not ln.strip():
            continue
        total_rows += 1
        row = json.loads(ln)
        c_key = str(row.get("label", "unknown"))
        img_p = base / str(row["image_rel"]).replace("\\", "/").lstrip("/")
        if not img_p.is_file() or img_p.stat().st_size <= 0:
            missing_rows += 1
            reasons_by_class[c_key]["missing_image"] += 1
            continue
        if not valid_image_file(img_p):
            corrupt_rows += 1
            reasons_by_class[c_key]["corrupt_image"] += 1
            continue
        expected_digest = row.get("image_sha256")
        if expected_digest:
            if img_p not in digests:
                digests[img_p] = sha256_file(img_p)
            if digests[img_p] != expected_digest:
                corrupt_rows += 1
                reasons_by_class[c_key]["image_sha256_mismatch"] += 1
                continue
        class_counts[c_key] += 1
        records.append({
            "uid": str(row["uid"]),
            "group_id": str(row["group_id"]),
            "label": int(row["label"]),
            "text": str(row["text"]),
            "image": img_p, "image_rel": img_p.relative_to(base).as_posix(),
            **({"image_sha256": str(expected_digest)} if expected_digest else {}),
            **({"official_split": str(row["official_split"])} if row.get("official_split") else {}),
            **({"skill": str(row["skill"])} if row.get("skill") else {}),
        })

    valid_rows = len(records)
    sha_ok = (not inv_meta.get("jsonl_sha256")) or (sha256_file(jsonl_p) == inv_meta.get("jsonl_sha256"))
    ok = bool(
        valid_rows > 0
        and missing_rows == 0
        and corrupt_rows == 0
        and sha_ok
        and ("class_counts" not in inv_meta or inv_meta["class_counts"] == dict(class_counts))
        and (valid_rows / max(total_rows, 1)) >= float(min_complete_ratio)
        and (exp_n is None or total_rows == int(exp_n))
    )
    inv = {
        "schema": "mnarm-scienceqa-inventory-v1",
        "ok": ok,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "missing_rows": missing_rows,
        "corrupt_rows": corrupt_rows,
        "expected_rows": int(exp_n) if exp_n is not None else None,
        "jsonl_sha256_match": sha_ok,
        "inventory_present": bool(inv_meta.get("jsonl_sha256") and inv_meta.get("expected_rows")),
        "image_files_hash_checked": len(digests),
        "class_counts": dict(sorted(class_counts.items())),
        "reasons_by_class": {k: dict(v) for k, v in sorted(reasons_by_class.items())},
    }
    if strict and not ok:
        raise RuntimeError(
            f"Incomplete ScienceQA-MM8 cache under {base}: "
            f"valid={valid_rows}/{total_rows}, expected={exp_n}, missing={missing_rows}, corrupt={corrupt_rows}, sha_ok={sha_ok}"
        )
    return records, inv


def write_scienceqa_inventory(dest_dir: Path, records_count: int, class_counts: dict[str, int]) -> Path:
    """Persist verified ScienceQA-MM8 inventory metadata atomically after extraction finishes."""
    jsonl_p = dest_dir / "scienceqa_mm8.jsonl"
    payload = {
        "schema": "mnarm-scienceqa-inventory-v1",
        "expected_rows": int(records_count),
        "class_counts": dict(sorted(class_counts.items())),
        "jsonl_sha256": sha256_file(jsonl_p),
    }
    path = dest_dir / "scienceqa_inventory.json"
    write_json_atomic(path, payload)
    return path


def is_scienceqa_cache_complete(dest_dir: Path) -> bool:
    """Return True only when ScienceQA-MM8 manifest + inventory + every referenced PNG are intact."""
    try:
        if any(dest_dir.glob("*.parquet")):
            return False
        _, inv = audit_scienceqa_mm8_inventory(dest_dir, strict=False)
        return bool(inv.get("ok") and inv["inventory_present"])
    except Exception:
        return False


def is_incidents_vqa_cache_complete(dest_dir: Path) -> bool:
    """Return True only when DisasterVQA annotations and all referenced incidents1m images exist."""
    hits = sorted(dest_dir.rglob("disastervqa_annotations.jsonl"))
    if not hits:
        return False
    ann_p = hits[0]
    base_dir = ann_p.parent
    img_rels: set[str] = set()
    for ln in ann_p.read_text(encoding="utf8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if row.get("dataset_source") == "incidents1m":
            img_rels.add(str(row["image_path"]).replace("\\", "/").lstrip("/"))
    return bool(img_rels) and all(valid_image_file(base_dir / rel) for rel in img_rels)


def is_disaster_m3_cache_complete(dest_dir: Path) -> bool:
    """Return True only when DisasterM3 benchmark_release.json and all referenced post images exist."""
    hits = sorted(dest_dir.rglob("benchmark_release.json"))
    if not hits:
        return False
    bench_p = hits[0]
    base_dir = bench_p.parent
    rows = json.loads(bench_p.read_text(encoding="utf8"))
    img_rels = {
        str(r.get("post_image_path", "")).replace("\\", "/").lstrip("/")
        for r in rows
        if r.get("task") == "Disaster Report" and str(r.get("post_image_path", "")).strip()
    }
    return bool(img_rels) and all(valid_image_file(base_dir / rel) for rel in img_rels)


def _row_uid(row: dict[str, Any]) -> str:
    return str(row.get("sample_id") or row.get("uid"))


def assert_zero_split_overlap(
    rows_by_split: dict[str, list[dict[str, Any]]],
    *,
    official_eval_splits: bool = False,
    allow_official_shared_views: bool = False,
) -> dict[str, int]:
    """Reject shared identities. For official dev/test rows, report exact-image overlap separately."""
    splits = sorted(k for k, v in rows_by_split.items() if v is not None)
    uid_sets = {s: {_row_uid(r) for r in rows_by_split[s]} for s in splits}
    img_sets = {s: {str(r["image"]) for r in rows_by_split[s] if "image" in r} for s in splits}
    txt_sets = {s: {str(r["text_sha256"]) for r in rows_by_split[s] if "text_sha256" in r and not r.get("shared_instruction_prompt")} for s in splits}

    img_hashes = {s: {r["image_sha256"] for r in rows_by_split[s] if r.get("image_sha256")} for s in splits}
    for sp in splits:
        if len(uid_sets[sp]) != len(rows_by_split[sp]) or "None" in uid_sets[sp]:
            raise ValueError(f"Duplicate or missing sample identifier in {sp}")
    audit: dict[str, int] = {}
    for idx_a, sp_a in enumerate(splits):
        for sp_b in splits[idx_a + 1 :]:
            uid_ov = len(uid_sets[sp_a] & uid_sets[sp_b])
            img_ov = len(img_sets[sp_a] & img_sets[sp_b])
            txt_ov = len(txt_sets[sp_a] & txt_sets[sp_b])
            audit[f"{sp_a}_{sp_b}_uid_overlap"] = uid_ov
            audit[f"{sp_a}_{sp_b}_image_overlap"] = img_ov
            audit[f"{sp_a}_{sp_b}_text_overlap"] = txt_ov
            content_ov = len(img_hashes[sp_a] & img_hashes[sp_b])
            if img_hashes[sp_a] and img_hashes[sp_b]:
                audit[f"{sp_a}_{sp_b}_image_sha256_overlap"] = content_ov
            keep_official = official_eval_splits and bool({sp_a, sp_b} & {"dev", "test"})
            keep_views = keep_official and allow_official_shared_views
            if uid_ov or (img_ov and not keep_views) or (txt_ov and not keep_views) or (content_ov and not keep_official):
                raise ValueError(
                    f"Data leakage detected between {sp_a} and {sp_b}: "
                    f"uid={uid_ov}, image={img_ov}, text_sha256={txt_ov}, image_sha256={content_ov}"
                )
    return audit
