"""Out-of-domain general multimodal benchmark: ScienceQA-MM8 (8 academic image-text topics)."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from mnarm.core.io import sha256_bytes, sha256_file
from mnarm.data.archive_ops import aria2_download_file, extract_archive_safe
from mnarm.data.dataset_inventory import audit_scienceqa_mm8_inventory, is_scienceqa_cache_complete, write_scienceqa_inventory

SCIENCEQA_HF_REPO = "derek-thomas/ScienceQA"
SCIENCEQA_HF_SHA = "f18b0a70359ebfb41f658fd564208d0355b013f4"
# LFS object IDs from the pinned Hub revision above.
SCIENCEQA_PARQUETS = {
    "data/train-00000-of-00001-1028f23e353fbe3e.parquet": "62c90a28e3fb1bc0ad7bbcab1ac62b483ae6758291a655944d8f494bf6445745",
    "data/validation-00000-of-00001-6c7328ff6c84284c.parquet": "e66b5215ce71e748ade4ee629bc14fbf86762071d355a4fcd831581cc04d72d8",
    "data/test-00000-of-00001-f0e719df791966ff.parquet": "235e92d1f30155266df76bc9f28fc6e4fcb6bec2c6a8c7d67f9086ea6b392a84",
}


SCIENCEQA_CLASSES = [
    "geography",
    "biology",
    "physics",
    "engineering_practices",
    "earth_science",
    "chemistry",
    "us_history",
    "economics",
]

SCIENCEQA_ORIG_PROMPTS = [
    "an educational diagram and visual question about maps, continents, states, or geography.",
    "an educational diagram and visual question about organisms, cells, ecosystems, or biology.",
    "an educational diagram and visual question about forces, motion, energy, circuits, or physics.",
    "an educational diagram and visual question about scientific experiments, hypotheses, and engineering practices.",
    "an educational diagram and visual question about weather, rocks, fossils, astronomy, or earth science.",
    "an educational diagram and visual question about atoms, molecules, chemical reactions, or states of matter.",
    "an educational diagram and visual question about historical timelines, documents, or United States history.",
    "an educational diagram and visual question about trade, scarcity, supply and demand, or economics.",
]

SCIENCEQA_UNSEEN_PROMPTS = [
    "academic classroom illustration paired with cartography or regional spatial reasoning",
    "life science figure paired with anatomy, genetics, or food-web question",
    "mechanics, optics, thermodynamics, or electricity instructional figure",
    "controlled variable design and laboratory inquiry reasoning schematic",
    "geological strata, meteorology, or planetary science instructional plate",
    "molecular structure, periodic property, or mixture transformation graphic",
    "primary historical map, civic artifact, or American chronological question",
    "marketplace exchange, budgeting, or resource allocation scenario figure",
]

_SQA_TOPIC_MAP = {
    "geography": 0,
    "biology": 1,
    "physics": 2,
    "science-and-engineering-practices": 3,
    "earth-science": 4,
    "chemistry": 5,
    "us-history": 6,
    "economics": 7,
}

_SQA_MASK_RE = re.compile(
    r"\b(geograph(?:y|ic|ical)|biolog(?:y|ical)|physic(?:s|al)|science and engineering practices|"
    r"engineering practices|earth[-\s]science|chemist(?:ry|s)|(?:us|u\.s\.|united states)\s+history|"
    r"econom(?:ics|ic))\b",
    re.IGNORECASE,
)


def _format_sqa_text(row: dict[str, Any]) -> str:
    q = str(row.get("question") or "").strip()
    hint = str(row.get("hint") or "").strip()
    choices = [str(c).strip() for c in (row.get("choices") or []) if str(c).strip()]
    parts = [p for p in (q, f"Choices: {'; '.join(choices)}" if choices else "", hint) if p]
    clean = _SQA_MASK_RE.sub("academic concept", " ".join(" ".join(parts).split()))
    return clean[:512]


def prepare_scienceqa_mm8(dest_dir: Path, archive_path: Path | None = None) -> Path:
    """Download official ScienceQA Parquets via aria2c and materialize all 8-topic image-paired records."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    jsonl_p = dest_dir / "scienceqa_mm8.jsonl"
    img_dir = dest_dir / "images"
    if is_scienceqa_cache_complete(dest_dir):
        return dest_dir

    if archive_path is not None and archive_path.is_file():
        extract_archive_safe(archive_path, dest_dir)
        audit_scienceqa_mm8_inventory(dest_dir, strict=True)
        return dest_dir

    import pyarrow.parquet as pq

    img_dir.mkdir(parents=True, exist_ok=True)
    rows_out: list[str] = []
    cls_counts: dict[str, int] = {}
    idx_global = 0
    materialized = {}
    for rel_pq, digest in SCIENCEQA_PARQUETS.items():
        pq_name = Path(rel_pq).name
        sp_name = "train" if "train" in pq_name else ("dev" if "validation" in pq_name else "test")
        pq_local = dest_dir / pq_name
        url = f"https://huggingface.co/datasets/{SCIENCEQA_HF_REPO}/resolve/{SCIENCEQA_HF_SHA}/{rel_pq}"
        aria2_download_file(url, pq_local, checksum=f"sha256={digest}", min_bytes=50_000_000, max_conn=16)
        with pq.ParquetFile(pq_local) as pf:
            cols = ["image", "question", "choices", "hint", "topic"] + (["skill"] if "skill" in pf.schema_arrow.names else [])
            for batch in pf.iter_batches(batch_size=512, columns=cols):
                for row in batch.to_pylist():
                    topic_key = str(row.get("topic") or "").strip().lower()
                    cls_idx = _SQA_TOPIC_MAP.get(topic_key)
                    img_obj = row.get("image")
                    img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
                    if cls_idx is None or not img_bytes:
                        continue
                    img_sha = sha256_bytes(img_bytes)[:20]
                    img_p = img_dir / f"{img_sha}.png"
                    if img_sha not in materialized:
                        try:
                            with Image.open(io.BytesIO(img_bytes)) as im:
                                im.convert("RGB").save(img_p, format="PNG")
                        except OSError as exc:
                            raise ValueError(f"Undecodable eligible ScienceQA image {img_sha} in {rel_pq}") from exc
                        materialized[img_sha] = sha256_file(img_p)
                    txt = _format_sqa_text(row)
                    if not txt:
                        continue
                    idx_global += 1
                    cls_counts[str(int(cls_idx))] = cls_counts.get(str(int(cls_idx)), 0) + 1
                    rec = {
                        "uid": f"sqa:{idx_global:06d}_{img_sha}",
                        "group_id": img_sha,
                        "official_split": sp_name,
                        "label": int(cls_idx),
                        "text": txt,
                        "image_rel": f"images/{img_sha}.png",
                        "image_sha256": materialized[img_sha],
                        **({"skill": str(row["skill"])} if row.get("skill") else {}),
                    }
                    rows_out.append(json.dumps(rec, ensure_ascii=False))
        pq_local.unlink(missing_ok=True)

    if not rows_out:
        raise RuntimeError(f"Zero valid ScienceQA-MM8 image-text records extracted into {dest_dir}")
    tmp_j = jsonl_p.with_suffix(".jsonl.tmp")
    tmp_j.write_text("\n".join(rows_out) + "\n", encoding="utf8")
    tmp_j.replace(jsonl_p)
    write_scienceqa_inventory(dest_dir, len(rows_out), cls_counts)
    audit_scienceqa_mm8_inventory(dest_dir, strict=True, expected_rows=len(rows_out))
    return dest_dir


def scan_scienceqa_mm8_records(
    root: Path,
    *,
    expected_rows: int | None = None,
    min_complete_ratio: float = 1.0,
) -> list[dict[str, Any]]:
    """Verify ScienceQA-MM8 manifest + PNG completeness and return verified records."""
    records, _ = audit_scienceqa_mm8_inventory(root, strict=True, expected_rows=expected_rows, min_complete_ratio=min_complete_ratio)
    return records
