"""Prepare the DMD archive and verify the extracted image/caption inventory on reuse."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from mnarm.core.io import sha256_bytes, sha256_file, write_json_atomic
from mnarm.data.archive_ops import aria2_download_file, extract_archive_safe
from mnarm.data.dataset_inventory import valid_image_file

DMD_UCI_URL = "https://archive.ics.uci.edu/static/public/456/multimodal+damage+identification+for+humanitarian+computing.zip"
# SHA-256 of sorted "relative_path\tbyte_count\n" entries for the .jpg/.txt
# files in UCI dataset 456's published directory listing (11,711 entries).
DMD_UCI_LISTING_SHA256 = "04ccad05d000d2087333386ef73dd3838f2d340e8a0262f1e8c24344d39e002c"
_DMD_DIR_MAP = {
    "fires": 0, "fire": 0,
    "floods": 1, "flood": 1,
    "natural_landscape": 2, "damaged_nature": 2, "nature": 2,
    "infrastructural": 3, "damaged_infrastructure": 3, "infrastructure": 3,
    "human_damage": 4, "damaged_human": 4, "human": 4,
    "non_damage": 5, "nondamage": 5, "non_damaged": 5,
}

def _inventory(root: Path) -> dict[str, str]:
    suffixes = {".jpg", ".jpeg", ".png", ".webp", ".txt"}
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in suffixes}


def _listing_digest(root: Path, files: dict[str, str]) -> str:
    entries = (f"{name}\t{(root / name).stat().st_size}\n" for name in sorted(files))
    return sha256_bytes("".join(entries).encode("utf8"))


def _prepared_root(root: Path, receipt: dict[str, Any]) -> Path:
    directory = Path(receipt["directory"])
    if len(directory.parts) != 1 or not directory.name.startswith("dmd_release_"):
        raise ValueError("Invalid DMD inventory directory")
    return root / directory


def is_dmd_cache_complete(root: Path, archive_path: Path | None = None, *, require_uci_listing: bool = False) -> bool:
    try:
        receipt = json.loads((root / "dmd_inventory.json").read_text(encoding="utf8"))
        if require_uci_listing and receipt.get("listing_sha256") != DMD_UCI_LISTING_SHA256:
            return False
        if archive_path is not None and receipt["archive_sha256"] != sha256_file(archive_path):
            return False
        return bool(receipt["files"]) and receipt["files"] == _inventory(_prepared_root(root, receipt))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def prepare_dmd(dest_dir: Path, archive_path: Path | None = None, *, require_uci_listing: bool = False) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    require_uci_listing = require_uci_listing or archive_path is None
    if is_dmd_cache_complete(dest_dir, archive_path, require_uci_listing=require_uci_listing):
        return dest_dir
    archive = archive_path or aria2_download_file(DMD_UCI_URL, dest_dir / "dmd_uci_456.zip", min_bytes=500_000)
    with tempfile.TemporaryDirectory(dir=dest_dir) as tmp:
        release = Path(tmp) / "release"
        extract_archive_safe(archive, release)
        for inner in list(release.rglob("*.zip")):
            extract_archive_safe(inner, release)
        counts: dict[str, int] = {}
        rows = _scan_dmd_records(release, counts)
        if {r["label"] for r in rows} != set(range(6)):
            raise ValueError("DMD archive lacks eligible image/caption pairs for one or more classes")
        files = _inventory(release)
        listing = _listing_digest(release, files)
        if require_uci_listing and listing != DMD_UCI_LISTING_SHA256:
            raise ValueError("DMD official archive differs from the pinned UCI file listing")
        directory = "dmd_release_" + Path(tmp).name
        release.rename(dest_dir / directory)
        write_json_atomic(dest_dir / "dmd_inventory.json",
                          {"archive_sha256": sha256_file(archive), "listing_sha256": listing,
                           "directory": directory, "files": files, "pair_counts": counts})
    return dest_dir


def scan_dmd_records(root: Path) -> list[dict[str, Any]]:
    receipt = root / "dmd_inventory.json"
    if receipt.is_file():
        if not is_dmd_cache_complete(root):
            raise ValueError("DMD prepared cache differs from its archive inventory")
        root = _prepared_root(root, json.loads(receipt.read_text(encoding="utf8")))
    return _scan_dmd_records(root)


def _scan_dmd_records(root: Path, counts: dict[str, int] | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    tally = dict(images_in_classes=0, missing_caption=0, empty_caption=0, eligible_pairs=0)
    for img_p in sorted(root.rglob("*")):
        if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp") or not img_p.is_file():
            continue
        cls_idx = next((_DMD_DIR_MAP[p.lower()] for p in reversed(img_p.relative_to(root).parts[:-1]) if p.lower() in _DMD_DIR_MAP), None)
        if cls_idx is None:
            continue
        tally["images_in_classes"] += 1
        txt_p = next(
            (c for c in (img_p.with_suffix(".txt"), img_p.parent / "text" / f"{img_p.stem}.txt", img_p.parent.parent / "text" / f"{img_p.stem}.txt") if c.is_file()),
            None,
        )
        if txt_p is None:
            tally["missing_caption"] += 1
            continue
        txt = " ".join(txt_p.read_text(encoding="utf8", errors="replace").split())
        if not txt:
            tally["empty_caption"] += 1
            continue
        if not valid_image_file(img_p):
            raise ValueError(f"Undecodable DMD image paired with caption: {img_p.name}")
        tally["eligible_pairs"] += 1
        records.append({"uid": f"dmd:{img_p.stem}_{cls_idx}", "group_id": f"{img_p.stem}", "label": cls_idx, "text": txt, "image": img_p, "image_rel": img_p.relative_to(root).as_posix()})
    if counts is not None:
        counts.update(tally)
    return records
