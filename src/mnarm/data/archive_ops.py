"""Safe .tar/.tar.gz/.zip archive extraction and HuggingFace Git-LFS Batch CDN fetcher."""

from __future__ import annotations

import concurrent.futures
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


def _safe_target(root: Path, rel_name: str) -> Path:
    root_res = root.resolve()
    target = (root_res / rel_name).resolve()
    if target != root_res and not str(target).startswith(str(root_res) + os.sep):
        raise ValueError(f"Unsafe archive entry escapes destination root: {rel_name!r}")
    return target


def extract_archive_safe(archive_path: Path, dest_dir: Path) -> None:
    """Safely unpack .tar, .tar.gz/.tgz, or .zip into dest_dir blocking path traversal."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = _safe_target(dest_dir, member.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))
        return
    if tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as tf:
            for member in tf.getmembers():
                if member.islnk() or member.issym():
                    raise ValueError(f"Unsafe symlink/hardlink in archive: {member.name!r}")
                _safe_target(dest_dir, member.name)
            low_name = archive_path.name.lower()
            if os.name == "posix" and shutil.which("tar"):
                if low_name.endswith((".tar.gz", ".tgz")) and shutil.which("pigz"):
                    subprocess.run(["tar", "-I", "pigz", "-xf", str(archive_path), "-C", str(dest_dir)], check=True)
                    return
                if low_name.endswith(".tar"):
                    subprocess.run(["tar", "-xf", str(archive_path), "-C", str(dest_dir)], check=True)
                    return
            kw: dict[str, Any] = {"filter": "data"} if "filter" in inspect.signature(tf.extractall).parameters else {}
            tf.extractall(dest_dir, **kw)
        return
    raise ValueError(f"Unsupported or corrupt archive format: {archive_path}")


def _digest_file(path: Path, alg: str) -> str:
    h = hashlib.new(alg)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_binary_archive(path: Path, min_bytes: int = 128) -> bool:
    """Return True if path exists, meets min_bytes, and is not an HTML error/quota page."""
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    with path.open("rb") as fh:
        head = fh.read(256).lower()
    return (b"<html" not in head) and (b"<!doctype" not in head)


def _verify_checksum(path: Path, checksum: str) -> bool:
    cs = checksum.strip().lower()
    if not cs:
        return True
    alg, _, expected = cs.partition("=")
    if not expected:
        raise ValueError("Expected checksum in algorithm=digest format")
    norm_alg = "sha256" if alg in ("sha-256", "sha256") else alg
    return _digest_file(path, norm_alg) == expected.strip()


def _aria2_single_pass(
    urls: list[str],
    dest_path: Path,
    *,
    conn: int,
    max_tries: int,
    retry_wait: int,
    headers: dict[str, str] | None = None,
    checksum: str = "",
) -> int:
    cmd = [
        "aria2c", f"-x{conn}", f"-s{conn}", "-k1M", "--min-split-size=1M",
        "--file-allocation=none", "--optimize-concurrent-downloads=true",
        "--connect-timeout=15", "--timeout=45",
        f"--max-tries={max_tries}", f"--retry-wait={retry_wait}",
        "--auto-file-renaming=false", "--allow-overwrite=true", "--console-log-level=warn",
        "-d", str(dest_path.parent), "-o", dest_path.name,
    ]
    cs = checksum.strip().lower()
    if cs.startswith(("md5=", "sha-256=")):
        cmd.append(f"--checksum={cs}")
    elif cs.startswith("sha256="):
        cmd.append(f"--checksum=sha-256={cs.split('=', 1)[1]}")
    for k, v in (headers or {}).items():
        cmd.append(f"--header={k}: {v}")
    cmd.extend(urls)
    return subprocess.run(cmd, check=False).returncode


def aria2_download_file(
    urls: str | list[str],
    dest_path: Path,
    *,
    headers: dict[str, str] | None = None,
    checksum: str = "",
    min_bytes: int = 128,
    max_conn: int = 16,
) -> Path:
    """Download file at max aria2c speed with automatic web-throttle backoff and HTML/checksum guard."""
    url_list = [urls.strip()] if isinstance(urls, str) else [u.strip() for u in urls if u.strip()]
    if not url_list:
        raise ValueError(f"Empty download URL list for {dest_path.name}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = dest_path.with_name(dest_path.name + ".sha256")
    cached_checksum = checksum
    if not cached_checksum and receipt.is_file():
        cached_checksum = "sha256=" + receipt.read_text(encoding="ascii").strip()
    if cached_checksum and is_valid_binary_archive(dest_path, min_bytes) and _verify_checksum(dest_path, cached_checksum):
        return dest_path

    hdrs = headers or {}
    with tempfile.TemporaryDirectory(dir=dest_path.parent) as scratch:
        staged = Path(scratch) / dest_path.name
        control = staged.with_name(staged.name + ".aria2")

        def valid() -> bool:
            return is_valid_binary_archive(staged, min_bytes) and _verify_checksum(staged, checksum)

        complete = False
        if shutil.which("aria2c"):
            for conn in dict.fromkeys((max_conn, min(4, max_conn))):
                code = _aria2_single_pass(url_list, staged, conn=conn, max_tries=4,
                                          retry_wait=3, headers=hdrs, checksum=checksum)
                if code == 0 and not control.exists() and valid():
                    complete = True
                    break
                staged.unlink(missing_ok=True)
                control.unlink(missing_ok=True)
        if not complete and shutil.which("curl") and not url_list[0].startswith("file://"):
            cmd = ["curl", "-fL", "--retry", "4", url_list[0], "-o", str(staged)]
            for k, v in hdrs.items():
                cmd.extend(["-H", f"{k}: {v}"])
            complete = subprocess.run(cmd, check=False).returncode == 0 and valid()
        if not complete:
            req = urllib.request.Request(url_list[0], headers={"User-Agent": "Mozilla/5.0", **hdrs})
            with urllib.request.urlopen(req, timeout=120) as response, staged.open("wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
                expected = response.headers.get("Content-Length")
            if expected is not None and staged.stat().st_size != int(expected):
                raise RuntimeError(f"Incomplete download for {dest_path.name}")
            if not is_valid_binary_archive(staged, min_bytes):
                raise RuntimeError(f"Downloaded file invalid, HTML error page, or below min_bytes={min_bytes}: {dest_path}")
            if not _verify_checksum(staged, checksum):
                raise RuntimeError(f"Checksum mismatch ({checksum}) for downloaded file: {dest_path}")
        if not checksum:
            staged_receipt = Path(scratch) / "transfer.sha256.txt"
            staged_receipt.write_text(_digest_file(staged, "sha256"), encoding="ascii")
        staged.replace(dest_path)
        if not checksum:
            staged_receipt.replace(receipt)
    return dest_path


def _lfs_batch_resolve(
    repo_id: str, objs: list[tuple[str, int]], hf_token: str = ""
) -> dict[str, tuple[str, dict[str, str]]]:
    actions: dict[str, tuple[str, dict[str, str]]] = {}
    uniq = list(dict.fromkeys(objs))
    hdrs = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json", "User-Agent": "git-lfs/3.4.0"}
    if hf_token:
        hdrs["Authorization"] = f"Bearer {hf_token}"
    url = f"https://huggingface.co/datasets/{repo_id}.git/info/lfs/objects/batch"
    for off in range(0, len(uniq), 100):
        body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": o, "size": s} for o, s in uniq[off : off + 100]]}).encode("utf8")
        with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=hdrs, method="POST"), timeout=30) as r:
            resp = json.loads(r.read())
        for obj in resp.get("objects", []):
            dl = obj.get("actions", {}).get("download", {})
            if dl.get("href"):
                actions[str(obj["oid"])] = (str(dl["href"]), {str(k): str(v) for k, v in dl.get("header", {}).items()})
    return actions


def _matches_hub_file(path: Path, size: int, digest: str, is_lfs: bool) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    if is_lfs:
        return _digest_file(path, "sha256") == digest
    # The Git object ID includes the blob type and byte count in the digest.
    h = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest() == digest


def _hf_auth_error(repo_id: str, tok: str, *, code: int = 401, gated: Any = None) -> RuntimeError:
    status = f"gated={gated!r}" if gated else f"HTTP {code}"
    hint = (
        f"Accept access terms at https://huggingface.co/datasets/{repo_id} and set HF_TOKEN (Colab Secret or env var)"
        if not tok
        else f"Verify HF_TOKEN is valid and you accepted access terms at https://huggingface.co/datasets/{repo_id}"
    )
    return RuntimeError(f"Hugging Face access denied for {repo_id!r} ({status}). {hint}, or stage a local .tar archive.")


def hf_lfs_batch_download(
    repo_id: str, revision: str, rel_paths: list[str] | None, dest_dir: Path, hf_token: str = ""
) -> None:
    """Download HF files at max CDN bandwidth via Git-LFS Batch API + aria2c -j 32."""
    tok = hf_token.strip() or os.environ.get("HF_TOKEN", "").strip()
    if rel_paths == []:
        return
    req_hdrs = {"User-Agent": "Mozilla/5.0"}
    if tok:
        req_hdrs["Authorization"] = f"Bearer {tok}"
    rev = urllib.parse.quote(revision, safe="")
    info_url = f"https://huggingface.co/api/datasets/{repo_id}/revision/{rev}?blobs=true"
    try:
        with urllib.request.urlopen(urllib.request.Request(info_url, headers=req_hdrs), timeout=60) as resp:
            info = json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise _hf_auth_error(repo_id, tok, code=exc.code) from exc
        raise
    meta = {s["rfilename"]: s for s in info["siblings"]}
    paths = sorted(meta if rel_paths is None else {rel.replace("\\", "/").lstrip("/") for rel in rel_paths})
    pinned = info["sha"]
    if len(revision) == 40 and pinned != revision:
        raise ValueError(f"Hub returned a different revision for {repo_id}")
    expected = {}
    destinations = {}
    lfs_requests = []
    need = []
    for rel in paths:
        record = meta[rel]
        lfs = record.get("lfs") or {}
        size = int(lfs["size"] if lfs else record["size"])
        digest = lfs["sha256"] if lfs else record["blobId"]
        expected[rel] = (size, digest, bool(lfs))
        destinations[rel] = _safe_target(dest_dir, rel)
        if not _matches_hub_file(destinations[rel], *expected[rel]):
            need.append(rel)
            if lfs:
                lfs_requests.append((digest, size))
    if not need:
        return
    if info.get("gated") and not tok:
        raise _hf_auth_error(repo_id, tok, gated=info.get("gated"))
    try:
        actions = _lfs_batch_resolve(repo_id, lfs_requests, hf_token=tok) if lfs_requests else {}
    except (urllib.error.URLError, TimeoutError):
        # Public resolve URLs can remain available when the LFS batch POST is unavailable.
        actions = {}
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest_dir) as staging:
        stage = Path(staging)
        requests = {}
        lines = []
        for i, rel in enumerate(need):
            _, digest, is_lfs = expected[rel]
            direct = f"https://huggingface.co/datasets/{repo_id}/resolve/{pinned}/{urllib.parse.quote(rel, safe='/')}"
            url, headers = actions.get(digest, (direct, req_hdrs))
            tmp = stage / str(i)
            requests[rel] = (tmp, url, headers)
            lines.extend([url, f"  dir={stage}", f"  out={i}"])
            lines.extend(f"  header={k}: {v}" for k, v in headers.items())
            if is_lfs:
                lines.append(f"  checksum=sha-256={digest}")
        if shutil.which("aria2c"):
            manifest = stage / "transfers.txt"
            manifest.write_text("\n".join(lines) + "\n", encoding="utf8")
            subprocess.run(["aria2c", f"--input-file={manifest}", "-j32", "-x8", "-s8", "-k1M",
                            "--check-integrity=true", "--max-tries=4", "--retry-wait=3",
                            "--file-allocation=none", "--auto-file-renaming=false", "--console-log-level=warn"], check=False)

        def publish(rel: str) -> None:
            tmp, url, headers = requests[rel]
            if not _matches_hub_file(tmp, *expected[rel]):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp, tmp.open("wb") as out:
                        shutil.copyfileobj(resp, out)
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        raise _hf_auth_error(repo_id, tok, code=exc.code, gated=info.get("gated")) from exc
                    raise
                if not _matches_hub_file(tmp, *expected[rel]):
                    raise ValueError(f"Pinned Hub content mismatch: {rel}")
            dst = destinations[rel]
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp.replace(dst)

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(publish, need))
