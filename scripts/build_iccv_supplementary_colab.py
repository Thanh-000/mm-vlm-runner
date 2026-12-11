"""Build standalone Colab Web notebook for Level-3 Full-Matrix ICCV evaluation (5 Datasets x 4 Backbones x 4 Protocols x 5 Seeds + MNAR Sweep)."""

from __future__ import annotations

import ast
import json
import textwrap
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NB_ALL = ROOT / "colab" / "ICCV_Supplementary_3Piece_ColabWeb.ipynb"
OUT_NB_PART_A = ROOT / "colab" / "ICCV_FullMatrix_PartA_ColabWeb.ipynb"
OUT_NB_PART_B = ROOT / "colab" / "ICCV_FullMatrix_PartB_ColabWeb.ipynb"
OUT_NB_V5_ALL = ROOT / "colab" / "ICCV_FullMatrix_V5_All_ColabWeb.ipynb"
OUT_NB_V5_PART_A = ROOT / "colab" / "ICCV_FullMatrix_V5_PartA_ColabWeb.ipynb"
OUT_NB_V5_PART_B = ROOT / "colab" / "ICCV_FullMatrix_V5_PartB_ColabWeb.ipynb"
DEFAULT_GIT_URL = "https://github.com/Thanh-000/mm-vlm-runner.git"


def _cell(src: str, kind: str = "code", cid: str = "") -> dict:
    clean = textwrap.dedent(src).lstrip("\n")
    if kind == "markdown":
        return {"id": cid, "cell_type": "markdown", "metadata": {}, "source": clean.splitlines(keepends=True)}
    return {"id": cid, "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": clean.splitlines(keepends=True)}


def _build_notebook(
    out_nb: Path,
    *,
    part_tag: str,
    default_seeds: str,
    default_sweep: bool,
    default_shard: str,
    subtitle: str,
    default_branch: str = "main",
    default_recipe: str = "v4",
    default_rebq: bool = False,
    default_save_gdrive: bool = True,
    default_chain_part_a: bool = False,
) -> None:
    ver_label = "v5 + Author Parity + Native RebQ" if default_recipe == "v5" else "v4"
    chain_note = (
        "\n            - **Auto-Chain Tail & Unified 530-Cell Merge:** When `AUTO_CHAIN_PART_A_TAIL = True`, Cell 5 automatically switches to `PART_A` (`1/2`) right after `PART_B` finishes (reusing `/dev/shm` datasets), finishes any remaining `PART_A` protocols, and merges both into `ICCV_FULL_MATRIX_V5_MERGED_530_RESULTS.zip` on Google Drive."
        if default_chain_part_a
        else ""
    )
    cells = [
        _cell(
            f"""
            # ICCV Level-3 Full-Matrix Suite ({ver_label}) — `{part_tag}` ({subtitle})

            Runs a balanced, collision-free shard of the complete **`5 Datasets × (4 Dual-Encoder Backbones + optional Native PromptedVilt RebQ) × 4 Protocols × Seeds` + `MNAR Sweep`** matrix inside `[VRAM-QUEUE]`:
            - **5 Datasets:** `CrisisMMD` (18k), `DMD` (5.8k), `DisasterM3` (2.3k), `IncidentsVQA` (368), and out-of-domain **`ScienceQA-MM8`** (~10.3k, auto-fetched via `aria2c`).
            - **Backbones & Author Parity:** `CLIP ViT-B/32`, `CLIP ViT-B/16`, `CLIP ViT-L/14` (428M), `SigLIP ViT-B/16` (+ v5 verbatim `ranpac`, `fecam`, `mg_clip_verbatim`, `opcm_val_a`, `dc_lora_strict`, `joint_oracle_lmnar` and native **`PromptedVilt` `RebQ`** when `RECIPE_MODE="v5"`, `RUN_REBQ_VILT=True`).
            - **Anti-Disconnect & Zero-Data-Loss:** Upfront Cell-2 Google Drive mount & write-test (`SAVE_CHECKPOINT_TO_GDRIVE = {default_save_gdrive!r}`, fail-fast if unmounted, separate `MNARM_ICCV_v5_Ckpt` folder synced every 180s + per group), quiet 60s WebSocket heartbeat (`QUIET_CONSOLE_HEARTBEAT = True`), `CLIP-L/14` mutex + `RebQ` heavy cap (`<=2`) + bit-exact `ViltImageProcessor` tensor cache, and 16-thread `[PREWARM-HASH]` (`MAX_PARALLEL_JOBS = 5` — auto-uses `5` slots on G4 96GB/176GB RAM, `3` on 96GB/<120GB RAM, and `2` on A100 80GB).{chain_note}
            - **Shard Configuration:** `PART_TAG = {part_tag!r}` | `RECIPE_MODE = {default_recipe!r}` | `RUN_REBQ_VILT = {default_rebq!r}` | `SEEDS = {default_seeds!r}` | `SHARD_SPLIT = {default_shard!r}` | `RUN_MNAR_SWEEP = {default_sweep!r}`.
            """,
            kind="markdown",
            cid="supp-cell-0",
        ),
        _cell(
            f"""
            #@title Level-3 Full-Matrix Configuration ({part_tag} | {default_recipe.upper()}) {{ display-mode: "form" }}
            REPO_GIT_URL = {DEFAULT_GIT_URL!r}  # @param {{type:"string"}}
            REPO_BRANCH = {default_branch!r}  # @param {{type:"string"}}
            RECIPE_MODE = {default_recipe!r}  # @param ["v5", "v4"]
            PART_TAG = {part_tag!r}  # @param {{type:"string"}}
            CONFIRM_FREEZE_TEST = False  # @param {{type:"boolean"}}
            TEXT_SOURCE_MODE = "annotated_report"  # @param ["annotated_report", "pre_annotation_only"]
            SEEDS = {default_seeds!r}  # @param {{type:"string"}}
            CLASS_ORDER_MODE = "coupled"  # @param ["coupled", "fixed_11"]
            FIXED_ORDER_CORE_ONLY = False  # @param {{type:"boolean"}}
            SHARD_SPLIT = {default_shard!r}  # @param {{type:"string"}}
            AUTO_CHAIN_PART_A_TAIL = {default_chain_part_a!r}  # @param {{type:"boolean"}}
            RUN_CRISISMMD = True  # @param {{type:"boolean"}}
            RUN_DMD = True  # @param {{type:"boolean"}}
            RUN_DISASTER_M3 = True  # @param {{type:"boolean"}}
            RUN_INCIDENTS_VQA = True  # @param {{type:"boolean"}}
            RUN_SCIENCEQA_OOD = True  # @param {{type:"boolean"}}
            RUN_CLIP_B32 = True  # @param {{type:"boolean"}}
            RUN_CLIP_B16 = True  # @param {{type:"boolean"}}
            RUN_CLIP_L14 = True  # @param {{type:"boolean"}}
            RUN_SIGLIP_B16 = True  # @param {{type:"boolean"}}
            RUN_REBQ_VILT = {default_rebq!r}  # @param {{type:"boolean"}}
            RUN_MNAR_SWEEP = {default_sweep!r}  # @param {{type:"boolean"}}
            SWEEP_RATES = "0.0,0.25,0.50,0.75,0.90,1.0"  # @param {{type:"string"}}
            PARALLEL_WORKERS = True  # @param {{type:"boolean"}}
            MAX_PARALLEL_JOBS = 5  # @param {{type:"integer"}}
            QUIET_CONSOLE_HEARTBEAT = True  # @param {{type:"boolean"}}
            MAX_GROUPS_PER_RUN = 0  # @param {{type:"integer"}}
            RESUME_COMPLETED = True  # @param {{type:"boolean"}}
            SAVE_CHECKPOINT_TO_GDRIVE = {default_save_gdrive!r}  # @param {{type:"boolean"}}
            GDRIVE_CKPT_DIR = "MNARM_ICCV_v5_Ckpt"  # @param {{type:"string"}}
            CRISISMMA_TAR_URL = "https://drive.google.com/uc?id=1wOJzIezlrH-o2LmWHtcxv8KdAKL6a7K6&export=download"  # @param {{type:"string"}}
            DMD_ARCHIVE_URL = "https://drive.google.com/uc?id=1_1Bn0dHKqZ7sk4r2mVcShoQlvgZXcPL0&export=download"  # @param {{type:"string"}}
            INCIDENTS_VQA_ARCHIVE_URL = "https://drive.google.com/uc?id=1WUMyBQ68cMkhW3ONCzvPl2W1KpV1QPO5&export=download"  # @param {{type:"string"}}
            DISASTER_M3_ARCHIVE_URL = "https://drive.google.com/uc?id=1oknnyMNKCXXK3tTrVVD4M7XAx3VzLmiO&export=download"  # @param {{type:"string"}}
            AUTO_DOWNLOAD = True  # @param {{type:"boolean"}}
            """,
            cid="supp-cell-1",
        ),
        _cell(
            """
            import concurrent.futures, importlib, os, shutil, site, subprocess, sys
            from pathlib import Path
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Enable GPU runtime in Colab before executing ICCV Level-3 Full-Matrix Suite.")

            WS = Path("/content/mnarm_ws")
            CODE_DIR = WS / "repo"
            shm_free_gb = (shutil.disk_usage("/dev/shm").free / 1e9) if Path("/dev/shm").exists() else 0.0
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            DATA_ROOT = Path("/dev/shm/mnarm_data") if shm_free_gb >= 16.0 else (WS / "data")
            IMG_DIR = Path("/dev/shm/crisismmd_v2") if (Path("/dev/shm/crisismmd_v2").is_dir() and any(Path("/dev/shm/crisismmd_v2").rglob("*.jpg"))) else (DATA_ROOT / "crisismmd_v2")
            for d in (WS, DATA_ROOT, IMG_DIR):
                d.mkdir(parents=True, exist_ok=True)
            print(f"[ENV] GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB SHM_FREE={shm_free_gb:.1f}GB DATA_ROOT={DATA_ROOT}", flush=True)

            if bool(globals().get("SAVE_CHECKPOINT_TO_GDRIVE", True)):
                try:
                    from google.colab import drive as _early_drive
                except ImportError:
                    _early_drive = None
                if _early_drive is not None:
                    if not Path("/content/drive/MyDrive").is_dir():
                        print("[DRIVE] Mounting Google Drive now -- please approve the OAuth popup...", flush=True)
                        try:
                            _early_drive.mount("/content/drive", force_remount=False)
                        except Exception:
                            try:
                                _early_drive.mount("/content/drive", force_remount=True)
                            except Exception as _exc_m2:
                                raise RuntimeError(
                                    f"Google Drive mount failed ({_exc_m2}). "
                                    "Click 'Sao chep vao Drive' (Copy to Drive) at the top bar or click the Mount Drive icon in the left Files panel while connected, approve OAuth, then re-run (or set SAVE_CHECKPOINT_TO_GDRIVE=False)."
                                ) from _exc_m2
                    if not Path("/content/drive/MyDrive").is_dir():
                        raise RuntimeError("Google Drive /content/drive/MyDrive not found after mount. Click 'Sao chep vao Drive' and click Mount Drive in the left Files panel first.")
                    _gd_sub = str(globals().get("GDRIVE_CKPT_DIR", "MNARM_ICCV_v5_Ckpt")).strip() or "MNARM_ICCV_v5_Ckpt"
                    _gd_dir = Path("/content/drive/MyDrive") / _gd_sub
                    _gd_dir.mkdir(parents=True, exist_ok=True)
                    _probe_f = _gd_dir / f"DRIVE_MOUNT_VERIFIED_{str(PART_TAG).strip().upper().replace(' ', '_')}.txt"
                    _probe_f.write_text("verified\\n", encoding="utf8")
                    print(f"[DRIVE VERIFIED] Write-tested OK -> {_probe_f} (100% safe for overnight background execution!)", flush=True)

            git_url = str(REPO_GIT_URL).strip()
            git_branch = str(REPO_BRANCH).strip() or "main"
            gh_tok = os.environ.get("GH_TOKEN", "").strip()
            if not gh_tok:
                try:
                    from google.colab import userdata as colab_userdata
                    gh_tok = (colab_userdata.get("GH_TOKEN") or "").strip()
                except Exception:
                    gh_tok = ""
            clone_url = git_url.replace("https://", f"https://{gh_tok}@", 1) if (gh_tok and git_url.startswith("https://")) else git_url

            def _run_git_safe(args_list):
                res_g = subprocess.run(args_list, capture_output=True, text=True)
                if res_g.returncode != 0:
                    err_txt = (res_g.stderr or res_g.stdout or "").strip()
                    if gh_tok:
                        err_txt = err_txt.replace(gh_tok, "***")
                    raise RuntimeError(f"git command failed (exit={res_g.returncode}): {err_txt}")

            if (CODE_DIR / ".git").is_dir():
                _run_git_safe(["git", "-C", str(CODE_DIR), "fetch", "--depth", "1", clone_url, git_branch])
                _run_git_safe(["git", "-C", str(CODE_DIR), "reset", "--hard", "FETCH_HEAD"])
                _run_git_safe(["git", "-C", str(CODE_DIR), "remote", "set-url", "origin", git_url])
            else:
                if CODE_DIR.exists():
                    shutil.rmtree(CODE_DIR)
                _run_git_safe(["git", "clone", "--depth", "1", "--branch", git_branch, clone_url, str(CODE_DIR)])
                _run_git_safe(["git", "-C", str(CODE_DIR), "remote", "set-url", "origin", git_url])

            def _pip_deps():
                need_pip = False
                try:
                    import datasets, gdown, hf_transfer, matplotlib, pyarrow, pytest, sentencepiece, transformers, yaml  # noqa: F401
                    if getattr(transformers, "__version__", "") != "4.57.6" or getattr(datasets, "__version__", "") != "3.2.0":
                        need_pip = True
                except Exception:
                    need_pip = True
                if need_pip:
                    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "sentencepiece==0.2.2", "datasets==3.2.0", "pyarrow", "PyYAML", "scipy", "pillow", "matplotlib>=3.8.0", "huggingface_hub", "hf_transfer", "pytest", "wheel", "gdown"], check=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(CODE_DIR)], check=True)

            def _apt_deps():
                need_bins = [b for b in ("aria2c", "pigz", "unzip") if shutil.which(b) is None]
                if need_bins and shutil.which("apt-get"):
                    subprocess.run(["apt-get", "-qq", "update"], check=False)
                    subprocess.run(["apt-get", "-qq", "install", "-y", "aria2", "pigz", "unzip"], check=False)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1, f2 = pool.submit(_pip_deps), pool.submit(_apt_deps)
                f1.result(); f2.result()

            site.addsitedir(str(CODE_DIR / "src"))
            importlib.invalidate_caches()
            from sentencepiece import sentencepiece_model_pb2 as _sp_pb2_chk  # fail fast if protobuf/sentencepiece mismatch
            del _sp_pb2_chk
            pt_res = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(CODE_DIR), text=True, capture_output=True)
            print(pt_res.stdout, end="", flush=True)
            if pt_res.returncode != 0:
                if pt_res.stderr:
                    print(pt_res.stderr, flush=True)
                raise RuntimeError(f"pytest failed (exit={pt_res.returncode})")
            """,
            cid="supp-cell-2",
        ),
        _cell(
            """
            import concurrent.futures, html, json, os, re, shutil, site, subprocess, sys, tarfile, urllib.parse
            from pathlib import Path
            import requests
            try:
                from google.colab import drive as colab_drive
            except ImportError:
                colab_drive = None

            WS = Path("/content/mnarm_ws")
            CODE_DIR = WS / "repo"
            shm_free_gb = (shutil.disk_usage("/dev/shm").free / 1e9) if Path("/dev/shm").exists() else 0.0
            DATA_ROOT = Path("/dev/shm/mnarm_data") if shm_free_gb >= 16.0 else (WS / "data")
            IMG_DIR = Path("/dev/shm/crisismmd_v2") if (Path("/dev/shm/crisismmd_v2").is_dir() and any(Path("/dev/shm/crisismmd_v2").rglob("*.jpg"))) else (DATA_ROOT / "crisismmd_v2")
            site.addsitedir(str(CODE_DIR / "src"))
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            from mnarm.data import (
                aria2_download_file,
                audit_scienceqa_mm8_inventory,
                extract_archive_safe,
                hf_lfs_batch_download,
                is_disaster_m3_cache_complete,
                is_dmd_cache_complete,
                is_incidents_vqa_cache_complete,
                is_valid_binary_archive,
                load_benchmark_contracts,
                prepare_disaster_m3,
                prepare_dmd,
                prepare_incidents_vqa,
                prepare_scienceqa_mm8,
            )

            hf_tok = os.environ.get("HF_TOKEN", "").strip()
            if not hf_tok:
                try:
                    from google.colab import userdata as colab_userdata
                    hf_tok = (colab_userdata.get("HF_TOKEN") or "").strip()
                    if hf_tok:
                        os.environ["HF_TOKEN"] = hf_tok
                except Exception:
                    hf_tok = ""
            if not hf_tok:
                os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

            def _prewarm_hf() -> None:
                try:
                    from huggingface_hub import snapshot_download
                    sk = ["*.msgpack", "*.h5", "*.ot", "tf_model*"]
                    if RUN_CLIP_B32:
                        snapshot_download("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", ignore_patterns=sk)
                    if RUN_CLIP_B16:
                        snapshot_download("openai/clip-vit-base-patch16", revision="57c216476eefef5ab752ec549e440a49ae4ae5f3", ignore_patterns=sk)
                    if RUN_CLIP_L14:
                        snapshot_download("openai/clip-vit-large-patch14", revision="32bd64288804d66eefd0ccbe215aa642df71cc41", ignore_patterns=sk)
                    if RUN_SIGLIP_B16:
                        snapshot_download("google/siglip-base-patch16-224", revision="7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed", ignore_patterns=sk)
                    if bool(globals().get("RUN_REBQ_VILT", True)):
                        snapshot_download("dandelin/vilt-b32-mlm", ignore_patterns=sk)
                except Exception as exc_hf:
                    print(f"[WARN] HF snapshot pre-warm skipped: {exc_hf}", flush=True)

            hf_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            hf_fut = hf_pool.submit(_prewarm_hf)

            def _resolve_drive(u: str) -> tuple[str, str]:
                u = u.strip()
                host = urllib.parse.urlparse(u).netloc.lower()
                if "drive" not in host or not host.endswith("google.com"):
                    return u, ""
                uc_host = "drive." + "usercontent.google.com"
                m = re.search(r"/file/d/([A-Za-z0-9_-]+)", u)
                fid = m.group(1) if m else urllib.parse.parse_qs(urllib.parse.urlparse(u).query).get("id", [""])[0]
                if not fid:
                    return u, ""
                sess = requests.Session(); sess.headers["User-Agent"] = "Mozilla/5.0"
                probe = f"https://{uc_host}/download?id={fid}&export=download&confirm=t"
                with sess.get(probe, stream=True, timeout=30, allow_redirects=True) as r:
                    ck = "; ".join(f"{k}={v}" for k, v in sess.cookies.get_dict().items())
                    if "text/html" not in (r.headers.get("Content-Type") or "").lower():
                        return r.url, ck
                    body = r.text
                ins = {}
                for tag in re.findall(r"<input[^>]+>", body, flags=re.I):
                    mn = re.search(r'name=["\\\']([^"\\\']+)["\\\']', tag, flags=re.I)
                    mv = re.search(r'value=["\\\']([^"\\\']*)["\\\']', tag, flags=re.I)
                    if mn and mv:
                        ins[mn.group(1)] = html.unescape(mv.group(1))
                return (f"https://{uc_host}/download?" + urllib.parse.urlencode(ins), ck) if ins else (probe, ck)

            def _dl_arc(u: str, dst: Path, min_b: int = 1_000_000) -> Path:
                dst.unlink(missing_ok=True)
                host_u = urllib.parse.urlparse(u.strip()).netloc.lower()
                is_drive = "drive" in host_u and host_u.endswith("google.com")
                du, ck = _resolve_drive(u)
                try:
                    return aria2_download_file(du, dst, headers=({"Cookie": ck} if ck else None), min_bytes=min_b, max_conn=16)
                except Exception:
                    dst.unlink(missing_ok=True)
                    if not is_drive:
                        raise
                    subprocess.run([sys.executable, "-m", "gdown", "--fuzzy", u, "-O", str(dst)], check=True)
                    if not is_valid_binary_archive(dst, min_b):
                        dst.unlink(missing_ok=True)
                        raise RuntimeError(f"gdown returned invalid or truncated archive for {dst.name}")
                    return dst

            if SAVE_CHECKPOINT_TO_GDRIVE and colab_drive is not None and not Path("/content/drive/MyDrive").is_dir():
                try:
                    colab_drive.mount("/content/drive")
                except Exception as exc_dm:
                    print(f"[WARN] Early Drive mount skipped: {exc_dm}", flush=True)

            def _find_local_arc(names: tuple[str, ...], min_b: int) -> Path | None:
                roots = [Path("/content")]
                mydrive = Path("/content/drive/MyDrive")
                if mydrive.is_dir():
                    roots.extend([mydrive / "mnarm_iccv_datasets", mydrive])
                for root in roots:
                    for nm in names:
                        p = root / nm
                        if is_valid_binary_archive(p, min_b):
                            return p
                return None

            def _prep_ds(stem: str, url_v: str, prep_fn, chk_fn) -> Path:
                d = DATA_ROOT / stem
                if chk_fn(d):
                    return d
                names = (f"{stem}.tar", f"{stem}.tar.gz", f"{stem}.zip")
                arc = _find_local_arc(names, 1_000_000)
                if arc is None and url_v.strip():
                    try:
                        arc = _dl_arc(url_v.strip(), Path(f"/content/{stem}_dl.tar"))
                    except Exception as exc_d:
                        print(f"[WARN] {stem} Drive download failed ({exc_d}); falling back to direct mirror.", flush=True)
                        arc = None
                try:
                    out_d = prep_fn(d, archive_path=arc)
                except Exception as exc_p:
                    if arc is None and colab_drive is not None and not Path("/content/drive/MyDrive").is_dir():
                        print(f"[INFO] {stem} mirror failed ({exc_p}); mounting Google Drive to check staged {stem}.tar ...", flush=True)
                        try:
                            colab_drive.mount("/content/drive")
                            arc = _find_local_arc(names, 1_000_000)
                        except Exception as exc_dm:
                            print(f"[WARN] Drive mount fallback failed: {exc_dm}", flush=True)
                            arc = None
                        if arc is not None:
                            print(f"[DRIVE] Using staged archive: {arc}", flush=True)
                            out_d = prep_fn(d, archive_path=arc)
                        else:
                            raise
                    else:
                        raise
                if arc is not None and arc.parent == Path("/content"):
                    arc.unlink(missing_ok=True)
                return out_d

            DATASET_PATHS = {}
            if RUN_CRISISMMD:
                SEQ_DIR = WS / "crisismmd_seq_inputs"; SEQ_DIR.mkdir(parents=True, exist_ok=True)
                with tarfile.open(CODE_DIR / "assets" / "crisismmd_contracts_json.tar.xz", mode="r:xz") as tf:
                    tf.extractall(SEQ_DIR, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
                if (IMG_DIR / "CrisisMMD_v2.0" / "data_image").is_dir():
                    IMG_DIR = IMG_DIR / "CrisisMMD_v2.0"
                manifest = json.loads((SEQ_DIR / "manifest.json").read_bytes())
                active_sp = ("train", "dev", "test") if CONFIRM_FREEZE_TEST else ("train", "dev")
                req_set = {r["image"] for sp in active_sp for r in manifest["rows"][sp]}
                has_sp = (SEQ_DIR / "splits.zip").is_file() or (IMG_DIR / "crisismmd_datasplit_all.zip").is_file() or (IMG_DIR.parent / "CrisisMMD_v2.0" / "crisismmd_datasplit_all.zip").is_file()
                if (not has_sp) or any(not (IMG_DIR / p).is_file() for p in req_set):
                    arc = _find_local_arc(("crisismmd_v2.tar", "CrisisMMD_v2.0.tar.gz", "CrisisMMD_v2.0.zip"), 100_000_000)
                    if arc is None and str(CRISISMMA_TAR_URL).strip():
                        try:
                            arc = _dl_arc(str(CRISISMMA_TAR_URL), Path("/content/crisismmd_archive.dl"), min_b=100_000_000)
                        except Exception as exc_cm:
                            print(f"[WARN] CrisisMMD Drive link failed ({exc_cm}); trying QCRI/HF mirror.", flush=True)
                    if arc is None and shutil.which("aria2c"):
                        dl_q = Path("/content/crisismmd_qcri.tar.gz")
                        try:
                            arc = aria2_download_file("https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz", dl_q, min_bytes=100_000_000)
                        except Exception as exc_qcri:
                            print(f"[WARN] QCRI archive unavailable ({exc_qcri}); using pinned HF assets.", flush=True)
                    if arc is not None:
                        extract_archive_safe(arc, IMG_DIR)
                        if arc.parent == Path("/content"):
                            arc.unlink(missing_ok=True)
                        if (IMG_DIR / "CrisisMMD_v2.0" / "data_image").is_dir():
                            IMG_DIR = IMG_DIR / "CrisisMMD_v2.0"
                if not (SEQ_DIR / "splits.zip").is_file():
                    sp_src = next((p for p in (IMG_DIR / "crisismmd_datasplit_all.zip", IMG_DIR.parent / "crisismmd_datasplit_all.zip", IMG_DIR.parent / "CrisisMMD_v2.0" / "crisismmd_datasplit_all.zip", Path("/content/crisismmd_datasplit_all.zip")) if p.is_file()), None)
                    if sp_src is not None:
                        shutil.copy2(sp_src, SEQ_DIR / "splits.zip")
                if not (SEQ_DIR / "splits.zip").is_file():
                    raise RuntimeError("Missing CrisisMMD splits.zip (Drive/QCRI archives unavailable or missing crisismmd_datasplit_all.zip). Upload crisismmd_datasplit_all.zip to /content/ or set a valid CRISISMMA_TAR_URL.")
                from mnarm.core.io import sha256_file
                for name, digest in json.loads((SEQ_DIR / "CONTRACT_SHA256.json").read_bytes()).items():
                    if sha256_file(SEQ_DIR / name) != digest:
                        raise ValueError(f"CrisisMMD contract verification failed for {name}")
                req_imgs = sorted(p for p in req_set if not (IMG_DIR / p).is_file())
                if req_imgs:
                    hf_lfs_batch_download("QCRI/CrisisMMD", "10a5626ba112ab9c50369c473a2062bcf205d708", req_imgs, IMG_DIR, hf_token=hf_tok)
                DATASET_PATHS["crisismmd"] = (SEQ_DIR, IMG_DIR)
                print("[READY] crisismmd:", IMG_DIR, flush=True)
            if RUN_DMD or RUN_MNAR_SWEEP:
                from functools import partial
                dmd_d = _prep_ds("dmd", str(DMD_ARCHIVE_URL), partial(prepare_dmd, require_uci_listing=True), partial(is_dmd_cache_complete, require_uci_listing=True))
                DATASET_PATHS["dmd"] = (dmd_d, dmd_d)
                print("[READY] dmd:", dmd_d, flush=True)
            if RUN_INCIDENTS_VQA:
                inc_d = _prep_ds("incidents_vqa", str(INCIDENTS_VQA_ARCHIVE_URL), prepare_incidents_vqa, is_incidents_vqa_cache_complete)
                DATASET_PATHS["incidents_vqa"] = (inc_d, inc_d)
                print("[READY] incidents_vqa:", inc_d, flush=True)
            if RUN_DISASTER_M3:
                m3_d = _prep_ds("disaster_m3", str(DISASTER_M3_ARCHIVE_URL), prepare_disaster_m3, is_disaster_m3_cache_complete)
                DATASET_PATHS["disaster_m3"] = (m3_d, m3_d)
                print("[READY] disaster_m3:", m3_d, flush=True)
            if RUN_SCIENCEQA_OOD:
                sqa_d = prepare_scienceqa_mm8(DATA_ROOT / "scienceqa_mm8")
                _, sqa_inv = audit_scienceqa_mm8_inventory(sqa_d, strict=True)
                DATASET_PATHS["scienceqa_mm8"] = (sqa_d, sqa_d)
                print("[READY] scienceqa_mm8:", sqa_d, sqa_inv["valid_rows"], flush=True)

            hf_fut.result(); hf_pool.shutdown(wait=True)
            eff_txt_mode = str(globals().get("TEXT_SOURCE_MODE", "annotated_report")).strip() or "annotated_report"
            for ds_name, (sp, ip) in DATASET_PATHS.items():
                chk = load_benchmark_contracts(ds_name, sp, ip, "P4", allow_test=bool(CONFIRM_FREEZE_TEST), seed=11, text_source_mode=eff_txt_mode)
                n_tr = sum(len(s["fit"]) for s in chk["stages"]) + len(chk["stages"][-1]["calibration_latest_views"])
                print(f"[VERIFIED] {ds_name}: train+cal={n_tr} dev={len(chk['dev'])} test={len(chk['test']) if chk.get('test') else 0}", flush=True)
            """,
            cid="supp-cell-3",
        ),
    ]
    cell4_src = """
            import concurrent.futures, json, os, shutil, subprocess, sys, threading, time, zipfile
            from collections import deque
            from pathlib import Path
            import torch
            from IPython.display import Image as IPyImage, Markdown, display
            try:
                from google.colab import drive as colab_drive, files as colab_files
            except ImportError:
                colab_drive, colab_files = None, None

            is_v5_mode = str(globals().get("RECIPE_MODE", "v5")).strip().lower() == "v5"
            ver_tag = "V5" if is_v5_mode else "V4"
            part_tag_norm = (str(PART_TAG).strip().upper() or "ALL").replace(" ", "_")
            SUPP_OUT = WS / f"outputs_iccv_{ver_tag.lower()}_{part_tag_norm.lower()}"
            SUPP_OUT.mkdir(parents=True, exist_ok=True)
            REBQ_HOOK_DIR = WS / "rebq_fast_hook"
            REBQ_HOOK_DIR.mkdir(parents=True, exist_ok=True)
            (REBQ_HOOK_DIR / "sitecustomize.py").write_text(
                "try:\\n"
                "    import collections, weakref, numpy as np, torch\\n"
                "    from PIL import Image\\n"
                "    from transformers import BatchFeature, ViltImageProcessor\\n"
                "    from transformers.image_utils import ChannelDimension\\n"
                "    _orig_vilt_pre = ViltImageProcessor.preprocess\\n"
                "    if not getattr(_orig_vilt_pre, '_mnarm_cached', False):\\n"
                "        _U8_CACHE = collections.OrderedDict()\\n"
                "        _LUT_CACHE = {}\\n"
                "        def _fast_vilt_preprocess(self, images, do_resize=None, size=None, size_divisor=None, resample=None, do_rescale=None, rescale_factor=None, do_normalize=None, image_mean=None, image_std=None, do_pad=None, return_tensors=None, data_format=ChannelDimension.FIRST, input_data_format=None, **kwargs):\\n"
                "            imgs = [images] if isinstance(images, Image.Image) else (list(images) if isinstance(images, (list, tuple)) else None)\\n"
                "            if (\\n"
                "                imgs and str(return_tensors) == 'pt' and data_format == ChannelDimension.FIRST and input_data_format is None and not kwargs\\n"
                "                and all(x is None for x in (do_resize, size, size_divisor, resample, do_rescale, rescale_factor, do_normalize, image_mean, image_std, do_pad))\\n"
                "                and self.do_resize and self.do_rescale and self.do_normalize and self.do_pad\\n"
                "                and all(isinstance(im, Image.Image) and im.mode == 'RGB' for im in imgs)\\n"
                "            ):\\n"
                "                cfg_k = (round(float(self.rescale_factor), 12), tuple(self.image_mean) if isinstance(self.image_mean, (list, tuple)) else float(self.image_mean), tuple(self.image_std) if isinstance(self.image_std, (list, tuple)) else float(self.image_std), int(self.size.get('shortest_edge', 384)), int(self.size_divisor), int(self.resample))\\n"
                "                lut3 = _LUT_CACHE.get(cfg_k)\\n"
                "                if lut3 is None:\\n"
                "                    ramp = np.repeat(np.arange(256, dtype=np.uint8).reshape(1, 256, 1), 3, axis=2)\\n"
                "                    lnp = self.normalize(self.rescale(ramp, scale=self.rescale_factor, input_data_format=ChannelDimension.LAST), mean=self.image_mean, std=self.image_std, input_data_format=ChannelDimension.LAST)\\n"
                "                    lut3 = torch.from_numpy(lnp[0].T).contiguous()\\n"
                "                    _LUT_CACHE[cfg_k] = lut3\\n"
                "                items, max_h, max_w = [], 0, 0\\n"
                "                for im in imgs:\\n"
                "                    ik = (id(im), cfg_k)\\n"
                "                    ent = _U8_CACHE.get(ik)\\n"
                "                    if ent is not None and ent[0]() is im:\\n"
                "                        u8 = ent[1]\\n"
                "                        _U8_CACHE.move_to_end(ik)\\n"
                "                    else:\\n"
                "                        rsz = self.resize(image=np.asarray(im), size=self.size, size_divisor=self.size_divisor, resample=self.resample, input_data_format=ChannelDimension.LAST)\\n"
                "                        u8 = torch.from_numpy(rsz).permute(2, 0, 1).contiguous()\\n"
                "                        _U8_CACHE[ik] = (weakref.ref(im), u8)\\n"
                "                        if len(_U8_CACHE) > 16000:\\n"
                "                            _U8_CACHE.popitem(last=False)\\n"
                "                    items.append(u8)\\n"
                "                    _, h, w = u8.shape\\n"
                "                    if h > max_h: max_h = h\\n"
                "                    if w > max_w: max_w = w\\n"
                "                b = len(items)\\n"
                "                pv = torch.zeros((b, 3, max_h, max_w), dtype=torch.float32)\\n"
                "                pm = torch.zeros((b, max_h, max_w), dtype=torch.int64)\\n"
                "                for idx, u8 in enumerate(items):\\n"
                "                    _, h, w = u8.shape\\n"
                "                    pv[idx, :, :h, :w] = lut3.gather(1, u8.long().reshape(3, -1)).reshape(3, h, w)\\n"
                "                    pm[idx, :h, :w] = 1\\n"
                "                return BatchFeature(data={'pixel_values': pv, 'pixel_mask': pm})\\n"
                "            return _orig_vilt_pre(self, images, do_resize=do_resize, size=size, size_divisor=size_divisor, resample=resample, do_rescale=do_rescale, rescale_factor=rescale_factor, do_normalize=do_normalize, image_mean=image_mean, image_std=image_std, do_pad=do_pad, return_tensors=return_tensors, data_format=data_format, input_data_format=input_data_format, **kwargs)\\n"
                "        _fast_vilt_preprocess._mnarm_cached = True\\n"
                "        ViltImageProcessor.preprocess = _fast_vilt_preprocess\\n"
                "except Exception:\\n"
                "    pass\\n",
                encoding="utf8",
            )
            run_env = {
                **os.environ, "USE_TF": "0", "USE_JAX": "0", "TF_CPP_MIN_LOG_LEVEL": "3",
                "TOKENIZERS_PARALLELISM": "false", "MNARM_TURBO_KERNELS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1" if not os.environ.get("HF_TOKEN") else "0"),
                "PYTHONPATH": str(CODE_DIR / "src") + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
            }
            print_lock = threading.Lock()
            proc_lock = threading.Lock()
            ckpt_lock = threading.RLock()
            active_procs = set()
            active_tags_map = {}
            from mnarm.core import _git_metadata, compute_code_tree_sha256, current_hardware_signature, load_yaml
            from mnarm.data import load_benchmark_contracts
            from mnarm.runners.iccv_rebq_baseline import is_rebq_protocol_valid
            from mnarm.runners.iccv_resume import fast_lock_matches
            from mnarm.runners.iccv_same_bank import _is_v21_valid
            from mnarm.runners.iccv_supplementary import write_supplementary_suite
            from mnarm.runners.provenance_audit import restore_checkpoint_zips_safe
            _LIVE_COMMIT_BOX = []
            _LIVE_CODE_SHA = compute_code_tree_sha256(CODE_DIR)
            _LIVE_TURBO = run_env.get("MNARM_TURBO_KERNELS", "0") == "1"

            seeds = [int(x.strip()) for x in str(SEEDS).split(",") if x.strip()]
            CKPT_ZIP = Path(f"/content/ICCV_FULL_MATRIX_{ver_tag}_{part_tag_norm}_CHECKPOINT.zip")
            LEGACY_CKPT = Path(f"/content/ICCV_FULL_MATRIX_{part_tag_norm}_CHECKPOINT.zip")
            DRIVE_CKPT = None
            DRIVE_RES = None
            if SAVE_CHECKPOINT_TO_GDRIVE and colab_drive is not None:
                try:
                    if not Path("/content/drive/MyDrive").is_dir():
                        colab_drive.mount("/content/drive", force_remount=False)
                except Exception as exc_dm:
                    raise RuntimeError(
                        f"SAVE_CHECKPOINT_TO_GDRIVE=True but Google Drive mount failed ({exc_dm}). "
                        "Refusing to run into ephemeral /content/! Click 'Sao chep vao Drive' and mount Google Drive in Cell 2 (or left Files panel) first, or explicitly set SAVE_CHECKPOINT_TO_GDRIVE=False."
                    ) from exc_dm
                if not Path("/content/drive/MyDrive").is_dir():
                    raise RuntimeError("SAVE_CHECKPOINT_TO_GDRIVE=True but /content/drive/MyDrive is missing. Mount Google Drive first or set SAVE_CHECKPOINT_TO_GDRIVE=False.")
                gd_sub = str(globals().get("GDRIVE_CKPT_DIR", "MNARM_ICCV_v5_Ckpt")).strip() or "MNARM_ICCV_v5_Ckpt"
                gd_dir = Path("/content/drive/MyDrive") / gd_sub
                gd_dir.mkdir(parents=True, exist_ok=True)
                DRIVE_CKPT = gd_dir / CKPT_ZIP.name
                DRIVE_RES = gd_dir / f"ICCV_FULL_MATRIX_{ver_tag}_{part_tag_norm}_RESULTS.zip"
                print(f"[DRIVE SYNC ENABLED] Atomic checkpoints -> {DRIVE_CKPT}", flush=True)

            if RESUME_COMPLETED:
                cand_zips = [DRIVE_CKPT, CKPT_ZIP] if is_v5_mode else [DRIVE_CKPT, CKPT_ZIP, LEGACY_CKPT]
                restored_z = restore_checkpoint_zips_safe(cand_zips, SUPP_OUT)
                for rzp in restored_z:
                    print(f"[RESTORED CHECKPOINT SAFELY] {ver_tag}:{part_tag_norm}: {rzp}", flush=True)

            def _write_suite_locked() -> Path:
                with ckpt_lock:
                    return write_supplementary_suite(SUPP_OUT, split_mode=(None if CONFIRM_FREEZE_TEST else "dev"))

            def _inflight_dirs(root_d: Path) -> set[Path]:
                bad = set()
                for lk in root_d.rglob("RUN_LOCK.json"):
                    try:
                        if json.loads(lk.read_text(encoding="utf8")).get("status") != "completed":
                            bad.add(lk.parent)
                    except Exception:
                        bad.add(lk.parent)
                return bad

            def _count_done_protos() -> int:
                return len(list(SUPP_OUT.rglob("ICCV_PROTOCOL*RESULTS.json"))) + len(list(SUPP_OUT.rglob("ICCV_REBQ*RESULTS.json")))

            def _pack_zip(target: Path, *, drive_dst: Path | None = None) -> None:
                with ckpt_lock:
                    inflight = _inflight_dirs(SUPP_OUT)
                    tmp = target.with_suffix(".tmp.zip")
                    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                        for fp in sorted(SUPP_OUT.rglob("*")):
                            if fp.is_file() and fp.parent not in inflight and not (fp.name.endswith(".tmp") or fp.name.endswith(".tmp.zip")):
                                try:
                                    zout.write(fp, fp.relative_to(SUPP_OUT).as_posix())
                                except FileNotFoundError:
                                    continue
                    tmp.replace(target)
                    eff_gd = drive_dst if drive_dst is not None else (DRIVE_CKPT if target == CKPT_ZIP else None)
                    if eff_gd is not None:
                        try:
                            eff_gd.parent.mkdir(parents=True, exist_ok=True)
                            dtmp = eff_gd.with_suffix(".tmp.zip")
                            shutil.copy2(target, dtmp)
                            dtmp.replace(eff_gd)
                        except Exception as exc_gd:
                            with print_lock:
                                print(f"[WARN] Google Drive sync hiccup ({exc_gd}); local zip safe at {target}", flush=True)

            class _OOMRetryError(RuntimeError):
                pass

            quiet_hb = bool(globals().get("QUIET_CONSOLE_HEARTBEAT", True))

            def _run_job(tag, cfg_rel, seq_p, img_p, out_dir_sub, protos, extra_flags, skip_suite=False, force_resume=False):
                out_p = SUPP_OUT / out_dir_sub
                out_p.mkdir(parents=True, exist_ok=True)
                log_p = out_p / ("job_" + "_".join(protos).lower() + ".log")
                eff_txt_mode = str(globals().get("TEXT_SOURCE_MODE", "annotated_report")).strip() or "annotated_report"
                is_rebq = ("vilt_b32_rebq" in str(out_dir_sub))
                runner_mod = "mnarm.runners.iccv_rebq_baseline" if is_rebq else "mnarm.runners.iccv_same_bank"
                cmd = [
                    sys.executable, "-u", "-m", runner_mod,
                    "--config", str(CODE_DIR / cfg_rel), "--seq-inputs", str(seq_p), "--images", str(img_p),
                    "--out", str(out_p), "--protocols", *protos, "--text-source-mode", eff_txt_mode, *extra_flags,
                ]
                if CONFIRM_FREEZE_TEST:
                    cmd.append("--confirm-freeze")
                if RESUME_COMPLETED or force_resume:
                    cmd.append("--resume")
                if skip_suite:
                    cmd.append("--skip-suite-summary")
                tail = deque(maxlen=80)
                job_env = {**run_env, "PYTHONPATH": str(REBQ_HOOK_DIR) + os.pathsep + run_env["PYTHONPATH"]} if is_rebq else run_env
                with log_p.open("w", encoding="utf8") as lf:
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=job_env)
                    proc_key = getattr(proc, "pid", id(proc))
                    with proc_lock:
                        active_procs.add(proc)
                        active_tags_map[proc_key] = tag
                    try:
                        assert proc.stdout is not None
                        for ln in proc.stdout:
                            lf.write(ln); lf.flush(); tail.append(ln.rstrip("\\n"))
                            if (not quiet_hb) or any(tok in ln for tok in ("[ICCV SAME-BANK DONE]", "[ICCV REBQ DONE]", "[WARN]", "Traceback", "OutOfMemoryError")):
                                with print_lock:
                                    print(f"[{tag}] {ln}", end="", flush=True)
                        rc = proc.wait()
                    finally:
                        with proc_lock:
                            active_procs.discard(proc)
                            active_tags_map.pop(proc_key, None)
                if rc != 0:
                    tail_msg = "\\n".join(tail)
                    is_oom = any(k in tail_msg for k in ("OutOfMemoryError", "CUDA out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "memory mapping failed with OOM"))
                    if is_oom:
                        raise _OOMRetryError(f"{tag} OOM (exit={rc}):\\n{tail_msg}")
                    raise RuntimeError(f"{tag} failed (exit={rc}):\\n{tail_msg}")

            vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            sys_ram_gib = ((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)) if hasattr(os, "sysconf") else 32.0
            user_max_p = max(1, int(globals().get("MAX_PARALLEL_JOBS", 2)))
            hw_slots = 1 if not PARALLEL_WORKERS else (5 if (vram_gib >= 88 and sys_ram_gib >= 120) else (3 if (vram_gib >= 88 and sys_ram_gib >= 60) else (2 if vram_gib >= 20 else 1)))
            max_slots = min(hw_slots, user_max_p) if PARALLEL_WORKERS else 1
            cpu_th = str(max(2, min(6, (os.cpu_count() or 8) // max(max_slots, 1))))
            run_env["OMP_NUM_THREADS"] = cpu_th; run_env["MKL_NUM_THREADS"] = cpu_th
            run_env["MNARM_ACTIVE_SLOTS"] = str(max_slots)
            budget_gib = max(15.0, vram_gib * (0.86 if vram_gib >= 90.0 else (0.82 if vram_gib >= 36.0 else 0.85)))

            shard_w_tbl = {
                "clip_b32": {"crisismmd": 10.5, "scienceqa_mm8": 9.0, "dmd": 7.5, "disaster_m3": 6.0, "incidents_vqa": 4.5},
                "clip_b16": {"crisismmd": 15.0, "scienceqa_mm8": 13.5, "dmd": 11.5, "disaster_m3": 9.5, "incidents_vqa": 6.5},
                "siglip_b16": {"crisismmd": 15.8, "scienceqa_mm8": 14.2, "dmd": 12.2, "disaster_m3": 10.0, "incidents_vqa": 7.0},
                "clip_l14": {"crisismmd": 20.5, "scienceqa_mm8": 18.5, "dmd": 16.5, "disaster_m3": 13.5, "incidents_vqa": 10.0},
                "vilt_b32_rebq": {"crisismmd": 14.0, "scienceqa_mm8": 11.5, "dmd": 8.5, "disaster_m3": 5.5, "incidents_vqa": 3.0},
            }
            vram_tbl = {
                "clip_b32": {"crisismmd": 10.5, "scienceqa_mm8": 9.0, "dmd": 7.5, "disaster_m3": 6.0, "incidents_vqa": 4.5},
                "clip_b16": {"crisismmd": 15.0, "scienceqa_mm8": 13.5, "dmd": 11.5, "disaster_m3": 9.5, "incidents_vqa": 6.5},
                "siglip_b16": {"crisismmd": 15.8, "scienceqa_mm8": 14.2, "dmd": 12.2, "disaster_m3": 10.0, "incidents_vqa": 7.0},
                "clip_l14": {"crisismmd": 28.0, "scienceqa_mm8": 26.0, "dmd": 24.0, "disaster_m3": 18.0, "incidents_vqa": 12.0},
                "vilt_b32_rebq": {"crisismmd": 5.5, "scienceqa_mm8": 5.0, "dmd": 4.5, "disaster_m3": 4.0, "incidents_vqa": 3.5},
            } if vram_gib >= 36.0 else {
                "clip_b32": {"crisismmd": 6.5, "scienceqa_mm8": 5.8, "dmd": 5.2, "disaster_m3": 4.8, "incidents_vqa": 4.5},
                "clip_b16": {"crisismmd": 8.5, "scienceqa_mm8": 7.5, "dmd": 6.8, "disaster_m3": 6.0, "incidents_vqa": 5.5},
                "siglip_b16": {"crisismmd": 9.0, "scienceqa_mm8": 8.0, "dmd": 7.2, "disaster_m3": 6.4, "incidents_vqa": 6.0},
                "clip_l14": {"crisismmd": 12.5, "scienceqa_mm8": 11.5, "dmd": 10.5, "disaster_m3": 9.5, "incidents_vqa": 8.5},
                "vilt_b32_rebq": {"crisismmd": 4.5, "scienceqa_mm8": 4.2, "dmd": 4.0, "disaster_m3": 3.8, "incidents_vqa": 3.5},
            }
            cfg_ver_suf = "_v5" if is_v5_mode else ""
            bb_specs = [
                (bb_id, f"{cfg_suf}{cfg_ver_suf}")
                for flag, bb_id, cfg_suf in (
                    (RUN_CLIP_B32, "clip_b32", "clip_b32"),
                    (RUN_CLIP_B16, "clip_b16", "clip"),
                    (RUN_CLIP_L14, "clip_l14", "clip_l14"),
                    (RUN_SIGLIP_B16, "siglip_b16", "siglip"),
                )
                if flag
            ]
            ds_order = [d for d in ("crisismmd", "dmd", "scienceqa_mm8", "disaster_m3", "incidents_vqa") if d in DATASET_PATHS]
            rates = [float(x.strip()) for x in str(SWEEP_RATES).split(",") if x.strip()]
            tasks, grp_rem, grp_info, skipped_cnt, hashes_cache = [], {}, {}, [0], {}
            split_group_protos = False

            def _proto_done(out_sub: str, bb_id: str, pr: str, cfg_rel: str, seed_val: int, mnar_r: float, cls_seed: int | None = None, arms_sub: list[str] | None = None) -> bool:
                if not RESUME_COMPLETED:
                    return False
                is_rebq = (bb_id == "vilt_b32_rebq")
                p_dir = SUPP_OUT / out_sub / f"{bb_id}_{pr.lower()}"
                res_p = p_dir / ("ICCV_REBQ_RESULTS.json" if is_rebq else "ICCV_PROTOCOL_RESULTS.json")
                lk_p = p_dir / "RUN_LOCK.json"
                if not res_p.is_file():
                    return False
                if not _LIVE_COMMIT_BOX:
                    _LIVE_COMMIT_BOX.append(_git_metadata(CODE_DIR)["git_commit"])
                live_c = _LIVE_COMMIT_BOX[0]
                if not fast_lock_matches(lk_p, expected_git_commit=live_c, expected_code_tree_sha256=_LIVE_CODE_SHA):
                    return False
                raw_cfg = load_yaml(CODE_DIR / cfg_rel)
                ds_n = str(raw_cfg.get("dataset", "crisismmd"))
                if ds_n not in DATASET_PATHS:
                    return False
                c_ord = int(seed_val if cls_seed is None else cls_seed)
                sp_d, ip_d = DATASET_PATHS[ds_n]
                eff_txt_mode = str(globals().get("TEXT_SOURCE_MODE", "annotated_report")).strip() or "annotated_report"
                hk = (ds_n, pr, int(seed_val), c_ord, round(float(mnar_r), 8), eff_txt_mode, bool(CONFIRM_FREEZE_TEST))
                if hk not in hashes_cache:
                    hashes_cache[hk] = load_benchmark_contracts(ds_n, sp_d, ip_d, pr, allow_test=bool(CONFIRM_FREEZE_TEST), seed=int(seed_val), split_seed=11, class_order_seed=c_ord, mnar_missing_rate=float(mnar_r), text_source_mode=eff_txt_mode)["hashes"]
                exp_cfg = {**raw_cfg, "protocol": pr, "revision": (None if is_rebq else raw_cfg.get("revision")), "seed": int(seed_val), "split_seed": 11, "class_order_seed": c_ord, "mnar_missing_rate": float(mnar_r), "text_source_mode": eff_txt_mode, **({"arms_subset": arms_sub} if arms_sub else {})}
                exp_h = hashes_cache[hk]
                if is_rebq:
                    ok_d = is_rebq_protocol_valid(res_p, expected_cfg=exp_cfg, expected_hashes=exp_h, run_lock_path=lk_p, expected_split="dev", expected_git_commit=live_c, expected_code_tree_sha256=_LIVE_CODE_SHA) is not None
                    ok_t = (not CONFIRM_FREEZE_TEST) or (is_rebq_protocol_valid(p_dir / "ICCV_REBQ_TEST_RESULTS.json", expected_cfg=exp_cfg, expected_hashes=exp_h, run_lock_path=lk_p, expected_split="test", expected_git_commit=live_c, expected_code_tree_sha256=_LIVE_CODE_SHA) is not None)
                    return ok_d and ok_t
                exp_hw = current_hardware_signature(bool(raw_cfg.get("use_amp", True)), active_slots=max_slots)
                ok_d = _is_v21_valid(res_p, expected_cfg=exp_cfg, expected_hashes=exp_h, run_lock_path=lk_p, expected_split="dev", expected_git_commit=live_c, expected_turbo=_LIVE_TURBO, expected_code_tree_sha256=_LIVE_CODE_SHA, expected_hw=exp_hw) is not None
                ok_t = (not CONFIRM_FREEZE_TEST) or (_is_v21_valid(p_dir / "ICCV_PROTOCOL_TEST_RESULTS.json", expected_cfg={**exp_cfg, "allow_test": True, "method_freeze": "CSS-CT-v4"}, expected_hashes=exp_h, run_lock_path=lk_p, expected_split="test", expected_git_commit=live_c, expected_turbo=_LIVE_TURBO, expected_code_tree_sha256=_LIVE_CODE_SHA, expected_hw=exp_hw) is not None)
                return ok_d and ok_t

            def _enqueue_group(grp_key, cfg_rel, sp, ip, out_sub, protos, flags, vram_cost, rem):
                grp_info[grp_key] = (cfg_rel, sp, ip, out_sub, protos, flags, rem)
                if split_group_protos and len(rem) > 1:
                    grp_rem[grp_key] = len(rem)
                    for pr in rem:
                        tasks.append({"group": grp_key, "vram": vram_cost, "retries": 0, "args": (f"{grp_key}:{pr}", cfg_rel, sp, ip, out_sub, [pr], flags, True, False)})
                else:
                    grp_rem[grp_key] = 1
                    tasks.append({"group": grp_key, "vram": vram_cost, "retries": 0, "args": (grp_key, cfg_rel, sp, ip, out_sub, protos, flags, False, len(rem) < len(protos))})

            core_only = bool(globals().get("FIXED_ORDER_CORE_ONLY", False))
            run_rebq_flag = bool(globals().get("RUN_REBQ_VILT", True)) and (not core_only)
            eff_cls_mode = "fixed_11" if core_only else str(globals().get("CLASS_ORDER_MODE", "coupled")).strip().lower()
            arms_sub_list = ["tsvm", "mean", "theta0_frozen"] if core_only else None
            enabled_bb = {b for b, _ in bb_specs}
            sweep_bbs = [(b, f"{s_suf}{cfg_ver_suf}") for b, s_suf in (("clip_b16", "clip"), ("siglip_b16", "siglip")) if b in enabled_bb]
            reuse_rho100 = (11 in seeds) and RUN_DMD and (not core_only) and eff_cls_mode == "coupled"
            raw_groups = []
            for idx_s, s in enumerate(seeds):
                cls_s = 11 if eff_cls_mode == "fixed_11" else int(s)
                sub_root = "fixed_order_stability" if core_only else ("multiseed_fixed_order" if eff_cls_mode == "fixed_11" else "multiseed")
                for ds in ds_order:
                    if ds == "dmd" and not RUN_DMD:
                        continue
                    sp, ip = DATASET_PATHS[ds]
                    for bb_id, cfg_suf in bb_specs:
                        fl = ["--seed", str(s), "--split-seed", "11", "--class-order-seed", str(cls_s), "--mnar-missing-rate", "1.0", *(["--arms-subset", *arms_sub_list] if arms_sub_list else [])]
                        raw_groups.append((f"s{s}_{ds}_{bb_id}", f"configs/iccv_{ds}_{cfg_suf}.yaml", sp, ip, f"{sub_root}/{ds}/seed_{s}/{bb_id}_same_bank", bb_id, ["P4", "P3", "P2", "P1"], fl, vram_tbl[bb_id][ds], s, 1.0, cls_s, arms_sub_list))
                    if run_rebq_flag:
                        fl_rq = ["--seed", str(s), "--split-seed", "11", "--class-order-seed", str(cls_s), "--mnar-missing-rate", "1.0"]
                        raw_groups.append((f"s{s}_{ds}_vilt_b32_rebq", f"configs/iccv_{ds}_clip{cfg_ver_suf}.yaml", sp, ip, f"{sub_root}/{ds}/seed_{s}/vilt_b32_rebq_native", "vilt_b32_rebq", ["P4", "P3", "P2", "P1"], fl_rq, vram_tbl["vilt_b32_rebq"][ds], s, 1.0, cls_s, None))
                if idx_s == 0 and RUN_MNAR_SWEEP and "dmd" in DATASET_PATHS:
                    if not sweep_bbs and not run_rebq_flag:
                        print("[WARN] RUN_MNAR_SWEEP=True but no sweep backbone enabled; skipping MNAR sweep.", flush=True)
                    sp_d, ip_d = DATASET_PATHS["dmd"]
                    for r in rates:
                        if abs(r - 1.0) < 1e-6 and reuse_rho100:
                            continue
                        r_tag = f"rho_{int(round(r * 100)):03d}"
                        for sw_bb, sw_suf in sweep_bbs:
                            fl = ["--seed", "11", "--split-seed", "11", "--class-order-seed", "11", "--mnar-missing-rate", f"{r:.4f}"]
                            raw_groups.append((f"sweep_dmd_{r_tag}_{sw_bb}", f"configs/iccv_dmd_{sw_suf}.yaml", sp_d, ip_d, f"mnar_sweep/dmd/{r_tag}/{sw_bb}_same_bank", sw_bb, ["P4", "P3"], fl, vram_tbl[sw_bb]["dmd"], 11, float(r)))
                        if run_rebq_flag:
                            fl_rq = ["--seed", "11", "--split-seed", "11", "--class-order-seed", "11", "--mnar-missing-rate", f"{r:.4f}"]
                            raw_groups.append((f"sweep_dmd_{r_tag}_vilt_b32_rebq", f"configs/iccv_dmd_clip{cfg_ver_suf}.yaml", sp_d, ip_d, f"mnar_sweep/dmd/{r_tag}/vilt_b32_rebq_native", "vilt_b32_rebq", ["P4", "P3"], fl_rq, vram_tbl["vilt_b32_rebq"]["dmd"], 11, float(r)))

            sh_str = str(globals().get("SHARD_SPLIT", "1/1")).strip()
            try:
                sh_idx, sh_tot = (int(p.strip()) for p in sh_str.split("/", 1)) if "/" in sh_str else (1, 1)
            except ValueError as exc_sh:
                raise ValueError(f"SHARD_SPLIT must be k/n with 1<=k<=n, got {sh_str!r}") from exc_sh
            if sh_tot < 1 or sh_idx < 1 or sh_idx > sh_tot:
                raise ValueError(f"SHARD_SPLIT must be k/n with 1<=k<=n, got {sh_str!r}")
            if sh_tot > 1:
                def _shard_sort_key(g):
                    bb_k = g[5]
                    ds_k = next((d for d in ("crisismmd", "scienceqa_mm8", "dmd", "disaster_m3", "incidents_vqa") if d in g[0]), "dmd")
                    return (-len(g[6]), -float(shard_w_tbl.get(bb_k, {}).get(ds_k, 10.0)), g[0])
                sorted_groups = sorted(raw_groups, key=_shard_sort_key)
                sel_groups = [g for gi, g in enumerate(sorted_groups) if (gi % sh_tot) == (sh_idx - 1)]
                print(f"[SHARD {sh_idx}/{sh_tot}] Selected {len(sel_groups)}/{len(raw_groups)} hardware-invariant compute-balanced groups ({ver_tag})", flush=True)
            else:
                sel_groups = raw_groups

            if RESUME_COMPLETED:
                eff_txt_pw = str(globals().get("TEXT_SOURCE_MODE", "annotated_report")).strip() or "annotated_report"
                pw_specs = {}
                for g_pw in sel_groups:
                    cfg_rel_pw, out_sub_pw, bb_pw, protos_pw = g_pw[1], g_pw[4], g_pw[5], g_pw[6]
                    sv_pw = int(g_pw[9]) if len(g_pw) > 9 else 11
                    mr_pw = float(g_pw[10]) if len(g_pw) > 10 else 1.0
                    cs_pw = int(sv_pw if (len(g_pw) <= 11 or g_pw[11] is None) else g_pw[11])
                    is_rq_pw = (bb_pw == "vilt_b32_rebq")
                    res_fn_pw = "ICCV_REBQ_RESULTS.json" if is_rq_pw else "ICCV_PROTOCOL_RESULTS.json"
                    has_any = any((SUPP_OUT / out_sub_pw / f"{bb_pw}_{pr_pw.lower()}" / res_fn_pw).is_file() for pr_pw in protos_pw)
                    if not has_any:
                        continue
                    ds_pw = str(load_yaml(CODE_DIR / cfg_rel_pw).get("dataset", "crisismmd"))
                    if ds_pw not in DATASET_PATHS:
                        continue
                    sp_pw, ip_pw = DATASET_PATHS[ds_pw]
                    for pr_pw in protos_pw:
                        if (SUPP_OUT / out_sub_pw / f"{bb_pw}_{pr_pw.lower()}" / res_fn_pw).is_file():
                            hk_pw = (ds_pw, pr_pw, sv_pw, cs_pw, round(mr_pw, 8), eff_txt_pw, bool(CONFIRM_FREEZE_TEST))
                            if hk_pw not in hashes_cache and hk_pw not in pw_specs:
                                pw_specs[hk_pw] = (sp_pw, ip_pw)
                if pw_specs:
                    n_pw_th = min(16, max(2, os.cpu_count() or 8))
                    print(f"[PREWARM-HASH] Verifying {len(pw_specs)} restored contract keys across {n_pw_th} CPU threads...", flush=True)
                    def _calc_pw(item):
                        hk_i, (sp_i, ip_i) = item
                        return hk_i, load_benchmark_contracts(hk_i[0], sp_i, ip_i, hk_i[1], allow_test=hk_i[6], seed=hk_i[2], split_seed=11, class_order_seed=hk_i[3], mnar_missing_rate=hk_i[4], text_source_mode=hk_i[5])["hashes"]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=n_pw_th) as pw_pool:
                        for idx_pw, (hk_done, h_val) in enumerate(pw_pool.map(_calc_pw, list(pw_specs.items())), 1):
                            hashes_cache[hk_done] = h_val
                            if idx_pw % 10 == 0 or idx_pw == len(pw_specs):
                                print(f"[PREWARM-HASH] {idx_pw}/{len(pw_specs)} verified", flush=True)

            pending_groups = []
            for g_spec in sel_groups:
                grp_key, cfg_rel, sp, ip, out_sub, bb_id, protos, flags, vram_cost = g_spec[:9]
                seed_val = g_spec[9] if len(g_spec) > 9 else 11
                mnar_r = g_spec[10] if len(g_spec) > 10 else 1.0
                cls_seed = g_spec[11] if len(g_spec) > 11 else None
                arms_sub = g_spec[12] if len(g_spec) > 12 else None
                rem = [pr for pr in protos if not _proto_done(out_sub, bb_id, pr, cfg_rel, seed_val, mnar_r, cls_seed=cls_seed, arms_sub=arms_sub)]
                skipped_cnt[0] += len(protos) - len(rem)
                if rem:
                    pending_groups.append((grp_key, cfg_rel, sp, ip, out_sub, protos, flags, vram_cost, rem))

            split_group_protos = (max_slots >= 2 and len(pending_groups) < max_slots)
            # Interleave heavy (clip_l14 / siglip / crisismmd) and light (rebq / clip_b32 / small datasets) groups to eliminate GPU SM contention.
            heavy_pg = [g for g in pending_groups if ("clip_l14" in g[0] or "siglip_b16" in g[0] or "crisismmd" in g[0])]
            light_pg = [g for g in pending_groups if g not in heavy_pg]
            ordered_pg = []
            for i_pair in range(max(len(heavy_pg), len(light_pg))):
                if i_pair < len(heavy_pg):
                    ordered_pg.append(heavy_pg[i_pair])
                if i_pair < len(light_pg):
                    ordered_pg.append(light_pg[i_pair])
            for grp_key, cfg_rel, sp, ip, out_sub, protos, flags, vram_cost, rem in ordered_pg:
                _enqueue_group(grp_key, cfg_rel, sp, ip, out_sub, protos, flags, vram_cost, rem)

            done_since_ckpt = 0
            completed_groups_this_run = 0
            max_grp_limit = max(0, int(globals().get("MAX_GROUPS_PER_RUN", 0)))
            if skipped_cnt[0]:
                print(f"[RESUME] Skipped {skipped_cnt[0]} already-verified protocol jobs.", flush=True)
            _ckpt_stop = threading.Event()

            def _gpu_used_gb() -> float:
                try:
                    res_nv = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
                    if res_nv.returncode == 0 and res_nv.stdout.strip():
                        return float(res_nv.stdout.strip().splitlines()[0]) / 1024.0
                except Exception:
                    pass
                return 0.0

            def _bg_periodic_ckpt() -> None:
                last_cnt = _count_done_protos()
                last_ckpt_t = time.monotonic()
                while not _ckpt_stop.wait(60.0):
                    cur_cnt = _count_done_protos()
                    now_t = time.monotonic()
                    if cur_cnt > last_cnt and (now_t - last_ckpt_t) >= 180.0:
                        try:
                            _pack_zip(CKPT_ZIP)
                            last_cnt = cur_cnt
                            last_ckpt_t = now_t
                            sz_mb = CKPT_ZIP.stat().st_size / (1024 ** 2)
                            with print_lock:
                                print(f"[BG-CHECKPOINT] Backed up {cur_cnt} protocol results -> {CKPT_ZIP.name} ({sz_mb:.2f} MB{' + GDrive' if DRIVE_CKPT else ''})", flush=True)
                        except Exception:
                            pass
                    if quiet_hb:
                        with proc_lock:
                            act_list = sorted(active_tags_map.values())
                        sz_mb = (CKPT_ZIP.stat().st_size / (1024 ** 2)) if CKPT_ZIP.is_file() else 0.0
                        with print_lock:
                            print(f"[HEARTBEAT {time.strftime('%H:%M')}] done_protos={cur_cnt} | in_flight={act_list} | ckpt_mb={sz_mb:.2f} | gpu_mem_gb={_gpu_used_gb():.1f}", flush=True)

            _bg_ckpt_thr = threading.Thread(target=_bg_periodic_ckpt, daemon=True)
            _bg_ckpt_thr.start()
            try:
                if max_slots >= 2 and len(tasks) > 1:
                    mode_lbl = "split-proto" if split_group_protos else "shared-cache-group"
                    print(f"[VRAM-QUEUE {ver_tag}] {len(tasks)} pending tasks ({mode_lbl}) | slots={max_slots} budget={budget_gib:.1f}/{vram_gib:.1f} GiB CPU_threads={cpu_th} l14_mutex=ON quiet_hb={quiet_hb}", flush=True)
                    pending, in_flight, used = deque(tasks), {}, 0.0
                    with concurrent.futures.ThreadPoolExecutor(max_workers=max_slots) as pool:
                        while pending or in_flight:
                            launched = False
                            if max_grp_limit == 0 or (completed_groups_this_run + len(in_flight)) < max_grp_limit:
                                l14_active = any("clip_l14" in t["group"] for t in in_flight.values())
                                rebq_big_active = sum(1 for t in in_flight.values() if "vilt_b32_rebq" in t["group"] and ("crisismmd" in t["group"] or "scienceqa_mm8" in t["group"]))
                                for i in range(len(pending)):
                                    cand = pending[i]
                                    cand_is_l14 = ("clip_l14" in cand["group"])
                                    cand_is_rebq_big = ("vilt_b32_rebq" in cand["group"] and ("crisismmd" in cand["group"] or "scienceqa_mm8" in cand["group"]))
                                    if (cand_is_l14 and l14_active) or (cand_is_rebq_big and rebq_big_active >= 2):
                                        continue
                                    if len(in_flight) < max_slots and (len(in_flight) == 0 or used + cand["vram"] <= budget_gib):
                                        del pending[i]; used += cand["vram"]
                                        in_flight[pool.submit(_run_job, *cand["args"])] = cand
                                        launched = True; break
                            if launched:
                                continue
                            if not in_flight:
                                break
                            done, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
                            for df in done:
                                dt = in_flight.pop(df); used = max(0.0, used - dt["vram"])
                                try:
                                    df.result()
                                except _OOMRetryError as exc_oom:
                                    if dt.get("retries", 0) < 2:
                                        dt["retries"] = dt.get("retries", 0) + 1
                                        dt["vram"] = budget_gib if dt["retries"] >= 2 else min(budget_gib, round(dt["vram"] * 1.4, 2))
                                        dt["args"] = (*dt["args"][:8], True)
                                        print(f"[OOM-RETRY] Re-queueing {dt['args'][0]} with VRAM={dt['vram']:.1f} GiB (attempt {dt['retries']}/2)", flush=True)
                                        pending.appendleft(dt)
                                        continue
                                    raise exc_oom
                                gk = dt["group"]; grp_rem[gk] -= 1; done_since_ckpt += 1
                                if grp_rem[gk] == 0:
                                    completed_groups_this_run += 1
                                    cfg_rel, sp, ip, out_sub, protos, flags, rem = grp_info[gk]
                                    if split_group_protos and len(protos) > 1 and len(rem) > 1 and ("vilt_b32_rebq" not in out_sub):
                                        _run_job(f"{gk}:SUMMARY", cfg_rel, sp, ip, out_sub, protos, flags, False, force_resume=True)
                                    _write_suite_locked()
                                    _pack_zip(CKPT_ZIP); done_since_ckpt = 0
                                    sz_mb = CKPT_ZIP.stat().st_size / (1024 ** 2)
                                    print(f"[CHECKPOINT SAVED] {gk} ({completed_groups_this_run} groups) -> {CKPT_ZIP.name} ({sz_mb:.2f} MB{' + GDrive' if DRIVE_CKPT else ''})", flush=True)
                                elif done_since_ckpt >= 2:
                                    _pack_zip(CKPT_ZIP); done_since_ckpt = 0
                                    print(f"[PERIODIC CHECKPOINT] -> {CKPT_ZIP.name} ({CKPT_ZIP.stat().st_size / (1024 ** 2):.2f} MB)", flush=True)
                            if max_grp_limit > 0 and completed_groups_this_run >= max_grp_limit and not in_flight:
                                print(f"[CHUNK LIMIT REACHED] Completed {completed_groups_this_run} groups; checkpoint synced safely. Re-run Cell 4 to continue.", flush=True)
                                break
                else:
                    for gk, (cfg_rel, sp, ip, out_sub, protos, flags, rem) in grp_info.items():
                        _run_job(gk, cfg_rel, sp, ip, out_sub, protos, flags, False, force_resume=(len(rem) < len(protos)))
                        completed_groups_this_run += 1
                        _write_suite_locked()
                        _pack_zip(CKPT_ZIP)
                        print(f"[CHECKPOINT SAVED] {gk} -> {CKPT_ZIP.name} ({CKPT_ZIP.stat().st_size / (1024 ** 2):.2f} MB{' + GDrive' if DRIVE_CKPT else ''})", flush=True)
                        if max_grp_limit > 0 and completed_groups_this_run >= max_grp_limit:
                            print(f"[CHUNK LIMIT REACHED] Completed {completed_groups_this_run} groups; checkpoint synced safely. Re-run Cell 4 to continue.", flush=True)
                            break
            finally:
                _ckpt_stop.set()
                _bg_ckpt_thr.join(timeout=60)
                with proc_lock:
                    dangling = list(active_procs)
                for dp in dangling:
                    try:
                        dp.terminate(); dp.wait(timeout=3)
                    except Exception:
                        try:
                            dp.kill()
                        except Exception:
                            pass
                if _count_done_protos() > 0:
                    try:
                        _pack_zip(CKPT_ZIP)
                        print(f"[FINALLY-CHECKPOINT] Preserved completed protocols -> {CKPT_ZIP.name} ({CKPT_ZIP.stat().st_size / (1024 ** 2):.2f} MB{' + GDrive' if DRIVE_CKPT else ''})", flush=True)
                    except Exception as exc_pk:
                        print(f"[WARN] Final checkpoint pack failed: {exc_pk}", flush=True)
                    try:
                        _write_suite_locked()
                        _pack_zip(CKPT_ZIP)
                    except Exception as exc_sw:
                        print(f"[WARN] Final suite summary refresh failed: {exc_sw}", flush=True)

            master_md = _write_suite_locked()
            display(Markdown(master_md.read_text(encoding="utf8")))
            fig_png = SUPP_OUT / "figures" / "fig_mnar_severity_sweep.png"
            if fig_png.is_file():
                display(IPyImage(filename=str(fig_png)))

            RES_ZIP = Path(f"/content/ICCV_FULL_MATRIX_{ver_tag}_{part_tag_norm}_RESULTS.zip")
            _pack_zip(RES_ZIP, drive_dst=DRIVE_RES)
            print("[PACKAGED]", RES_ZIP, RES_ZIP.stat().st_size, "bytes", (f"(synced to {DRIVE_RES})" if DRIVE_RES else ""), flush=True)
            if AUTO_DOWNLOAD and colab_files is not None:
                try:
                    colab_files.download(str(RES_ZIP))
                except Exception as exc_dl:
                    print(f"[INFO] Browser auto-download skipped ({exc_dl}); download safely from Google Drive or /content/.", flush=True)
            """
    cells.append(_cell(cell4_src, cid="supp-cell-4"))
    if default_chain_part_a:
        cell4_clean = textwrap.dedent(cell4_src).lstrip("\n")
        cell4_indented = textwrap.indent(cell4_clean, "    ")
        cell5_src = (
            'import shutil, zipfile\n'
            'from pathlib import Path\n'
            'from IPython.display import Markdown, display\n\n'
            '_chain_on = bool(globals().get("AUTO_CHAIN_PART_A_TAIL", False))\n'
            '_cur_part = (str(globals().get("PART_TAG", "")).strip().upper() or "ALL").replace(" ", "_")\n'
            'if not _chain_on or _cur_part == "PART_A":\n'
            '    print("[AUTO-CHAIN] Skipped (AUTO_CHAIN_PART_A_TAIL is False or already on PART_A).", flush=True)\n'
            'else:\n'
            '    _is_v5_ch = str(globals().get("RECIPE_MODE", "v5")).strip().lower() == "v5"\n'
            '    _ver_ch = "V5" if _is_v5_ch else "V4"\n'
            '    _res_b_zip = DRIVE_RES if (globals().get("DRIVE_RES") is not None and DRIVE_RES.is_file()) else Path(f"/content/ICCV_FULL_MATRIX_{_ver_ch}_{_cur_part}_RESULTS.zip")\n'
            '    print("[AUTO-CHAIN] Part B completed! Switching to PART_A (SHARD 1/2) on the same G4 + /dev/shm dataset cache to finish any remaining Part A protocols...", flush=True)\n'
            '    PART_TAG = "PART_A"\n'
            '    SHARD_SPLIT = "1/2"\n'
            + cell4_indented
            + '\n'
            '    _res_a_zip = DRIVE_RES if (DRIVE_RES is not None and DRIVE_RES.is_file()) else Path(f"/content/ICCV_FULL_MATRIX_{_ver_ch}_PART_A_RESULTS.zip")\n'
            '    if _res_a_zip.is_file() and _res_b_zip.is_file() and zipfile.is_zipfile(_res_a_zip) and zipfile.is_zipfile(_res_b_zip):\n'
            '        try:\n'
            '            from mnarm.runners.iccv_supplementary import merge_supplementary_zips\n'
            '            from mnarm.runners.provenance_audit import audit_artifact_sources\n'
            '            MERGED_OUT = WS / f"outputs_iccv_{_ver_ch.lower()}_merged_530"\n'
            '            if MERGED_OUT.exists():\n'
            '                shutil.rmtree(MERGED_OUT)\n'
            '            MERGED_OUT.mkdir(parents=True, exist_ok=True)\n'
            '            _merged_md = merge_supplementary_zips([_res_a_zip, _res_b_zip], MERGED_OUT, split_mode=(None if CONFIRM_FREEZE_TEST else "dev"))\n'
            '            _aud_530 = audit_artifact_sources([MERGED_OUT])\n'
            '            print(f"[MERGED-530 AUDIT] counts={_aud_530[\'total_counts\']} unverified={_aud_530[\'unverified_count\']}", flush=True)\n'
            '            MERGED_ZIP = Path(f"/content/ICCV_FULL_MATRIX_{_ver_ch}_MERGED_530_RESULTS.zip")\n'
            '            _m_tmp = MERGED_ZIP.with_suffix(".tmp.zip")\n'
            '            with zipfile.ZipFile(_m_tmp, "w", compression=zipfile.ZIP_DEFLATED) as _zm:\n'
            '                for _fp in sorted(MERGED_OUT.rglob("*")):\n'
            '                    if _fp.is_file() and not (_fp.name.endswith(".tmp") or _fp.name.endswith(".tmp.zip")):\n'
            '                        _zm.write(_fp, _fp.relative_to(MERGED_OUT).as_posix())\n'
            '            _m_tmp.replace(MERGED_ZIP)\n'
            '            _gd_merged = None\n'
            '            if SAVE_CHECKPOINT_TO_GDRIVE and Path("/content/drive/MyDrive").is_dir():\n'
            '                _gd_sub_m = str(globals().get("GDRIVE_CKPT_DIR", "MNARM_ICCV_v5_Ckpt")).strip() or "MNARM_ICCV_v5_Ckpt"\n'
            '                _gd_merged = Path("/content/drive/MyDrive") / _gd_sub_m / MERGED_ZIP.name\n'
            '                _gd_merged.parent.mkdir(parents=True, exist_ok=True)\n'
            '                _gd_mtmp = _gd_merged.with_suffix(".tmp.zip")\n'
            '                shutil.copy2(MERGED_ZIP, _gd_mtmp)\n'
            '                _gd_mtmp.replace(_gd_merged)\n'
            '            print(f"[PACKAGED MERGED-530] {MERGED_ZIP.name} ({MERGED_ZIP.stat().st_size / (1024 ** 2):.2f} MB)" + (f" (synced to {_gd_merged})" if _gd_merged else ""), flush=True)\n'
            '            display(Markdown(_merged_md.read_text(encoding="utf8")))\n'
            '        except Exception as exc_mg:\n'
            '            print(f"[WARN] Merged-530 rollup skipped ({exc_mg}); PART_A and PART_B zips are safely stored on Google Drive.", flush=True)\n'
        )
        cells.append(_cell(cell5_src, cid="supp-cell-5"))
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}, "accelerator": "GPU"},
        "cells": cells,
    }
    nb_json = json.dumps(nb, indent=2, ensure_ascii=False)
    if "$" in nb_json:
        raise AssertionError(f"Forbidden dollar character in {out_nb.name}")
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            src_str = "".join(c["source"])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", SyntaxWarning)
                ast.parse(src_str)
                compile(src_str, f"{out_nb.name}:cell_{idx}", "exec")
                if w:
                    raise SyntaxError(f"SyntaxWarning in {out_nb.name} cell {idx}: {w[0].message}")
    out_nb.write_text(nb_json, encoding="utf8")
    print(f"Built {out_nb} ({len(nb_json)} B)")


def build() -> None:
    _build_notebook(OUT_NB_PART_A, part_tag="PART_A", default_seeds="11,22,33,44,55", default_sweep=True, default_shard="1/2", subtitle="Balanced Shard 1/2: 5 Seeds + Sweep (210 cells)", default_branch="main", default_recipe="v4", default_rebq=False, default_save_gdrive=True)
    _build_notebook(OUT_NB_PART_B, part_tag="PART_B", default_seeds="11,22,33,44,55", default_sweep=True, default_shard="2/2", subtitle="Balanced Shard 2/2: 5 Seeds + Sweep (210 cells)", default_branch="main", default_recipe="v4", default_rebq=False, default_save_gdrive=True)
    _build_notebook(OUT_NB_ALL, part_tag="ALL", default_seeds="11,22,33,44,55", default_sweep=True, default_shard="1/1", subtitle="Full 5-Seed + Sweep Matrix (420 cells)", default_branch="main", default_recipe="v4", default_rebq=False, default_save_gdrive=True)
    _build_notebook(OUT_NB_V5_PART_A, part_tag="PART_A", default_seeds="11,22,33,44,55", default_sweep=True, default_shard="1/2", subtitle="Balanced Shard 1/2: v5 Full Matrix + Native RebQ (266 cells)", default_branch="feat/author-parity-v5", default_recipe="v5", default_rebq=True, default_save_gdrive=True)
    _build_notebook(OUT_NB_V5_PART_B, part_tag="PART_B", default_seeds="11,22,33,44,55", default_sweep=True, default_shard="2/2", subtitle="Balanced Shard 2/2: v5 Full Matrix + Native RebQ (264 cells) + Auto-Chain Part A Tail", default_branch="feat/author-parity-v5", default_recipe="v5", default_rebq=True, default_save_gdrive=True, default_chain_part_a=True)
    _build_notebook(OUT_NB_V5_ALL, part_tag="ALL", default_seeds="11,22,33,44,55", default_sweep=True, default_shard="1/1", subtitle="Complete v5 Full Matrix + Native RebQ (530 cells)", default_branch="feat/author-parity-v5", default_recipe="v5", default_rebq=True, default_save_gdrive=True)


if __name__ == "__main__":
    build()
