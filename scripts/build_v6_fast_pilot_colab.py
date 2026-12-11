"""Build standalone Colab Web notebook for V6 Closed-Loop CS2-CL Fast-Pilot (optimized for Colab Free T4)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "colab" / "ICCV_V6_ClosedLoop_FastPilot_ColabWeb.ipynb"
DEFAULT_GIT_URL = "https://github.com/Thanh-000/mm-vlm-runner.git"

# Verified 60-cell V5 (commit de16d90) CLIP-B/16 Paired Macro-F1 (%) reference ledger for Colab Free Turbo mode.
V5_REF_B16: dict[str, dict[str, float]] = {
    "crisismmd:11:P1": {"t0": 43.5355, "opcm_css": 43.6494, "tsvm_css": 43.6745, "opcm_raw": 27.6386},
    "crisismmd:11:P2": {"t0": 43.5355, "opcm_css": 43.0204, "tsvm_css": 41.9473, "opcm_raw": 26.5267},
    "crisismmd:11:P3": {"t0": 38.2636, "opcm_css": 36.9060, "tsvm_css": 35.5993, "opcm_raw": 19.5591},
    "crisismmd:11:P4": {"t0": 38.9907, "opcm_css": 36.7665, "tsvm_css": 36.0063, "opcm_raw": 18.8154},
    "crisismmd:33:P1": {"t0": 43.5079, "opcm_css": 47.5720, "tsvm_css": 47.4537, "opcm_raw": 26.7782},
    "crisismmd:33:P2": {"t0": 43.5079, "opcm_css": 43.3045, "tsvm_css": 41.8525, "opcm_raw": 27.8486},
    "crisismmd:33:P3": {"t0": 40.1416, "opcm_css": 43.0180, "tsvm_css": 44.3482, "opcm_raw": 22.7942},
    "crisismmd:33:P4": {"t0": 39.9863, "opcm_css": 40.2165, "tsvm_css": 38.5653, "opcm_raw": 19.8876},
    "crisismmd:55:P1": {"t0": 43.1761, "opcm_css": 49.0287, "tsvm_css": 44.8570, "opcm_raw": 28.7193},
    "crisismmd:55:P2": {"t0": 43.1761, "opcm_css": 49.2705, "tsvm_css": 44.2994, "opcm_raw": 28.0725},
    "crisismmd:55:P3": {"t0": 39.3041, "opcm_css": 42.4974, "tsvm_css": 43.2403, "opcm_raw": 28.2670},
    "crisismmd:55:P4": {"t0": 39.9384, "opcm_css": 39.9205, "tsvm_css": 38.9294, "opcm_raw": 27.6450},
    "disaster_m3:11:P1": {"t0": 94.6693, "opcm_css": 92.0428, "tsvm_css": 90.6544, "opcm_raw": 50.7266},
    "disaster_m3:11:P2": {"t0": 94.6693, "opcm_css": 89.8122, "tsvm_css": 89.2904, "opcm_raw": 52.9107},
    "disaster_m3:11:P3": {"t0": 57.7871, "opcm_css": 53.2986, "tsvm_css": 54.3586, "opcm_raw": 29.7160},
    "disaster_m3:11:P4": {"t0": 93.2353, "opcm_css": 90.3181, "tsvm_css": 89.7829, "opcm_raw": 44.4293},
    "disaster_m3:33:P1": {"t0": 94.6693, "opcm_css": 89.2887, "tsvm_css": 89.0435, "opcm_raw": 45.0016},
    "disaster_m3:33:P2": {"t0": 94.6693, "opcm_css": 89.5641, "tsvm_css": 87.0497, "opcm_raw": 52.2514},
    "disaster_m3:33:P3": {"t0": 44.8014, "opcm_css": 45.2235, "tsvm_css": 44.3656, "opcm_raw": 36.3023},
    "disaster_m3:33:P4": {"t0": 93.3460, "opcm_css": 88.8365, "tsvm_css": 88.2140, "opcm_raw": 35.7738},
    "disaster_m3:55:P1": {"t0": 94.6693, "opcm_css": 90.1418, "tsvm_css": 89.8765, "opcm_raw": 48.6977},
    "disaster_m3:55:P2": {"t0": 94.6693, "opcm_css": 91.3003, "tsvm_css": 88.8782, "opcm_raw": 51.0425},
    "disaster_m3:55:P3": {"t0": 45.8825, "opcm_css": 45.0579, "tsvm_css": 43.4991, "opcm_raw": 37.5634},
    "disaster_m3:55:P4": {"t0": 93.8511, "opcm_css": 91.3290, "tsvm_css": 91.6015, "opcm_raw": 37.3917},
    "dmd:11:P1": {"t0": 91.1346, "opcm_css": 90.5031, "tsvm_css": 91.2931, "opcm_raw": 86.5654},
    "dmd:11:P2": {"t0": 91.1346, "opcm_css": 91.0113, "tsvm_css": 91.2376, "opcm_raw": 86.8420},
    "dmd:11:P3": {"t0": 88.1457, "opcm_css": 89.0078, "tsvm_css": 90.2447, "opcm_raw": 75.5531},
    "dmd:11:P4": {"t0": 89.2389, "opcm_css": 90.3988, "tsvm_css": 91.0721, "opcm_raw": 76.5565},
    "dmd:33:P1": {"t0": 90.7590, "opcm_css": 90.9638, "tsvm_css": 91.0141, "opcm_raw": 84.0495},
    "dmd:33:P2": {"t0": 90.7590, "opcm_css": 90.1553, "tsvm_css": 90.7744, "opcm_raw": 84.0209},
    "dmd:33:P3": {"t0": 88.1479, "opcm_css": 90.9035, "tsvm_css": 90.4111, "opcm_raw": 82.6035},
    "dmd:33:P4": {"t0": 89.3740, "opcm_css": 89.8692, "tsvm_css": 89.4200, "opcm_raw": 82.1449},
    "dmd:55:P1": {"t0": 90.6444, "opcm_css": 91.2028, "tsvm_css": 91.3722, "opcm_raw": 86.6238},
    "dmd:55:P2": {"t0": 90.6444, "opcm_css": 90.7950, "tsvm_css": 91.3606, "opcm_raw": 87.1426},
    "dmd:55:P3": {"t0": 87.6608, "opcm_css": 87.1218, "tsvm_css": 87.2806, "opcm_raw": 79.8286},
    "dmd:55:P4": {"t0": 89.2711, "opcm_css": 88.9895, "tsvm_css": 89.3906, "opcm_raw": 76.1983},
    "incidents_vqa:11:P1": {"t0": 85.8393, "opcm_css": 77.2402, "tsvm_css": 77.2402, "opcm_raw": 63.5115},
    "incidents_vqa:11:P2": {"t0": 85.8393, "opcm_css": 84.7494, "tsvm_css": 84.7494, "opcm_raw": 66.7198},
    "incidents_vqa:11:P3": {"t0": 71.4277, "opcm_css": 69.8026, "tsvm_css": 69.8026, "opcm_raw": 63.2604},
    "incidents_vqa:11:P4": {"t0": 87.3493, "opcm_css": 83.2240, "tsvm_css": 83.2240, "opcm_raw": 61.9240},
    "incidents_vqa:33:P1": {"t0": 83.2414, "opcm_css": 86.0120, "tsvm_css": 83.6967, "opcm_raw": 67.4510},
    "incidents_vqa:33:P2": {"t0": 83.2414, "opcm_css": 84.4271, "tsvm_css": 84.2828, "opcm_raw": 63.1532},
    "incidents_vqa:33:P3": {"t0": 71.4795, "opcm_css": 72.0351, "tsvm_css": 73.3272, "opcm_raw": 62.3689},
    "incidents_vqa:33:P4": {"t0": 79.4443, "opcm_css": 84.7429, "tsvm_css": 82.6061, "opcm_raw": 63.9412},
    "incidents_vqa:55:P1": {"t0": 85.8393, "opcm_css": 86.0120, "tsvm_css": 86.1039, "opcm_raw": 65.3836},
    "incidents_vqa:55:P2": {"t0": 85.8393, "opcm_css": 86.0120, "tsvm_css": 88.0758, "opcm_raw": 63.9537},
    "incidents_vqa:55:P3": {"t0": 71.7693, "opcm_css": 71.6014, "tsvm_css": 71.6014, "opcm_raw": 63.1010},
    "incidents_vqa:55:P4": {"t0": 79.8342, "opcm_css": 82.6048, "tsvm_css": 82.6048, "opcm_raw": 60.2222},
    "scienceqa_mm8:11:P1": {"t0": 99.7231, "opcm_css": 99.8432, "tsvm_css": 99.8432, "opcm_raw": 80.9795},
    "scienceqa_mm8:11:P2": {"t0": 99.7231, "opcm_css": 99.7717, "tsvm_css": 99.7223, "opcm_raw": 80.7671},
    "scienceqa_mm8:11:P3": {"t0": 98.4544, "opcm_css": 98.7180, "tsvm_css": 98.8086, "opcm_raw": 75.6176},
    "scienceqa_mm8:11:P4": {"t0": 99.0349, "opcm_css": 99.3472, "tsvm_css": 99.2804, "opcm_raw": 74.6880},
    "scienceqa_mm8:33:P1": {"t0": 99.7231, "opcm_css": 99.8432, "tsvm_css": 99.8432, "opcm_raw": 84.3303},
    "scienceqa_mm8:33:P2": {"t0": 99.7231, "opcm_css": 99.7938, "tsvm_css": 99.7938, "opcm_raw": 84.0284},
    "scienceqa_mm8:33:P3": {"t0": 99.2302, "opcm_css": 98.4535, "tsvm_css": 98.2728, "opcm_raw": 74.6450},
    "scienceqa_mm8:33:P4": {"t0": 99.1411, "opcm_css": 99.2495, "tsvm_css": 99.3250, "opcm_raw": 74.7714},
    "scienceqa_mm8:55:P1": {"t0": 99.7231, "opcm_css": 99.7717, "tsvm_css": 99.7263, "opcm_raw": 91.0914},
    "scienceqa_mm8:55:P2": {"t0": 99.7231, "opcm_css": 99.7717, "tsvm_css": 99.7263, "opcm_raw": 90.9602},
    "scienceqa_mm8:55:P3": {"t0": 98.2790, "opcm_css": 97.4705, "tsvm_css": 97.2939, "opcm_raw": 74.5577},
    "scienceqa_mm8:55:P4": {"t0": 97.7937, "opcm_css": 98.5024, "tsvm_css": 98.4469, "opcm_raw": 76.8582},
}


def _cell(src: str, kind: str = "code", cid: str = "") -> dict:
    clean = textwrap.dedent(src).lstrip("\n")
    if kind == "markdown":
        return {"id": cid, "cell_type": "markdown", "metadata": {}, "source": clean.splitlines(keepends=True)}
    return {"id": cid, "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": clean.splitlines(keepends=True)}


def build_v6_pilot_notebook(out_nb: Path = OUT_NB) -> Path:
    v5_ref_json = json.dumps(V5_REF_B16, sort_keys=True)
    cells = [
        _cell(
            """
            # ICCV V6 Fast-Pilot — Closed-Loop Second-Order Continual Learning (`CS2-CL`) — Colab Free T4 Ready

            Optimized specifically for **Colab Free T4 (16GB VRAM, short sessions)**:
            - **`COLAB_FREE_TURBO = True` (2x Faster, Default):** Skips redundant re-training of V5 `stage_expert` and trains ONLY **`CS2-CL` (V6)** + evaluates `cs2_cl`, `cs2_cl_em_opcm`, `theta0_frozen`, `ranpac`, `fecam`, while automatically cross-checking `theta0_frozen` parity and comparing cell-for-cell against the verified 60-cell V5 (`de16d90`) `OPCM + CSS-CT` / `TSV-M + CSS-CT` ledger.
            - **Bite-Sized Default (`SEEDS = "11"`, `DisasterM3` FIRST then `CrisisMMD`):**
              - `DisasterM3` (`4` protocols): finishes & saves to Google Drive in **~3.5 min**!
              - `CrisisMMD` (`4` protocols): **~18–21 min** (~4.5–5 min per protocol)!
              - Total 2-dataset `seed 11` verdict on **Colab Free T4**: **~26–30 min**! Once confirmed, switch `SEEDS = "11,33,55"` and re-run (`RESUME_COMPLETED = True` skips `seed 11` automatically).
            - **Zero-Loss Per-Protocol Backup & Live Heartbeat:** Automatically syncs `ICCV_V6_CLOSED_LOOP_PILOT_RESULTS.zip` to `MyDrive/MNARM_ICCV_v6_Pilot/` **immediately after EVERY single protocol (`P4`, `P3`, `P2`, `P1`) completes** (~every 4–5 min) and prints live stage progress every 45s so the UI never appears frozen.
            """,
            kind="markdown",
            cid="v6-cell-0",
        ),
        _cell(
            f"""
            #@title V6 Closed-Loop Fast-Pilot Configuration (Colab Free T4 Ready) {{ display-mode: "form" }}
            REPO_GIT_URL = {DEFAULT_GIT_URL!r}  # @param {{type:"string"}}
            REPO_BRANCH = "feat/closed-loop-v6"  # @param {{type:"string"}}
            PILOT_DATASETS = "disaster_m3,crisismmd"  # @param ["disaster_m3,crisismmd", "disaster_m3", "crisismmd", "disaster_m3,crisismmd,dmd,incidents_vqa,scienceqa_mm8"]
            SEEDS = "11"  # @param ["11", "11,33,55"]
            PROTOCOLS = "P4,P3,P2,P1"  # @param {{type:"string"}}
            COLAB_FREE_TURBO = True  # @param {{type:"boolean"}}
            RESUME_COMPLETED = True  # @param {{type:"boolean"}}
            SAVE_CHECKPOINT_TO_GDRIVE = True  # @param {{type:"boolean"}}
            GDRIVE_CKPT_DIR = "MNARM_ICCV_v6_Pilot"  # @param {{type:"string"}}
            CRISISMMA_TAR_URL = "https://drive.google.com/uc?id=1wOJzIezlrH-o2LmWHtcxv8KdAKL6a7K6&export=download"  # @param {{type:"string"}}
            DMD_ARCHIVE_URL = "https://drive.google.com/uc?id=1_1Bn0dHKqZ7sk4r2mVcShoQlvgZXcPL0&export=download"  # @param {{type:"string"}}
            INCIDENTS_VQA_ARCHIVE_URL = "https://drive.google.com/uc?id=1WUMyBQ68cMkhW3ONCzvPl2W1KpV1QPO5&export=download"  # @param {{type:"string"}}
            DISASTER_M3_ARCHIVE_URL = "https://drive.google.com/uc?id=1oknnyMNKCXXK3tTrVVD4M7XAx3VzLmiO&export=download"  # @param {{type:"string"}}
            AUTO_DOWNLOAD = True  # @param {{type:"boolean"}}
            """,
            cid="v6-cell-1",
        ),
        _cell(
            """
            import concurrent.futures, importlib, os, shutil, site, subprocess, sys
            from pathlib import Path
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Enable a GPU runtime (T4/L4/A100/G4) in Colab before running V6 Fast-Pilot.")

            WS = Path("/content/mnarm_v6_ws")
            CODE_DIR = WS / "repo"
            shm_free_gb = (shutil.disk_usage("/dev/shm").free / 1e9) if Path("/dev/shm").exists() else 0.0
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            DATA_ROOT = Path("/dev/shm/mnarm_data") if shm_free_gb >= 12.0 else (WS / "data")
            IMG_DIR = Path("/dev/shm/crisismmd_v2") if (Path("/dev/shm/crisismmd_v2").is_dir() and any(Path("/dev/shm/crisismmd_v2").rglob("*.jpg"))) else (DATA_ROOT / "crisismmd_v2")
            for d in (WS, DATA_ROOT, IMG_DIR):
                d.mkdir(parents=True, exist_ok=True)
            print(f"[ENV] GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB SHM_FREE={shm_free_gb:.1f}GB DATA_ROOT={DATA_ROOT}", flush=True)

            if SAVE_CHECKPOINT_TO_GDRIVE:
                try:
                    from google.colab import drive as _drive
                except ImportError:
                    _drive = None
                if _drive is not None and not Path("/content/drive/MyDrive").is_dir():
                    _drive.mount("/content/drive", force_remount=False)
                if Path("/content/drive/MyDrive").is_dir():
                    _gd = Path("/content/drive/MyDrive") / (str(GDRIVE_CKPT_DIR).strip() or "MNARM_ICCV_v6_Pilot")
                    _gd.mkdir(parents=True, exist_ok=True)
                    (_gd / "DRIVE_MOUNT_VERIFIED_V6.txt").write_text("ok\\n", encoding="utf8")
                    print(f"[DRIVE VERIFIED] Per-protocol checkpoints -> {_gd}", flush=True)

            git_url = str(REPO_GIT_URL).strip()
            git_branch = str(REPO_BRANCH).strip() or "feat/closed-loop-v6"
            gh_tok = os.environ.get("GH_TOKEN", "").strip()
            if not gh_tok:
                try:
                    from google.colab import userdata as _cu
                    gh_tok = (_cu.get("GH_TOKEN") or "").strip()
                except Exception:
                    gh_tok = ""
            clone_url = git_url.replace("https://", f"https://{gh_tok}@", 1) if (gh_tok and git_url.startswith("https://")) else git_url

            def _git(args):
                res = subprocess.run(args, capture_output=True, text=True)
                if res.returncode != 0:
                    err = (res.stderr or res.stdout or "").strip()
                    raise RuntimeError(f"git failed: {err.replace(gh_tok, '***') if gh_tok else err}")

            if (CODE_DIR / ".git").is_dir():
                _git(["git", "-C", str(CODE_DIR), "fetch", "--depth", "1", clone_url, git_branch])
                _git(["git", "-C", str(CODE_DIR), "reset", "--hard", "FETCH_HEAD"])
                _git(["git", "-C", str(CODE_DIR), "remote", "set-url", "origin", git_url])
            else:
                if CODE_DIR.exists():
                    shutil.rmtree(CODE_DIR)
                _git(["git", "clone", "--depth", "1", "--branch", git_branch, clone_url, str(CODE_DIR)])
                _git(["git", "-C", str(CODE_DIR), "remote", "set-url", "origin", git_url])

            sel_ds = [x.strip().lower() for x in str(PILOT_DATASETS).split(",") if x.strip()]

            def _pip_fast():
                missing = []
                for mod, pkg in (
                    ("yaml", "PyYAML"), ("scipy", "scipy"),
                    ("PIL", "pillow"), ("matplotlib", "matplotlib>=3.8.0"), ("huggingface_hub", "huggingface_hub"),
                    ("hf_transfer", "hf_transfer"), ("pytest", "pytest"), ("gdown", "gdown"),
                ):
                    try:
                        importlib.import_module(mod)
                    except Exception:
                        missing.append(pkg)
                try:
                    if getattr(importlib.import_module("transformers"), "__version__", "") != "4.57.6":
                        missing.append("transformers==4.57.6")
                except Exception:
                    missing.append("transformers==4.57.6")
                if "scienceqa_mm8" in sel_ds:
                    try:
                        import datasets, pyarrow  # noqa: F401
                    except Exception:
                        missing.extend(["datasets==3.2.0", "pyarrow"])
                if missing:
                    print(f"[PIP] Installing missing packages: {missing}", flush=True)
                    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
                else:
                    print("[PIP] Reusing Colab pre-installed packages (0s wait)!", flush=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(CODE_DIR)], check=True)

            def _apt_fast():
                if any(shutil.which(b) is None for b in ("aria2c", "pigz", "unzip")) and shutil.which("apt-get"):
                    subprocess.run(["apt-get", "-qq", "update"], check=False)
                    subprocess.run(["apt-get", "-qq", "install", "-y", "aria2", "pigz", "unzip"], check=False)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1, f2 = pool.submit(_pip_fast), pool.submit(_apt_fast)
                f1.result(); f2.result()

            site.addsitedir(str(CODE_DIR / "src"))
            importlib.invalidate_caches()
            r_pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_v6_closed_loop.py"], cwd=str(CODE_DIR), text=True, capture_output=True)
            print(r_pt.stdout, end="", flush=True)
            if r_pt.returncode != 0:
                print(r_pt.stderr, flush=True)
                raise RuntimeError(f"V6 preflight pytest failed (exit={r_pt.returncode})")
            """,
            cid="v6-cell-2",
        ),
        _cell(
            """
            import concurrent.futures, html, json, os, re, shutil, site, subprocess, sys, tarfile, urllib.parse
            from pathlib import Path
            import requests

            WS = Path("/content/mnarm_v6_ws")
            CODE_DIR = WS / "repo"
            shm_free_gb = (shutil.disk_usage("/dev/shm").free / 1e9) if Path("/dev/shm").exists() else 0.0
            DATA_ROOT = Path("/dev/shm/mnarm_data") if shm_free_gb >= 12.0 else (WS / "data")
            IMG_DIR = Path("/dev/shm/crisismmd_v2") if (Path("/dev/shm/crisismmd_v2").is_dir() and any(Path("/dev/shm/crisismmd_v2").rglob("*.jpg"))) else (DATA_ROOT / "crisismmd_v2")
            site.addsitedir(str(CODE_DIR / "src"))
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

            from mnarm.data import (
                aria2_download_file, extract_archive_safe, is_disaster_m3_cache_complete,
                is_dmd_cache_complete, is_incidents_vqa_cache_complete, is_valid_binary_archive,
                prepare_disaster_m3, prepare_dmd, prepare_incidents_vqa, prepare_scienceqa_mm8,
            )

            def _prewarm_clip():
                from huggingface_hub import snapshot_download
                snapshot_download("openai/clip-vit-base-patch16", revision="57c216476eefef5ab752ec549e440a49ae4ae5f3", ignore_patterns=["*.msgpack", "*.h5", "*.ot", "tf_model*"])

            hf_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            hf_fut = hf_pool.submit(_prewarm_clip)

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
                du, ck = _resolve_drive(u)
                try:
                    return aria2_download_file(du, dst, headers=({"Cookie": ck} if ck else None), min_bytes=min_b, max_conn=16)
                except Exception:
                    dst.unlink(missing_ok=True)
                    subprocess.run([sys.executable, "-m", "gdown", "--fuzzy", u, "-O", str(dst)], check=True)
                    if not is_valid_binary_archive(dst, min_b):
                        dst.unlink(missing_ok=True)
                        raise RuntimeError(f"Invalid archive downloaded for {dst.name}")
                    return dst

            def _find_local_arc(names: tuple[str, ...], min_b: int) -> Path | None:
                roots = [Path("/content")]
                md = Path("/content/drive/MyDrive")
                if md.is_dir():
                    roots.extend([md / "mnarm_iccv_datasets", md])
                for rt in roots:
                    for nm in names:
                        p = rt / nm
                        if is_valid_binary_archive(p, min_b):
                            return p
                return None

            def _prep_ds(stem: str, url_v: str, prep_fn, chk_fn) -> Path:
                d = DATA_ROOT / stem
                if chk_fn(d):
                    return d
                arc = _find_local_arc((f"{stem}.tar", f"{stem}.tar.gz", f"{stem}.zip"), 1_000_000)
                if arc is None and url_v.strip():
                    arc = _dl_arc(url_v.strip(), Path(f"/content/{stem}_dl.tar"))
                out_d = prep_fn(d, archive_path=arc)
                if arc is not None and arc.parent == Path("/content"):
                    arc.unlink(missing_ok=True)
                return out_d

            SEL_DS = [x.strip().lower() for x in str(PILOT_DATASETS).split(",") if x.strip()]
            # Order smallest/fastest datasets FIRST so fast results back up to Drive within minutes.
            ORDER_PRIO = {"incidents_vqa": 0, "disaster_m3": 1, "dmd": 2, "scienceqa_mm8": 3, "crisismmd": 4}
            SEL_DS = sorted(dict.fromkeys(SEL_DS), key=lambda k: ORDER_PRIO.get(k, 99))
            DATASET_PATHS = {}
            for ds_k in SEL_DS:
                if ds_k == "incidents_vqa":
                    d_inc = _prep_ds("incidents_vqa", INCIDENTS_VQA_ARCHIVE_URL, prepare_incidents_vqa, is_incidents_vqa_cache_complete)
                    DATASET_PATHS["incidents_vqa"] = (d_inc, d_inc)
                elif ds_k == "disaster_m3":
                    d_m3 = _prep_ds("disaster_m3", DISASTER_M3_ARCHIVE_URL, prepare_disaster_m3, is_disaster_m3_cache_complete)
                    DATASET_PATHS["disaster_m3"] = (d_m3, d_m3)
                elif ds_k == "dmd":
                    d_dmd = _prep_ds("dmd", DMD_ARCHIVE_URL, prepare_dmd, is_dmd_cache_complete)
                    DATASET_PATHS["dmd"] = (d_dmd, d_dmd)
                elif ds_k == "scienceqa_mm8":
                    d_sqa = prepare_scienceqa_mm8(DATA_ROOT / "scienceqa_mm8")
                    DATASET_PATHS["scienceqa_mm8"] = (d_sqa, d_sqa)
                elif ds_k == "crisismmd":
                    SEQ_DIR = WS / "crisismmd_seq_inputs"; SEQ_DIR.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(CODE_DIR / "assets" / "crisismmd_contracts_json.tar.xz", mode="r:xz") as tf:
                        tf.extractall(SEQ_DIR, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
                    if (IMG_DIR / "CrisisMMD_v2.0" / "data_image").is_dir():
                        IMG_DIR = IMG_DIR / "CrisisMMD_v2.0"
                    manifest = json.loads((SEQ_DIR / "manifest.json").read_bytes())
                    req_set = {r["image"] for sp in ("train", "dev") for r in manifest["rows"][sp]}
                    has_sp = (SEQ_DIR / "splits.zip").is_file() or (IMG_DIR / "crisismmd_datasplit_all.zip").is_file()
                    if (not has_sp) or any(not (IMG_DIR / p).is_file() for p in req_set):
                        arc = _find_local_arc(("crisismmd_v2.tar", "CrisisMMD_v2.0.tar.gz", "CrisisMMD_v2.0.zip"), 100_000_000)
                        if arc is None and str(CRISISMMA_TAR_URL).strip():
                            arc = _dl_arc(str(CRISISMMA_TAR_URL), Path("/content/crisismmd_archive.dl"), min_b=100_000_000)
                        extract_archive_safe(arc, IMG_DIR)
                        if (IMG_DIR / "CrisisMMD_v2.0" / "data_image").is_dir():
                            IMG_DIR = IMG_DIR / "CrisisMMD_v2.0"
                        if arc is not None and arc.parent == Path("/content"):
                            arc.unlink(missing_ok=True)
                    if not (SEQ_DIR / "splits.zip").is_file():
                        sp_cands = [p for p in (IMG_DIR / "crisismmd_datasplit_all.zip", IMG_DIR.parent / "CrisisMMD_v2.0" / "crisismmd_datasplit_all.zip") if p.is_file()]
                        if sp_cands:
                            shutil.copy2(sp_cands[0], SEQ_DIR / "splits.zip")
                    DATASET_PATHS["crisismmd"] = (SEQ_DIR, IMG_DIR)

            hf_fut.result()
            hf_pool.shutdown(wait=True)
            print("[DATA READY - FASTEST FIRST]", list(DATASET_PATHS.keys()), flush=True)
            """,
            cid="v6-cell-3",
        ),
        _cell(
            f"""
            import json, os, shutil, site, subprocess, sys, time, zipfile
            from pathlib import Path
            import numpy as np
            import torch

            V5_REF_B16 = json.loads({v5_ref_json!r})
            WS = Path("/content/mnarm_v6_ws")
            CODE_DIR = WS / "repo"
            OUT_ROOT = WS / "outputs_iccv_v6_pilot"
            OUT_ROOT.mkdir(parents=True, exist_ok=True)
            site.addsitedir(str(CODE_DIR / "src"))

            seeds = [int(s.strip()) for s in str(SEEDS).split(",") if s.strip()]
            protos = [p.strip().upper() for p in str(PROTOCOLS).split(",") if p.strip()]
            arms = (
                ["theta0_frozen", "ranpac", "fecam", "cs2_cl", "cs2_cl_em_opcm"]
                if bool(COLAB_FREE_TURBO)
                else ["theta0_frozen", "mean", "tsvm", "opcm", "ranpac", "fecam", "cs2_cl", "cs2_cl_em_opcm", "cs2_cl_gram_only"]
            )
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            slots = 5 if vram_gb >= 85 else (3 if vram_gb >= 36 else (2 if vram_gb >= 20 else 1))
            total_target_protos = len(DATASET_PATHS) * len(seeds) * len(protos)
            print(f"[V6 PILOT] turbo={{COLAB_FREE_TURBO}} datasets={{list(DATASET_PATHS)}} seeds={{seeds}} protos={{protos}} slots={{slots}} total_protocols={{total_target_protos}}", flush=True)

            GDRIVE_DIR = Path("/content/drive/MyDrive") / (str(GDRIVE_CKPT_DIR).strip() or "MNARM_ICCV_v6_Pilot")
            CKPT_ZIP = Path("/content/ICCV_V6_CLOSED_LOOP_PILOT_RESULTS.zip")
            DRIVE_ZIP = (GDRIVE_DIR / CKPT_ZIP.name) if (SAVE_CHECKPOINT_TO_GDRIVE and Path("/content/drive/MyDrive").is_dir()) else None

            if RESUME_COMPLETED and DRIVE_ZIP is not None and DRIVE_ZIP.is_file():
                with zipfile.ZipFile(DRIVE_ZIP, "r") as zf:
                    zf.extractall(OUT_ROOT)
                print(f"[RESUMED] Restored previous V6 checkpoint from {{DRIVE_ZIP}}", flush=True)

            def _count_done_protos() -> int:
                cnt = 0
                for lk in OUT_ROOT.rglob("RUN_LOCK.json"):
                    try:
                        if json.loads(lk.read_text(encoding="utf8")).get("status") == "completed":
                            cnt += 1
                    except Exception:
                        pass
                return cnt

            def _sync_zip(tag: str = "") -> None:
                tmp = CKPT_ZIP.with_suffix(".tmp.zip")
                with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
                    for fp in sorted(OUT_ROOT.rglob("*")):
                        if fp.is_file() and not fp.name.endswith(".tmp"):
                            zf.write(fp, fp.relative_to(OUT_ROOT).as_posix())
                os.replace(tmp, CKPT_ZIP)
                if DRIVE_ZIP is not None:
                    GDRIVE_DIR.mkdir(parents=True, exist_ok=True)
                    dtmp = DRIVE_ZIP.with_suffix(".tmp.zip")
                    shutil.copy2(CKPT_ZIP, dtmp)
                    os.replace(dtmp, DRIVE_ZIP)
                if tag:
                    print(f"[DRIVE SYNC] {{tag}} -> {{DRIVE_ZIP or CKPT_ZIP}} ({{CKPT_ZIP.stat().st_size / 1e6:.2f}} MB)", flush=True)

            jobs = []
            for ds_name, (sp, ip) in DATASET_PATHS.items():
                cfg = CODE_DIR / "configs" / f"iccv_{{ds_name}}_clip_v6.yaml"
                for sd in seeds:
                    out_sub = OUT_ROOT / ds_name / f"seed_{{sd}}" / "clip_b16_v6"
                    cmd = [
                        sys.executable, "-m", "mnarm.runners.iccv_same_bank",
                        "--config", str(cfg), "--seq-inputs", str(sp), "--images", str(ip), "--out", str(out_sub),
                        "--protocols", *protos, "--seed", str(sd), "--arms-subset", *arms,
                    ]
                    if RESUME_COMPLETED:
                        cmd.append("--resume")
                    jobs.append((f"{{ds_name}}_s{{sd}}", cmd, out_sub))

            t_start = time.time()
            last_hb = t_start
            last_synced = _count_done_protos()
            active = []
            q = list(jobs)
            while q or active:
                while q and len(active) < slots:
                    lbl, cmd, out_sub = q.pop(0)
                    out_sub.mkdir(parents=True, exist_ok=True)
                    log_p = out_sub / "pilot_job.log"
                    lf = log_p.open("w", encoding="utf8")
                    env = {{**os.environ, "MNARM_ACTIVE_SLOTS": str(slots), "PYTHONUNBUFFERED": "1", "USE_TF": "0", "TF_CPP_MIN_LOG_LEVEL": "3"}}
                    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(CODE_DIR), env=env)
                    active.append((lbl, proc, lf, log_p, time.time()))
                    print(f"[START] {{lbl}} (active={{len(active)}}/{{slots}})", flush=True)
                time.sleep(5.0)
                cur_done = _count_done_protos()
                if cur_done > last_synced:
                    _sync_zip(f"per-protocol checkpoint ({{cur_done}}/{{total_target_protos}} done)")
                    last_synced = cur_done
                still = []
                for lbl, proc, lf, log_p, ts in active:
                    rc = proc.poll()
                    if rc is None:
                        still.append((lbl, proc, lf, log_p, ts))
                    else:
                        lf.close()
                        dt_m = (time.time() - ts) / 60.0
                        if rc != 0:
                            log_txt = log_p.read_text(encoding="utf8", errors="replace")[-2500:]
                            raise RuntimeError(f"Job {{lbl}} failed (exit={{rc}}):\\n{{log_txt}}")
                        print(f"[DONE] {{lbl}} ({{dt_m:.2f}} min)", flush=True)
                        cur_done = _count_done_protos()
                        _sync_zip(f"finished {{lbl}} ({{cur_done}}/{{total_target_protos}} done)")
                        last_synced = cur_done
                active = still
                now = time.time()
                if active and (now - last_hb) >= 45.0:
                    el_m = int((now - t_start) // 60)
                    el_s = int((now - t_start) % 60)
                    tail_bits = []
                    for lbl, _, _, log_p, _ in active:
                        try:
                            lns = [ln.strip() for ln in log_p.read_text(encoding="utf8", errors="replace").splitlines() if ln.strip()]
                            tail_bits.append(f"{{lbl}}: {{lns[-1][:90] if lns else 'warming up...'}}")
                        except Exception:
                            tail_bits.append(f"{{lbl}}: running")
                    print(f"[HEARTBEAT {{el_m:02d}}:{{el_s:02d}}] saved_protocols={{last_synced}}/{{total_target_protos}} | " + " ; ".join(tail_bits), flush=True)
                    last_hb = now

            _sync_zip("final complete archive")
            print(f"\\n[ALL DONE] Total wall time: {{(time.time() - t_start)/60.0:.2f}} min | Archive: {{CKPT_ZIP}}", flush=True)

            # Aggregate and print Matched V5-Ref + V6 Verdict Table
            rows_by_ds = {{}}
            parity_diffs = []
            for p_json in sorted(OUT_ROOT.rglob("ICCV_PROTOCOL_RESULTS.json")):
                d = json.loads(p_json.read_text(encoding="utf8"))
                cfg = d["config"]
                ds_k, sd_i, pr_k = cfg["dataset"], int(cfg["seed"]), cfg["protocol"]
                rows_by_ds.setdefault(ds_k, []).append((pr_k, sd_i, d))
                rk = f"{{ds_k}}:{{sd_i}}:{{pr_k}}"
                if rk in V5_REF_B16 and "theta0_frozen" in d["arms"]:
                    live_t0 = d["arms"]["theta0_frozen"]["regimes"]["zero_mnar"]["paired"]["macro_f1"] * 100.0
                    parity_diffs.append(abs(live_t0 - V5_REF_B16[rk]["t0"]))

            if parity_diffs:
                print(f"[PARITY CHECK vs V5 de16d90] theta0_frozen max_abs_diff={{max(parity_diffs):.4f}} pp | mean={{np.mean(parity_diffs):.4f}} pp (n={{len(parity_diffs)}} cells)", flush=True)

            live_specs = [
                ("CS2-CL (V6 Full — Ours)", "cs2_cl", "zero_mnar"),
                ("V6-Loss + OPCM (Ablation)", "cs2_cl_em_opcm", "zero_mnar"),
                ("V5-Loss + Gram-Fisher (Abl)", "cs2_cl_gram_only", "zero_mnar"),
                ("OPCM + CSS-CT (Live)", "opcm", "zero_mnar"),
                ("TSV-M + CSS-CT (Live)", "tsvm", "zero_mnar"),
                ("Frozen theta_0 + CSS-CT", "theta0_frozen", "zero_mnar"),
                ("RanPAC (NeurIPS'23)", "ranpac", "raw"),
                ("FeCAM (NeurIPS'23)", "fecam", "raw"),
            ]

            print("\\n=== V6 CLOSED-LOOP FAST-PILOT VERDICT (Paired Macro-F1 %, Matched Seeds x Protocols) ===")
            ds_sorted = sorted(rows_by_ds)
            hdr = f"{{'Method':30s}} | {{'All Mean':>8s}} | {{'P1/P2':>7s}} | {{'P3/P4':>7s}} | " + " | ".join(f"{{ds[:11]:>11s}}" for ds in ds_sorted)
            print(hdr)
            print("-" * len(hdr))
            for label, arm_k, reg_k in live_specs:
                per_ds, p12_all, p34_all = {{}}, [], []
                for ds_k in ds_sorted:
                    vals = []
                    for pr, sd, doc in rows_by_ds[ds_k]:
                        rg = doc["arms"].get(arm_k, {{}}).get("regimes", {{}}).get(reg_k)
                        if not rg:
                            continue
                        v = rg["paired"]["macro_f1"] * 100.0
                        vals.append(v)
                        (p12_all if pr in ("P1", "P2") else p34_all).append(v)
                    per_ds[ds_k] = float(np.mean(vals)) if vals else float("nan")
                valid = [v for v in per_ds.values() if np.isfinite(v)]
                if not valid:
                    continue
                ds_cols = " | ".join(f"{{per_ds[ds]:11.2f}}" for ds in ds_sorted)
                print(f"{{label:30s}} | {{np.mean(valid):8.2f}} | {{np.mean(p12_all) if p12_all else float('nan'):7.2f}} | {{np.mean(p34_all) if p34_all else float('nan'):7.2f}} | {{ds_cols}}")

            if bool(COLAB_FREE_TURBO):
                print("-" * len(hdr))
                for r_lbl, r_key in (("OPCM + CSS-CT [V5 Ref]", "opcm_css"), ("TSV-M + CSS-CT [V5 Ref]", "tsvm_css"), ("OPCM Raw [V5 Ref]", "opcm_raw")):
                    per_ds, p12_all, p34_all = {{}}, [], []
                    for ds_k in ds_sorted:
                        vals = []
                        for pr, sd, _ in rows_by_ds[ds_k]:
                            rk = f"{{ds_k}}:{{sd}}:{{pr}}"
                            if rk in V5_REF_B16:
                                v = V5_REF_B16[rk][r_key]
                                vals.append(v)
                                (p12_all if pr in ("P1", "P2") else p34_all).append(v)
                        per_ds[ds_k] = float(np.mean(vals)) if vals else float("nan")
                    valid = [v for v in per_ds.values() if np.isfinite(v)]
                    if valid:
                        ds_cols = " | ".join(f"{{per_ds[ds]:11.2f}}" for ds in ds_sorted)
                        print(f"{{r_lbl:30s}} | {{np.mean(valid):8.2f}} | {{np.mean(p12_all) if p12_all else float('nan'):7.2f}} | {{np.mean(p34_all) if p34_all else float('nan'):7.2f}} | {{ds_cols}}")

            if AUTO_DOWNLOAD:
                try:
                    from google.colab import files as colab_files
                    colab_files.download(str(CKPT_ZIP))
                except Exception as exc_dl:
                    print(f"[INFO] Browser auto-download skipped ({{exc_dl}}); results saved at {{DRIVE_ZIP or CKPT_ZIP}}", flush=True)
            """,
            cid="v6-cell-4",
        ),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    raw = json.dumps(nb, indent=2, ensure_ascii=False) + "\n"
    if "$" in raw:
        raise AssertionError("Forbidden dollar character detected in V6 Fast-Pilot notebook")
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(raw, encoding="utf8")
    return out_nb


if __name__ == "__main__":
    p = build_v6_pilot_notebook()
    print("Wrote", p)
