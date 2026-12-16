"""Build minimal clean Colab Web notebook for Pilot F1 (dev-only, 0 D_cal labels)."""

from __future__ import annotations

import ast
import json
import textwrap
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "colab" / "Pilot_F1_ZeroMNAR_ColabWeb.ipynb"
DEFAULT_GIT_URL = ""

CRISISMMA_HF_REV = "10a5626ba112ab9c50369c473a2062bcf205d708"


def _cell(src: str, kind: str = "code", cid: str = "") -> dict:
    clean = textwrap.dedent(src).lstrip("\n")
    if kind == "markdown":
        return {"id": cid, "cell_type": "markdown", "metadata": {}, "source": clean.splitlines(keepends=True)}
    return {"id": cid, "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": clean.splitlines(keepends=True)}


def build() -> None:
    cells = [
        _cell(
            """
            # CrisisMMD P1-P4 Suite — Zero-D_cal, Zero-Exemplar H_ZERO-MNAR (dev-Only)

            Runs `std_ce` + `l_mnar` with `SelfNormalizedBayesTransportHead` (`0` `D_cal` labels, `0` exemplars) across **CrisisMMD `P4`, `P3`, `P2`, `P1` (`dev` only)**:
            1. Installs clean `mnarm` package and runs full `pytest -v` preflight gate FIRST.
            2. Fetches/reuses CrisisMMD `train` + `dev` images (already cached in `/dev/shm` if rerunning in a live session).
            3. Runs `mnarm.runners.crisismmd_p1_p4` concurrently for CLIP and SigLIP (single shared VLM per backbone across all protocols).
            4. Displays `CRISISMMD_P1_P4_*_SUMMARY.md`, per-protocol reports, and downloads `CRISISMMD_P1_P4_DEV_RESULTS.zip`.
            """,
            kind="markdown",
            cid="pf1-cell-0",
        ),
        _cell(
            f"""
            #@title Configuration {{ display-mode: "form" }}
            REPO_GIT_URL = {DEFAULT_GIT_URL!r}  # @param {{type:"string"}}
            REPO_BRANCH = "main"  # @param {{type:"string"}}
            RUN_CLIP = True  # @param {{type:"boolean"}}
            RUN_SIGLIP = True  # @param {{type:"boolean"}}
            PARALLEL_BACKBONES = True  # @param {{type:"boolean"}}
            RUN_P4 = True  # @param {{type:"boolean"}}
            RUN_P3 = True  # @param {{type:"boolean"}}
            RUN_P2 = True  # @param {{type:"boolean"}}
            RUN_P1 = True  # @param {{type:"boolean"}}
            INCLUDE_LMNAR_ON_P1_P2 = False  # @param {{type:"boolean"}}
            RESUME_COMPLETED = True  # @param {{type:"boolean"}}
            MOUNT_DRIVE = False  # @param {{type:"boolean"}}
            DRIVE_CONTRACTS_PATH = ""  # @param {{type:"string"}}
            A2Z_INPUTS_URL = ""  # @param {{type:"string"}}
            CRISISMMA_TAR_URL = ""  # @param {{type:"string"}}
            AUTO_DOWNLOAD = True  # @param {{type:"boolean"}}
            """,
            cid="pf1-cell-1",
        ),
        _cell(
            """
            import concurrent.futures, importlib, os, shutil, site, subprocess, sys
            from pathlib import Path
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("Enable GPU runtime in Colab before executing CrisisMMD P1-P4.")

            WS = Path("/content/mnarm_ws")
            CODE_DIR = WS / "repo"
            OUT_DIR = WS / "outputs_p1_p4"
            IMG_DIR = Path("/dev/shm/crisismmd_v2") if Path("/dev/shm").exists() else (WS / "crisismmd_v2")
            for d in (WS, OUT_DIR, IMG_DIR):
                d.mkdir(parents=True, exist_ok=True)

            git_url = str(REPO_GIT_URL).strip() or os.environ.get("MNARM_REPO_URL", "").strip()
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
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "sentencepiece==0.2.2", "datasets==3.2.0", "pyarrow", "PyYAML", "scipy", "pillow", "matplotlib>=3.8.0", "huggingface_hub", "pytest", "wheel", "gdown"], check=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(CODE_DIR)], check=True)

            def _apt_deps():
                need_bins = [b for b in ("aria2c", "pigz", "unzip") if shutil.which(b) is None]
                if need_bins and shutil.which("apt-get"):
                    subprocess.run(["apt-get", "-qq", "update"], check=False)
                    subprocess.run(["apt-get", "-qq", "install", "-y", "aria2", "pigz", "unzip"], check=False)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_pip_deps)
                f2 = pool.submit(_apt_deps)
                f1.result()
                f2.result()

            site.addsitedir(str(CODE_DIR / "src"))
            importlib.invalidate_caches()
            from sentencepiece import sentencepiece_model_pb2 as _sp_pb2_chk  # fail fast if protobuf/sentencepiece mismatch
            del _sp_pb2_chk
            import mnarm
            print("[IMPORT OK]", mnarm.__file__, "| aria2c=", shutil.which("aria2c"), "| pigz=", shutil.which("pigz"), flush=True)
            print("[PREFLIGHT] Running pytest gate before any GPU experiment...", flush=True)
            subprocess.run([sys.executable, "-m", "pytest", "-v"], cwd=str(CODE_DIR), check=True)
            """,
            cid="pf1-cell-2",
        ),
        _cell(
            f"""
            import concurrent.futures, importlib, json, shutil, site, subprocess, sys, time, urllib.parse, zipfile
            from pathlib import Path
            import requests
            try:
                from google.colab import files as colab_files
            except ImportError:
                colab_files = None

            WS = Path("/content/mnarm_ws")
            CODE_DIR = WS / "repo"
            IMG_DIR = Path("/dev/shm/crisismmd_v2") if Path("/dev/shm").exists() else (WS / "crisismmd_v2")
            IMG_DIR.mkdir(parents=True, exist_ok=True)
            site.addsitedir(str(CODE_DIR / "src"))
            importlib.invalidate_caches()
            from mnarm.data import extract_contracts_from_a2z_zip

            LOCAL_CANDIDATES = [
                Path("/content/crisismmd_p1_p4_contracts.zip"),
                Path("/content/JCMIL_A2Z_INPUTS.zip"),
                Path("/content/crisismmd_contracts_dl.zip"),
            ]
            for cand in LOCAL_CANDIDATES:
                if cand.is_file() and not zipfile.is_zipfile(cand):
                    print(f"[WARN] Removing invalid/corrupt cached file {{cand}} (size={{cand.stat().st_size}} B)", flush=True)
                    cand.unlink()

            CONTRACTS_ZIP = next((p for p in LOCAL_CANDIDATES if p.is_file() and zipfile.is_zipfile(p)), None)
            if CONTRACTS_ZIP is None and MOUNT_DRIVE:
                from google.colab import drive as colab_drive
                colab_drive.mount("/content/drive")
                drive_cands = []
                if str(DRIVE_CONTRACTS_PATH).strip():
                    drive_cands.append(Path(str(DRIVE_CONTRACTS_PATH).strip()))
                drive_cands.extend([
                    Path("/content/drive/MyDrive/jcmil_benchmark_v1/JCMIL_A2Z_INPUTS.zip"),
                    Path("/content/drive/MyDrive/crisismmd_p1_p4_contracts.zip"),
                ])
                CONTRACTS_ZIP = next((p for p in drive_cands if p.is_file() and zipfile.is_zipfile(p)), None)

            if CONTRACTS_ZIP is None and str(A2Z_INPUTS_URL).strip():
                url_in = str(A2Z_INPUTS_URL).strip()
                dst_dl = Path("/content/crisismmd_contracts_dl.zip")
                host_in = urllib.parse.urlparse(url_in).netloc.lower()
                is_drive = "drive" in host_in and host_in.endswith("google.com")
                is_direct_drive = is_drive and "confirm=t" in url_in
                if (is_direct_drive or not is_drive) and shutil.which("aria2c"):
                    subprocess.run(["aria2c", "-x16", "-s16", "-k1M", "--allow-overwrite=true", url_in, "-d", "/content", "-o", dst_dl.name], check=False)
                if not dst_dl.is_file() or not zipfile.is_zipfile(dst_dl):
                    dst_dl.unlink(missing_ok=True)
                    if is_drive:
                        subprocess.run([sys.executable, "-m", "gdown", "--fuzzy", url_in, "-O", str(dst_dl)], check=True)
                    else:
                        subprocess.run(["curl", "-fL", url_in, "-o", str(dst_dl)], check=True)
                CONTRACTS_ZIP = dst_dl

            if CONTRACTS_ZIP is None:
                if colab_files is None:
                    raise RuntimeError("Provide A2Z_INPUTS_URL, MOUNT_DRIVE=True, or local /content/crisismmd_p1_p4_contracts.zip.")
                print("Upload lightweight crisismmd_p1_p4_contracts.zip (~5.8 MB) or full JCMIL_A2Z_INPUTS.zip:")
                up = colab_files.upload()
                if not up:
                    raise RuntimeError("No contract ZIP uploaded.")
                nm, blob = next(iter(up.items()))
                dst_up = Path("/content") / Path(nm).name
                dst_up.write_bytes(blob)
                CONTRACTS_ZIP = dst_up

            if not CONTRACTS_ZIP.is_file() or not zipfile.is_zipfile(CONTRACTS_ZIP):
                sz = CONTRACTS_ZIP.stat().st_size if CONTRACTS_ZIP.is_file() else 0
                head = b""
                if CONTRACTS_ZIP.is_file():
                    with CONTRACTS_ZIP.open("rb") as fh:
                        head = fh.read(120)
                    if CONTRACTS_ZIP.parent == Path("/content"):
                        CONTRACTS_ZIP.unlink()
                print(f"[ERROR] Invalid ZIP {{CONTRACTS_ZIP}}: size={{sz}} B, head={{head!r}}", flush=True)
                raise RuntimeError("Contracts file is not a valid ZIP; upload crisismmd_p1_p4_contracts.zip (~5.8 MB) or set MOUNT_DRIVE=True.")

            SEQ_DIR = extract_contracts_from_a2z_zip(CONTRACTS_ZIP, WS / "crisismmd_seq_inputs")
            manifest = json.loads((SEQ_DIR / "manifest.json").read_bytes())
            # Fetch ONLY train and dev images (strict zero test touch in Pilot F1)
            if (IMG_DIR / "CrisisMMD_v2.0" / "data_image").is_dir():
                IMG_DIR = IMG_DIR / "CrisisMMD_v2.0"

            req_set = {{r["image"] for sp in ("train", "dev") for r in manifest["rows"][sp]}}
            need_tar = any(not (IMG_DIR / p).is_file() for p in req_set)
            if need_tar:
                tar_cands = [Path("/content/crisismmd_v2.tar"), Path("/content/CrisisMMD_v2.0.tar.gz"), Path("/content/CrisisMMD_v2.0.zip")]
                for p in tar_cands:
                    if p.is_file() and p.stat().st_size <= 100_000_000:
                        p.unlink(missing_ok=True)
                if MOUNT_DRIVE:
                    from google.colab import drive as colab_drive
                    colab_drive.mount("/content/drive")
                    tar_cands.extend([
                        Path("/content/drive/MyDrive/CrisisMMD_v2.0.tar.gz"),
                        Path("/content/drive/MyDrive/jcmil_benchmark_v1/CrisisMMD_v2.0.tar.gz"),
                    ])
                tar_path = next((p for p in tar_cands if p.is_file() and p.stat().st_size > 100_000_000), None)
                tar_url = str(CRISISMMA_TAR_URL).strip()
                if tar_path is None and tar_url:
                    if shutil.which("aria2c") is None and shutil.which("apt-get"):
                        subprocess.run(["apt-get", "-qq", "update"], check=False)
                        subprocess.run(["apt-get", "-qq", "install", "-y", "aria2", "pigz"], check=False)
                    dl_tar = Path("/content/CrisisMMD_v2.0.tar.gz")
                    print("[ARIA2] Downloading CrisisMMD_v2.0.tar.gz (16 streams)...", flush=True)
                    if shutil.which("aria2c"):
                        subprocess.run(["aria2c", "-x16", "-s16", "-k1M", "--allow-overwrite=true", tar_url, "-d", "/content", "-o", dl_tar.name], check=False)
                    if not dl_tar.is_file() or dl_tar.stat().st_size <= 100_000_000:
                        dl_tar.unlink(missing_ok=True)
                        host_t = urllib.parse.urlparse(tar_url).netloc.lower()
                        if "drive" in host_t and host_t.endswith("google.com"):
                            subprocess.run([sys.executable, "-m", "gdown", "--fuzzy", tar_url, "-O", str(dl_tar)], check=True)
                        else:
                            subprocess.run(["curl", "-fL", tar_url, "-o", str(dl_tar)], check=True)
                    if dl_tar.is_file() and dl_tar.stat().st_size > 100_000_000:
                        tar_path = dl_tar
                elif tar_path is None and not tar_url:
                    print("[INFO] CRISISMMA_TAR_URL is empty -> falling back to HF per-file download. Set CRISISMMA_TAR_URL in Cell 1 and re-run Cell 1 for ~25s aria2c download.", flush=True)

                if tar_path is not None:
                    print(f"[EXTRACT] Extracting {{tar_path}} -> {{IMG_DIR}}...", flush=True)
                    with tar_path.open("rb") as fh_m:
                        magic = fh_m.read(4)
                    if zipfile.is_zipfile(tar_path):
                        subprocess.run(["unzip", "-q", "-o", str(tar_path), "-d", str(IMG_DIR)], check=True)
                    elif magic[:2] == b"\\x1f\\x8b":
                        if shutil.which("pigz"):
                            subprocess.run(["tar", "-I", "pigz", "-xf", str(tar_path), "-C", str(IMG_DIR)], check=True)
                        else:
                            subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(IMG_DIR)], check=True)
                    else:
                        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(IMG_DIR)], check=True)
                    if tar_path.parent == Path("/content"):
                        tar_path.unlink(missing_ok=True)
                    if (IMG_DIR / "CrisisMMD_v2.0" / "data_image").is_dir():
                        IMG_DIR = IMG_DIR / "CrisisMMD_v2.0"

            test_only = {{r["image"] for r in manifest["rows"]["test"]}} - req_set
            n_test_disk = sum(1 for rel_t in test_only if (IMG_DIR / rel_t).is_file())
            if n_test_disk:
                print(f"[ISOLATION] Kept {{n_test_disk}} test-only image files untouched on disk; Pilot F1 loader runs with allow_test=False.", flush=True)

            req_imgs = sorted(p for p in req_set if not (IMG_DIR / p).is_file())
            if req_imgs:
                print(f"[HF DOWNLOAD] Fetching {{len(req_imgs)}} train/dev CrisisMMD images from pinned QCRI/CrisisMMD commit...", flush=True)
                session = requests.Session()
                adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
                session.mount("https://", adapter)
                session.mount("http://", adapter)

                def _fetch(rel_p):
                    dst = IMG_DIR / rel_p
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(dst.name + ".partial")
                    url = "https://huggingface.co/datasets/QCRI/CrisisMMD/resolve/{CRISISMMA_HF_REV}/" + urllib.parse.quote(rel_p, safe="/")
                    for attempt in range(5):
                        try:
                            r = session.get(url, timeout=(20, 60))
                            if r.status_code == 429 or r.status_code >= 500:
                                if attempt == 4:
                                    r.raise_for_status()
                                delay = r.headers.get("Retry-After", "")
                                time.sleep(min(60, max(2, int(delay) if delay.isdigit() else 2 * (2 ** attempt))))
                                continue
                            r.raise_for_status()
                            tmp.write_bytes(r.content)
                            tmp.replace(dst)
                            return
                        except (requests.Timeout, requests.ConnectionError):
                            if attempt == 4:
                                raise
                            time.sleep(min(60, 2 * (2 ** attempt)))
                    raise RuntimeError(f"Exhausted retries downloading {{rel_p}}")

                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    futures = [pool.submit(_fetch, p) for p in req_imgs]
                    for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                        fut.result()
                        if idx % 500 == 0 or idx == len(futures):
                            print(f"[HF DOWNLOAD] {{idx}}/{{len(futures)}} train/dev images ready", flush=True)
            print("[DATA READY] train/dev images verified:", len(manifest["rows"]["train"]) + len(manifest["rows"]["dev"]))
            """,
            cid="pf1-cell-3",
        ),
        _cell(
            """
            import concurrent.futures, os, threading, zipfile
            from collections import deque
            import torch
            from IPython.display import Markdown, display
            try:
                from google.colab import files as colab_files
            except ImportError:
                colab_files = None

            OUT_DIR = WS / "outputs_p1_p4"
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            run_env = {**os.environ, "PYTHONPATH": str(CODE_DIR / "src") + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
            print_lock = threading.Lock()
            sel_protos = [p for flag, p in ((RUN_P4, "P4"), (RUN_P3, "P3"), (RUN_P2, "P2"), (RUN_P1, "P1")) if flag]
            if not sel_protos:
                raise RuntimeError("Enable at least one of RUN_P4, RUN_P3, RUN_P2, RUN_P1.")

            def _run_job(tag, cfg_rel, out_sub, bb_name):
                out_path = OUT_DIR / out_sub
                out_path.mkdir(parents=True, exist_ok=True)
                log_path = OUT_DIR / f"{out_sub}.log"
                cmd = [
                    sys.executable, "-u", "-m", "mnarm.runners.crisismmd_p1_p4",
                    "--config", str(CODE_DIR / cfg_rel),
                    "--seq-inputs", str(SEQ_DIR), "--images", str(IMG_DIR),
                    "--out", str(out_path), "--protocols", *sel_protos,
                ]
                if INCLUDE_LMNAR_ON_P1_P2:
                    cmd.append("--include-lmnar-p1-p2")
                if RESUME_COMPLETED:
                    cmd.append("--resume")
                tail = deque(maxlen=40)
                with log_path.open("w", encoding="utf8") as lf:
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=run_env)
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        lf.write(line)
                        tail.append(line.rstrip("\\n"))
                        with print_lock:
                            print(f"[{tag}] {line}", end="", flush=True)
                    rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"{tag} failed (exit={rc}). Last 40 log lines:\\n" + "\\n".join(tail))
                return out_sub, bb_name

            jobs = []
            if RUN_CLIP:
                jobs.append(("CLIP", "configs/crisismmd_p1_p4_clip.yaml", "clip_p1_p4", "clip_b16"))
            if RUN_SIGLIP:
                jobs.append(("SIGLIP", "configs/crisismmd_p1_p4_siglip.yaml", "siglip_p1_p4", "siglip_b16"))

            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            if PARALLEL_BACKBONES and len(jobs) > 1 and vram_gb >= 23.0:
                print(f"[PARALLEL] Running {', '.join(j[0] for j in jobs)} ({','.join(sel_protos)}) concurrently on {vram_gb:.1f} GB GPU", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                    for fut in [pool.submit(_run_job, *j) for j in jobs]:
                        fut.result()
            else:
                for j in jobs:
                    _run_job(*j)

            for _, _, out_sub, bb_name in jobs:
                sum_md = OUT_DIR / out_sub / f"CRISISMMD_P1_P4_{bb_name}_SUMMARY.md"
                if sum_md.is_file():
                    display(Markdown(sum_md.read_text(encoding="utf8")))

            RES_ZIP = Path("/content/CRISISMMD_P1_P4_DEV_RESULTS.zip")
            with zipfile.ZipFile(RES_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for fp in sorted(OUT_DIR.rglob("*")):
                    if fp.is_file():
                        zout.write(fp, fp.relative_to(OUT_DIR).as_posix())
            print("[PACKAGED]", RES_ZIP, RES_ZIP.stat().st_size, "bytes")
            if AUTO_DOWNLOAD and colab_files is not None:
                colab_files.download(str(RES_ZIP))
            """,
            cid="pf1-cell-4",
        ),
    ]
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }
    nb_json = json.dumps(nb, indent=2, ensure_ascii=False)
    if "$" in nb_json:
        raise AssertionError("Forbidden dollar character in Pilot F1 Colab notebook")
    for idx, c in enumerate(cells):
        if c["cell_type"] == "code":
            src_str = "".join(c["source"])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", SyntaxWarning)
                ast.parse(src_str)
                compile(src_str, f"{OUT_NB.name}:cell_{idx}", "exec")
                if w:
                    raise SyntaxError(f"SyntaxWarning in cell {idx}: {w[0].message}")
    OUT_NB.write_text(nb_json, encoding="utf8")
    print(f"Built {OUT_NB} ({len(nb_json)} B)")


if __name__ == "__main__":
    build()
