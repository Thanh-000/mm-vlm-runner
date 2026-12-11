"""Build standalone Colab Web notebook for the V6 Closed-Loop CS2-CL Fast-Pilot (runs on T4/L4/A100/G4)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "colab" / "ICCV_V6_ClosedLoop_FastPilot_ColabWeb.ipynb"
DEFAULT_GIT_URL = "https://github.com/Thanh-000/mm-vlm-runner.git"


def _cell(src: str, kind: str = "code", cid: str = "") -> dict:
    clean = textwrap.dedent(src).lstrip("\n")
    if kind == "markdown":
        return {"id": cid, "cell_type": "markdown", "metadata": {}, "source": clean.splitlines(keepends=True)}
    return {"id": cid, "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": clean.splitlines(keepends=True)}


def build_v6_pilot_notebook(out_nb: Path = OUT_NB) -> Path:
    cells = [
        _cell(
            """
            # ICCV V6 Fast-Pilot — Closed-Loop Second-Order Continual Learning (`CS2-CL`)

            Validates **`CS2-CL` (V6)** head-to-head against **`Frozen theta_0 + CSS-CT`**, **`OPCM + CSS-CT` (V5)**, **`TSV-M + CSS-CT`**, **`RanPAC` (NeurIPS'23)**, and **`FeCAM` (NeurIPS'23)** plus a built-in **2x2 Factorial Ablation** (`cs2_cl` vs `cs2_cl_em_opcm` vs `cs2_cl_gram_only` vs `opcm`) on the exact same split contracts:
            - **Default Fast-Pilot (~10–15 min on ANY GPU: L4 / T4 / A100 / G4):** `CrisisMMD` + `DisasterM3` × `CLIP-B/16` × `3 Seeds [11, 33, 55]` × `4 Protocols [P4, P3, P2, P1]` (`24` cells).
            - **1-Click Full 5-Dataset Main Table (~22–28 min on A100/G4):** Switch `PILOT_DATASETS` to `"crisismmd,disaster_m3,dmd,incidents_vqa,scienceqa_mm8"` (`60` cells).
            - **100% Isolated from V5:** Clones `REPO_BRANCH = "feat/closed-loop-v6"` and saves checkpoints to `MyDrive/MNARM_ICCV_v6_Pilot` (never touches `feat/author-parity-v5` or `MNARM_ICCV_v5_Ckpt`).
            """,
            kind="markdown",
            cid="v6-cell-0",
        ),
        _cell(
            f"""
            #@title V6 Closed-Loop Fast-Pilot Configuration {{ display-mode: "form" }}
            REPO_GIT_URL = {DEFAULT_GIT_URL!r}  # @param {{type:"string"}}
            REPO_BRANCH = "feat/closed-loop-v6"  # @param {{type:"string"}}
            PILOT_DATASETS = "crisismmd,disaster_m3"  # @param ["crisismmd,disaster_m3", "crisismmd,disaster_m3,dmd,incidents_vqa,scienceqa_mm8"]
            SEEDS = "11,33,55"  # @param {{type:"string"}}
            PROTOCOLS = "P4,P3,P2,P1"  # @param {{type:"string"}}
            ARMS_SUBSET = "theta0_frozen,mean,tsvm,opcm,ranpac,fecam,cs2_cl,cs2_cl_em_opcm,cs2_cl_gram_only"  # @param {{type:"string"}}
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
            print(f"[ENV] GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB SHM_FREE={shm_free_gb:.1f}GB", flush=True)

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
                    print(f"[DRIVE VERIFIED] -> {_gd}", flush=True)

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

            def _pip():
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "sentencepiece==0.2.2", "datasets==3.2.0", "pyarrow", "PyYAML", "scipy", "pillow", "matplotlib>=3.8.0", "huggingface_hub", "hf_transfer", "pytest", "wheel", "gdown"], check=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(CODE_DIR)], check=True)

            def _apt():
                if any(shutil.which(b) is None for b in ("aria2c", "pigz", "unzip")) and shutil.which("apt-get"):
                    subprocess.run(["apt-get", "-qq", "update"], check=False)
                    subprocess.run(["apt-get", "-qq", "install", "-y", "aria2", "pigz", "unzip"], check=False)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1, f2 = pool.submit(_pip), pool.submit(_apt)
                f1.result(); f2.result()

            site.addsitedir(str(CODE_DIR / "src"))
            importlib.invalidate_caches()
            r_pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_anonymity_and_clean_code.py", "tests/test_v6_closed_loop.py"], cwd=str(CODE_DIR), text=True, capture_output=True)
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
            DATASET_PATHS = {}
            if "crisismmd" in SEL_DS:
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
            if "disaster_m3" in SEL_DS:
                d_m3 = _prep_ds("disaster_m3", DISASTER_M3_ARCHIVE_URL, prepare_disaster_m3, is_disaster_m3_cache_complete)
                DATASET_PATHS["disaster_m3"] = (d_m3, d_m3)
            if "dmd" in SEL_DS:
                d_dmd = _prep_ds("dmd", DMD_ARCHIVE_URL, prepare_dmd, is_dmd_cache_complete)
                DATASET_PATHS["dmd"] = (d_dmd, d_dmd)
            if "incidents_vqa" in SEL_DS:
                d_inc = _prep_ds("incidents_vqa", INCIDENTS_VQA_ARCHIVE_URL, prepare_incidents_vqa, is_incidents_vqa_cache_complete)
                DATASET_PATHS["incidents_vqa"] = (d_inc, d_inc)
            if "scienceqa_mm8" in SEL_DS:
                d_sqa = prepare_scienceqa_mm8(DATA_ROOT / "scienceqa_mm8")
                DATASET_PATHS["scienceqa_mm8"] = (d_sqa, d_sqa)

            hf_fut.result()
            hf_pool.shutdown(wait=True)
            print("[DATA READY]", {k: str(v[1]) for k, v in DATASET_PATHS.items()}, flush=True)
            """,
            cid="v6-cell-3",
        ),
        _cell(
            """
            import json, os, shutil, site, subprocess, sys, time, zipfile
            from pathlib import Path
            import numpy as np
            import torch

            WS = Path("/content/mnarm_v6_ws")
            CODE_DIR = WS / "repo"
            OUT_ROOT = WS / "outputs_iccv_v6_pilot"
            OUT_ROOT.mkdir(parents=True, exist_ok=True)
            site.addsitedir(str(CODE_DIR / "src"))

            seeds = [int(s.strip()) for s in str(SEEDS).split(",") if s.strip()]
            protos = [p.strip().upper() for p in str(PROTOCOLS).split(",") if p.strip()]
            arms = [a.strip() for a in str(ARMS_SUBSET).split(",") if a.strip()]
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            slots = 5 if vram_gb >= 85 else (3 if vram_gb >= 36 else (2 if vram_gb >= 20 else 1))
            print(f"[V6 PILOT] datasets={list(DATASET_PATHS)} seeds={seeds} protos={protos} slots={slots} arms={arms}", flush=True)

            GDRIVE_DIR = Path("/content/drive/MyDrive") / (str(GDRIVE_CKPT_DIR).strip() or "MNARM_ICCV_v6_Pilot")
            CKPT_ZIP = Path("/content/ICCV_V6_CLOSED_LOOP_PILOT_RESULTS.zip")
            DRIVE_ZIP = (GDRIVE_DIR / CKPT_ZIP.name) if (SAVE_CHECKPOINT_TO_GDRIVE and Path("/content/drive/MyDrive").is_dir()) else None

            if RESUME_COMPLETED and DRIVE_ZIP is not None and DRIVE_ZIP.is_file():
                with zipfile.ZipFile(DRIVE_ZIP, "r") as zf:
                    zf.extractall(OUT_ROOT)
                print(f"[RESUMED] Extracted previous V6 pilot checkpoint from {DRIVE_ZIP}", flush=True)

            def _sync_zip():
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

            jobs = []
            for ds_name, (sp, ip) in DATASET_PATHS.items():
                cfg = CODE_DIR / "configs" / f"iccv_{ds_name}_clip_v6.yaml"
                for sd in seeds:
                    out_sub = OUT_ROOT / ds_name / f"seed_{sd}" / "clip_b16_v6"
                    cmd = [
                        sys.executable, "-m", "mnarm.runners.iccv_same_bank",
                        "--config", str(cfg), "--seq-inputs", str(sp), "--images", str(ip), "--out", str(out_sub),
                        "--protocols", *protos, "--seed", str(sd), "--arms-subset", *arms,
                    ]
                    if RESUME_COMPLETED:
                        cmd.append("--resume")
                    jobs.append((f"{ds_name}_s{sd}", cmd, out_sub))

            t_start = time.time()
            active = []
            q = list(jobs)
            while q or active:
                while q and len(active) < slots:
                    lbl, cmd, out_sub = q.pop(0)
                    out_sub.mkdir(parents=True, exist_ok=True)
                    lf = (out_sub / "pilot_job.log").open("w", encoding="utf8")
                    env = {**os.environ, "MNARM_ACTIVE_SLOTS": str(slots), "PYTHONUNBUFFERED": "1"}
                    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(CODE_DIR), env=env)
                    active.append((lbl, proc, lf, time.time()))
                    print(f"[START] {lbl} (active={len(active)}/{slots})", flush=True)
                time.sleep(5.0)
                still = []
                for lbl, proc, lf, ts in active:
                    rc = proc.poll()
                    if rc is None:
                        still.append((lbl, proc, lf, ts))
                    else:
                        lf.close()
                        dt_m = (time.time() - ts) / 60.0
                        if rc != 0:
                            log_txt = (Path(lf.name)).read_text(encoding="utf8", errors="replace")[-2000:]
                            raise RuntimeError(f"Job {lbl} failed (exit={rc}):\\n{log_txt}")
                        print(f"[DONE] {lbl} ({dt_m:.2f} min)", flush=True)
                        _sync_zip()
                active = still

            _sync_zip()
            print(f"\\n[ALL DONE] Total wall time: {(time.time() - t_start)/60.0:.2f} min | Archive: {CKPT_ZIP}", flush=True)

            # Aggregate and print 2x2 Factorial + SOTA Verdict Table
            rows_by_ds = {}
            for p_json in sorted(OUT_ROOT.rglob("ICCV_PROTOCOL_RESULTS.json")):
                d = json.loads(p_json.read_text(encoding="utf8"))
                cfg = d["config"]
                rows_by_ds.setdefault(cfg["dataset"], []).append((cfg["protocol"], int(cfg["seed"]), d))

            compare_specs = [
                ("CS2-CL (V6 Full — Ours)", "cs2_cl", "zero_mnar"),
                ("V6-Loss + OPCM (Ablation)", "cs2_cl_em_opcm", "zero_mnar"),
                ("V5-Loss + Gram-Fisher (Abl)", "cs2_cl_gram_only", "zero_mnar"),
                ("OPCM + CSS-CT (V5 Ref)", "opcm", "zero_mnar"),
                ("TSV-M + CSS-CT (V5 Ref)", "tsvm", "zero_mnar"),
                ("Frozen theta_0 + CSS-CT", "theta0_frozen", "zero_mnar"),
                ("OPCM (Raw Weight-Only)", "opcm", "raw"),
                ("RanPAC (NeurIPS'23)", "ranpac", "raw"),
                ("FeCAM (NeurIPS'23)", "fecam", "raw"),
            ]

            print("\\n=== V6 CLOSED-LOOP FAST-PILOT VERDICT (Paired Macro-F1 %, Mean over Seeds x Protocols) ===")
            hdr = f"{'Method':30s} | {'All Mean':>8s} | {'P1/P2':>7s} | {'P3/P4':>7s} | {'Text':>6s} | {'Image':>6s} | {'bECE':>6s} | " + " | ".join(f"{ds[:10]:>10s}" for ds in sorted(rows_by_ds))
            print(hdr)
            print("-" * len(hdr))
            for label, arm_k, reg_k in compare_specs:
                per_ds, p12_all, p34_all, txt_all, img_all, bece_all = {}, [], [], [], [], []
                for ds_k, items in sorted(rows_by_ds.items()):
                    vals = []
                    for pr, sd, doc in items:
                        rg = doc["arms"].get(arm_k, {}).get("regimes", {}).get(reg_k)
                        if not rg:
                            continue
                        v = rg["paired"]["macro_f1"] * 100.0
                        vals.append(v)
                        (p12_all if pr in ("P1", "P2") else p34_all).append(v)
                        txt_all.append(rg["text"]["macro_f1"] * 100.0)
                        img_all.append(rg["image"]["macro_f1"] * 100.0)
                        if rg["paired"].get("balanced_ece") is not None:
                            bece_all.append(rg["paired"]["balanced_ece"] * 100.0)
                    per_ds[ds_k] = float(np.mean(vals)) if vals else float("nan")
                valid_ds = [v for v in per_ds.values() if np.isfinite(v)]
                if not valid_ds:
                    continue
                ds_cols = " | ".join(f"{per_ds[ds]:10.2f}" for ds in sorted(rows_by_ds))
                print(f"{label:30s} | {np.mean(valid_ds):8.2f} | {np.mean(p12_all) if p12_all else float('nan'):7.2f} | {np.mean(p34_all) if p34_all else float('nan'):7.2f} | {np.mean(txt_all):6.2f} | {np.mean(img_all):6.2f} | {np.mean(bece_all) if bece_all else float('nan'):6.2f} | {ds_cols}")

            if AUTO_DOWNLOAD:
                try:
                    from google.colab import files as colab_files
                    colab_files.download(str(CKPT_ZIP))
                except Exception as exc_dl:
                    print(f"[INFO] Browser auto-download skipped ({exc_dl}); results saved at {DRIVE_ZIP or CKPT_ZIP}", flush=True)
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
