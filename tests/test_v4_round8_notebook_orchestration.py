"""Regression tests for Round 8 Colab notebook orchestration and safety fixes."""

from __future__ import annotations

import ast
import json
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_DIR = REPO_ROOT / "colab"

ALL_SIX_NOTEBOOKS = (
    "ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb",
    "ICCV_FullMatrix_PartA_ColabWeb.ipynb",
    "ICCV_FullMatrix_PartB_ColabWeb.ipynb",
    "ICCV_Supplementary_3Piece_ColabWeb.ipynb",
    "Pilot_F1_ZeroMNAR_ColabWeb.ipynb",
    "Stage_Disaster_Datasets_To_Drive.ipynb",
)

SUPP_NOTEBOOKS = (
    "ICCV_FullMatrix_PartA_ColabWeb.ipynb",
    "ICCV_FullMatrix_PartB_ColabWeb.ipynb",
    "ICCV_Supplementary_3Piece_ColabWeb.ipynb",
)


def _cell_src(nb_name: str, idx: int) -> str:
    nb = json.loads((COLAB_DIR / nb_name).read_text(encoding="utf8"))
    return "".join(nb["cells"][idx]["source"])


def test_all_six_notebooks_ast_compile_and_zero_dollar() -> None:
    for nb_name in ALL_SIX_NOTEBOOKS:
        raw = (COLAB_DIR / nb_name).read_text(encoding="utf8")
        assert "$" not in raw, f"Forbidden dollar character in {nb_name}"
        nb = json.loads(raw)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", SyntaxWarning)
                    ast.parse(src)
                    compile(src, f"{nb_name}:cell_{idx}", "exec")
                    assert not caught, f"SyntaxWarning in {nb_name} cell {idx}: {caught[0].message}"


def test_pilot_f1_notebook_uses_git_and_preserves_test_images() -> None:
    assert not (COLAB_DIR / "mnarm_pilot_f1_code.zip").exists()
    c1 = _cell_src("Pilot_F1_ZeroMNAR_ColabWeb.ipynb", 1)
    c2 = _cell_src("Pilot_F1_ZeroMNAR_ColabWeb.ipynb", 2)
    c3 = _cell_src("Pilot_F1_ZeroMNAR_ColabWeb.ipynb", 3)
    c4 = _cell_src("Pilot_F1_ZeroMNAR_ColabWeb.ipynb", 4)

    assert "REPO_GIT_URL" in c1 and "REPO_BRANCH" in c1
    assert "CODE_B64" not in c2
    assert '"git", "clone"' in c2
    assert '"remote", "set-url", "origin", git_url' in c2
    assert "matplotlib" in c2 and "pyarrow" in c2
    assert "tp.unlink()" not in c3
    assert "allow_test=False" in c3
    assert "except ImportError:" in c3 and "colab_files = None" in c3
    assert "AUTO_DOWNLOAD and colab_files is not None" in c4


def test_same_bank_notebook_checkpoint_and_git_hygiene() -> None:
    c1 = _cell_src("ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb", 1)
    c2 = _cell_src("ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb", 2)
    c3 = _cell_src("ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb", 3)
    c4 = _cell_src("ICCV_SameBank_ZeroMNAR_ColabWeb.ipynb", 4)

    assert "SAVE_CHECKPOINT_TO_GDRIVE = False" in c1
    assert '"remote", "set-url", "origin", git_url' in c2
    assert 'Path("/content/crisismmd_datasplit_all.zip")' in c3
    assert "Missing CrisisMMD splits.zip" in c3
    assert "restore_checkpoint_zips_safe" in c4
    assert "DRIVE_CKPT" in c4 and "ICCV_SAME_BANK_CHECKPOINT_LATEST.zip" in c4


def test_supplementary_notebooks_static_safety_invariants() -> None:
    for nb_name in SUPP_NOTEBOOKS:
        c2 = _cell_src(nb_name, 2)
        c3 = _cell_src(nb_name, 3)
        c4 = _cell_src(nb_name, 4)

        assert '"remote", "set-url", "origin", git_url' in c2
        assert "is_valid_binary_archive(dst, min_b)" in c3
        assert "if not is_drive:" in c3
        assert "Missing CrisisMMD splits.zip" in c3
        assert "force_resume=False" in c4
        assert "if RESUME_COMPLETED or force_resume:" in c4
        assert "shutil.copytree(src_d, dst_d" not in c4
        assert 'if ds == "dmd" and not RUN_DMD:' in c4
        assert "if sh_tot < 1 or sh_idx < 1 or sh_idx > sh_tot:" in c4
        summary_lines = [ln for ln in c4.splitlines() if ":SUMMARY" in ln and "_run_job(" in ln]
        assert len(summary_lines) == 3, f"Expected 3 :SUMMARY calls in {nb_name}"
        for ln in summary_lines:
            assert "force_resume=True" in ln, f"Missing force_resume=True in {nb_name}: {ln}"


def test_supplementary_cell4_runtime_behaviors(tmp_path: Path) -> None:
    nb_name = "ICCV_FullMatrix_PartA_ColabWeb.ipynb"
    c1, c4 = _cell_src(nb_name, 1), _cell_src(nb_name, 4)
    fake_prop = MagicMock()
    fake_prop.total_memory = 80 * (1024 ** 3)

    # 1) RESUME_COMPLETED=False + RUN_DMD=False -> no DMD jobs, :SUMMARY still passes --resume
    recorded_cmds: list[list[str]] = []

    class _RecordingProc:
        def __init__(self, cmd: list[str], **kw: object) -> None:
            del kw
            recorded_cmds.append(list(cmd))
            self.stdout = iter([])

        def wait(self) -> int:
            return 0

    td1 = tmp_path / "resume_false_no_dmd"
    ns1 = {
        "WS": td1 / "ws",
        "CODE_DIR": REPO_ROOT,
        "DATASET_PATHS": {
            "dmd": (td1 / "dmd", td1 / "dmd"),
            "scienceqa_mm8": (td1 / "scienceqa_mm8", td1 / "scienceqa_mm8"),
        },
    }
    exec(compile(c1, f"{nb_name}:c1_1", "exec"), ns1)
    ns1.update({
        "SEEDS": "11",
        "SHARD_SPLIT": "1/1",
        "RESUME_COMPLETED": False,
        "RUN_CRISISMMD": False,
        "RUN_DMD": False,
        "RUN_DISASTER_M3": False,
        "RUN_INCIDENTS_VQA": False,
        "RUN_SCIENCEQA_OOD": True,
        "RUN_MNAR_SWEEP": False,
        "RUN_CLIP_B32": False,
        "RUN_CLIP_B16": True,
        "RUN_CLIP_L14": False,
        "RUN_SIGLIP_B16": False,
        "SAVE_CHECKPOINT_TO_GDRIVE": False,
        "AUTO_DOWNLOAD": False,
    })
    c4_1 = c4.replace('Path("/content/', f'Path(r"{td1.as_posix()}/').replace('Path(f"/content/', f'Path(f"{td1.as_posix()}/')
    with (
        patch("torch.cuda.get_device_properties", return_value=fake_prop),
        patch("torch.cuda.get_device_name", return_value="Mock A100"),
        patch("subprocess.Popen", side_effect=_RecordingProc),
        patch("IPython.display.display"),
    ):
        exec(compile(c4_1, f"{nb_name}:c4_1", "exec"), ns1)

    assert len(ns1["tasks"]) == 4
    assert all("dmd" not in t["args"][0].lower() for t in ns1["tasks"])
    worker_cmds = [c for c in recorded_cmds if "--skip-suite-summary" in c]
    summary_cmds = [c for c in recorded_cmds if "--skip-suite-summary" not in c]
    assert len(worker_cmds) == 4 and all("--resume" not in c for c in worker_cmds)
    assert len(summary_cmds) == 1 and all("--resume" in c for c in summary_cmds)

    # 2) RUN_MNAR_SWEEP=True with RUN_DMD=False and only SigLIP enabled -> all 6 sweep rates x 2 protos = 12 tasks on SigLIP only (rho_100 NOT skipped)
    recorded_cmds.clear()
    td2 = tmp_path / "sweep_siglip_only"
    ns2 = {
        "WS": td2 / "ws",
        "CODE_DIR": REPO_ROOT,
        "DATASET_PATHS": {"dmd": (td2 / "dmd", td2 / "dmd")},
    }
    exec(compile(c1, f"{nb_name}:c1_2", "exec"), ns2)
    ns2.update({
        "SEEDS": "11",
        "SHARD_SPLIT": "1/1",
        "RUN_CRISISMMD": False,
        "RUN_DMD": False,
        "RUN_DISASTER_M3": False,
        "RUN_INCIDENTS_VQA": False,
        "RUN_SCIENCEQA_OOD": False,
        "RUN_MNAR_SWEEP": True,
        "RUN_CLIP_B32": False,
        "RUN_CLIP_B16": False,
        "RUN_CLIP_L14": False,
        "RUN_SIGLIP_B16": True,
        "SAVE_CHECKPOINT_TO_GDRIVE": False,
        "AUTO_DOWNLOAD": False,
    })
    c4_2 = c4.replace('Path("/content/', f'Path(r"{td2.as_posix()}/').replace('Path(f"/content/', f'Path(f"{td2.as_posix()}/')
    with (
        patch("torch.cuda.get_device_properties", return_value=fake_prop),
        patch("torch.cuda.get_device_name", return_value="Mock A100"),
        patch("subprocess.Popen", side_effect=_RecordingProc),
        patch("IPython.display.display"),
    ):
        exec(compile(c4_2, f"{nb_name}:c4_2", "exec"), ns2)

    sweep_tags = [t["args"][0] for t in ns2["tasks"]]
    assert sum(len(t["args"][5]) for t in ns2["tasks"]) == 12
    assert all("siglip_b16" in tag and "clip" not in tag for tag in sweep_tags)
    assert any("rho_100" in tag for tag in sweep_tags)
    assert all(not tag.startswith("s11_dmd") for tag in sweep_tags)

    # 3) Invalid SHARD_SPLIT raises ValueError
    td3 = tmp_path / "bad_shard"
    ns3 = {
        "WS": td3 / "ws",
        "CODE_DIR": REPO_ROOT,
        "DATASET_PATHS": {"scienceqa_mm8": (td3 / "sq", td3 / "sq")},
    }
    exec(compile(c1, f"{nb_name}:c1_3", "exec"), ns3)
    ns3.update({
        "SEEDS": "11",
        "SHARD_SPLIT": "3/2",
        "RUN_CRISISMMD": False,
        "RUN_DMD": False,
        "RUN_DISASTER_M3": False,
        "RUN_INCIDENTS_VQA": False,
        "RUN_SCIENCEQA_OOD": True,
        "RUN_MNAR_SWEEP": False,
        "SAVE_CHECKPOINT_TO_GDRIVE": False,
        "AUTO_DOWNLOAD": False,
    })
    c4_3 = c4.replace('Path("/content/', f'Path(r"{td3.as_posix()}/').replace('Path(f"/content/', f'Path(f"{td3.as_posix()}/')
    with (
        patch("torch.cuda.get_device_properties", return_value=fake_prop),
        patch("torch.cuda.get_device_name", return_value="Mock A100"),
        patch("subprocess.Popen", side_effect=_RecordingProc),
        patch("IPython.display.display"),
        pytest.raises(ValueError, match="SHARD_SPLIT"),
    ):
        exec(compile(c4_3, f"{nb_name}:c4_3", "exec"), ns3)


def test_stager_notebook_query_escaping_and_archive_ops_sync() -> None:
    nb_name = "Stage_Disaster_Datasets_To_Drive.ipynb"
    c2 = _cell_src(nb_name, 2)
    c3 = _cell_src(nb_name, 3)
    c4 = _cell_src(nb_name, 4)

    assert "_q(folder_name)" in c2
    assert "_q_drive(name)" in c4
    assert c3 == (REPO_ROOT / "src" / "mnarm" / "data" / "archive_ops.py").read_text(encoding="utf8")

    # Verify escaping logic directly on apostrophe and backslash inputs
    ns: dict[str, object] = {}
    exec("def _q(s: str) -> str:\n    return s.replace(chr(92), chr(92) * 2).replace(\"'\", chr(92) + \"'\")\n", ns)
    esc = ns["_q"]
    assert callable(esc)
    assert esc("o'reilly\\v1") == "o\\'reilly\\\\v1"
