"""PGM arms inside the Same-Bank runner (mock VLM)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.mock_pipeline import build_mock_pipeline

VARIANTS = {
    "pgm_plain": {"use_eps": False, "use_gamma": False},
    "pgm_full": {},
    "pgm_no_eps": {"use_eps": False},
    "pgm_tower": {"group_by": "tower"},
}


def _cfg() -> dict:
    return {
        "schema": "mnarm-config-v1", "experiment": "test_pgm", "dataset": "crisismmd", "protocol": "P4",
        "allow_test": False, "backbone": "clip_b16", "model_id": "mock", "seed": 11, "deterministic": True,
        "device": "cpu", "use_amp": False, "lora_rank": 4, "lora_alpha": 8, "epochs": 1,
        "effective_batch_size": 4, "micro_batch_size": 4, "eval_batch_size": 8, "lr": 1e-3,
        "weight_decay": 0.0, "max_cached_images": 100, "workers": 1, "shrinkage": None,
        "include_mg_clip": False, "include_pgm": True, "pgm_variants": VARIANTS,
        "arms_subset": ["theta0_frozen", "opcm", *VARIANTS],
    }


def test_pgm_arms_run_and_plain_variant_equals_opcm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mnarm.runners import iccv_same_bank as sb_mod

    seq_dir, img_dir, vlm_cls, _ = build_mock_pipeline(tmp_path)
    monkeypatch.setattr(sb_mod, "MultimodalVLM", vlm_cls)
    out = tmp_path / "out"
    sb_mod.run_iccv_same_bank(_cfg(), seq_dir, img_dir, out, protocols=["P4", "P3"])
    for proto in ("p4", "p3"):
        res = json.loads((out / f"clip_b16_{proto}" / "ICCV_PROTOCOL_RESULTS.json").read_text(encoding="utf8"))
        arms = res["arms"]
        assert set(arms) == {"theta0_frozen", "opcm", *VARIANTS}
        f1 = lambda a: arms[a]["regimes"]["zero_mnar"]["paired"]["macro_f1"]
        assert abs(f1("pgm_plain") - f1("opcm")) < 1e-9
        assert arms["pgm_full"]["pgm_spec"]["use_eps"] is True
        assert arms["pgm_no_eps"]["pgm_spec"]["use_eps"] is False
        tr = arms["pgm_full"]["pgm_trace"]
        assert tr and all("alphas" in r for rows in tr.values() for r in rows)
        assert arms["pgm_tower"]["pgm_trace"]


def test_unknown_pgm_variant_name_is_rejected() -> None:
    from mnarm.runners.pgm_arms import pgm_variants

    with pytest.raises(ValueError, match="must start with 'pgm_'"):
        pgm_variants({"include_pgm": True, "pgm_variants": {"bad": {}}})
    assert pgm_variants({"include_pgm": False}) == {}


def test_ablation_summary_over_pipeline_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from mnarm.runners import iccv_same_bank as sb_mod
    from mnarm.runners import pgm_ablation as ab

    seq_dir, img_dir, vlm_cls, _ = build_mock_pipeline(tmp_path)
    monkeypatch.setattr(sb_mod, "MultimodalVLM", vlm_cls)
    out = tmp_path / "out" / "seed11"
    sb_mod.run_iccv_same_bank(_cfg(), seq_dir, img_dir, out, protocols=["P4", "P3"])
    rows = ab.summarise(ab.collect(tmp_path / "out"))
    by = {r["arm"]: r for r in rows}
    assert {"theta0_frozen", "opcm", *VARIANTS} <= set(by)
    assert by["opcm"]["paired_f1_minus_opcm"] is None
    assert abs(by["pgm_plain"]["paired_f1_minus_opcm"]) < 1e-9
    assert by["pgm_full"]["n_cells"] == 2
    monkeypatch.setattr("sys.argv", ["pgm_ablation", "--out", str(tmp_path / "out"), "--summarize-only"])
    ab.main()
    assert "pgm_full" in capsys.readouterr().out
    assert (tmp_path / "out" / "PGM_ABLATION.csv").is_file() and (tmp_path / "out" / "PGM_ABLATION.md").is_file()
