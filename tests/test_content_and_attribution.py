"""Regression tests for scientific identity, subset scoring, attribution and pinned transfers."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from mnarm.data.archive_ops import hf_lfs_batch_download
from mnarm.data.crisismmd import assert_zero_split_overlap
from mnarm.data.replay_and_hashes import cluster_by_identity
from mnarm.eval.label_disagreement import evaluate_unseen_image_content
from mnarm.runners.iccv_uid_and_ckpt import compute_factorial_contrasts


def test_exact_content_connects_distinct_paths_transitively():
    rows = [dict(uid=str(i), group_id=str(i), image=f"{i}.jpg", text_sha256=str(i), image_sha256=d)
            for i, d in enumerate(("a", "a", "b"))]
    rows[2]["group_id"] = rows[1]["group_id"]
    assert len(cluster_by_identity(rows)) == 1
    with pytest.raises(ValueError, match="image_sha256=1"):
        assert_zero_split_overlap({"fit": rows[:1], "cal": rows[1:]}, official_eval_splits=True)
    audit = assert_zero_split_overlap({"train": rows[:1], "dev": rows[1:]}, official_eval_splits=True)
    assert audit["dev_train_image_sha256_overlap"] == 1


def test_overlap_sensitivity_uses_same_fixed_class_denominator_and_predictions():
    rows = [dict(uid="duplicate", label=1), dict(uid="clean", label=0)]
    preds = {"mean:raw": {"paired": [1, 0]}}
    got = evaluate_unseen_image_content(preds, rows, ["duplicate"], [0, 1])
    assert got["support_by_class"] == {"0": 1, "1": 0}
    assert got["arms"]["mean:raw"]["paired"]["macro_f1"] == 0.5
    assert got["n_excluded"] == 1
    assert evaluate_unseen_image_content(preds, rows, ["duplicate", "clean"], [0, 1])["arms"]["mean:raw"]["paired"]["macro_f1"] is None
    with pytest.raises(ValueError, match="Unaligned"):
        evaluate_unseen_image_content({"mean:raw": {"paired": [1]}}, rows, [], [0, 1])


def test_raw_factorial_separates_weight_readout_and_interaction():
    def arm(raw, css):
        return {"regimes": {r: {view: {"macro_f1": v} for view in ("text", "image", "paired")}
                            for r, v in (("raw", raw), ("zero_mnar", css))}}
    fc = compute_factorial_contrasts({"tsvm": arm(.4, .6), "mean": arm(.3, .6)}, {})
    assert fc["readout_css_minus_raw"]["mean"]["paired_f1"] == .3
    assert fc["merge_gain_under_css_ct"]["paired_f1"] == 0
    assert fc["interaction_css_minus_raw_by_view"]["image"] == -.1
    assert compute_factorial_contrasts({}, {})["interaction_css_minus_raw_by_view"]["paired"] is None


def test_pinned_hub_ignores_corrupt_same_size_cache_and_incomplete_aria(tmp_path, monkeypatch):
    import mnarm.data.archive_ops as ops
    data = b"verified"
    rev = "1" * 40
    git_oid = hashlib.sha1(b"blob 8" + bytes([0]) + data).hexdigest()
    digest = hashlib.sha256(data).hexdigest()
    meta = {"sha": rev, "siblings": [{"rfilename": "meta", "size": 8, "blobId": git_oid},
                                     {"rfilename": "image", "lfs": {"size": 8, "sha256": digest}}]}
    def fetch(req, **kw):
        if "/api/" in req.full_url:
            assert f"/revision/{rev}?" in req.full_url
            return io.BytesIO(json.dumps(meta).encode())
        assert f"/resolve/{rev}/" in req.full_url
        return io.BytesIO(data)
    monkeypatch.setattr(ops.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(ops, "_lfs_batch_resolve", lambda *a, **kw: {})
    monkeypatch.setattr(ops.shutil, "which", lambda *_: "aria2c")
    def partial(cmd, **kw):
        from pathlib import Path
        directory = Path(cmd[1].split("=", 1)[1]).parent
        (directory / "0").write_bytes(b"wrong!!!")
        (directory / "1").write_bytes(b"v")
    monkeypatch.setattr(ops.subprocess, "run", partial)
    (tmp_path / "image").write_bytes(b"oldCACHE")
    hf_lfs_batch_download("org/repo", rev, ["meta", "image"], tmp_path)
    assert (tmp_path / "meta").read_bytes() == (tmp_path / "image").read_bytes() == data


def test_pilot_forwards_all_partition_parameters(monkeypatch, tmp_path):
    from mnarm.runners import pilot_f1
    captured = {}
    def loader(*args, **options):
        captured.update(options)
        return {}
    monkeypatch.setattr(pilot_f1, "load_crisismmd_contracts", loader)
    pilot_f1.load_pilot_contract(dict(seed=22, split_seed=33, class_order_seed=44, mnar_missing_rate=.5),
                                 tmp_path, tmp_path, "P3")
    assert captured == dict(allow_test=False, seed=22, split_seed=33, class_order_seed=44, mnar_missing_rate=.5)


def test_failed_transport_never_publishes_large_partial(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from mnarm.data import archive_ops as archive

    out = tmp_path / "input.zip"
    out.write_bytes(b"old incomplete cache" * 64)
    before = out.read_bytes()

    def failed_aria(urls, staged, **kwargs):
        staged.write_bytes(b"x" * 1024)
        return 18

    def failed_curl(cmd, **kwargs):
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"y" * 1024)
        return SimpleNamespace(returncode=18)

    def short_response(*args, **kwargs):
        stream = io.BytesIO(b"z" * 1024)
        stream.headers = {"Content-Length": "2048"}
        return stream

    monkeypatch.setattr(archive.shutil, "which", lambda cmd: cmd)
    monkeypatch.setattr(archive, "_aria2_single_pass", failed_aria)
    monkeypatch.setattr(archive.subprocess, "run", failed_curl)
    monkeypatch.setattr(archive.urllib.request, "urlopen", short_response)
    with pytest.raises(RuntimeError, match="Incomplete download"):
        archive.aria2_download_file("https://example.org/input.zip", out)
    assert out.read_bytes() == before
    assert not out.with_suffix(".zip.sha256").exists()


def test_scienceqa_rejects_substituted_decodable_png(tmp_path):
    from PIL import Image
    from mnarm.core.io import sha256_file
    from mnarm.data.dataset_inventory import is_scienceqa_cache_complete, write_scienceqa_inventory

    image = tmp_path / "a.png"
    Image.new("RGB", (8, 8), "red").save(image)
    row = {"uid": "1", "label": 0, "group_id": "1", "text": "q",
           "image_rel": image.name, "image_sha256": sha256_file(image)}
    (tmp_path / "scienceqa_mm8.jsonl").write_text(json.dumps(row), encoding="utf8")
    assert write_scienceqa_inventory(tmp_path, 1, {"0": 1}).is_file()
    assert is_scienceqa_cache_complete(tmp_path)
    Image.new("RGB", (8, 8), "blue").save(image)
    assert not is_scienceqa_cache_complete(tmp_path)
