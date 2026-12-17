"""Regression checks for masked RebQ inputs and CrisisMMD annotation alignment."""

import zipfile

import pytest
from PIL import Image

from mnarm.data.crisismmd import _read_crisismmd_tsv_texts, uid_hash
from mnarm.methods.rebq_trainer import rebq_collate_fn
from mnarm.runners.iccv_rebq_baseline import _build_rebq_items


def test_rebq_hidden_views_and_lazy_loading(tmp_path):
    path = tmp_path / "visible.png"
    records = [{"uid": uid, "label": 1, "mask": mask} for uid, mask in
               (("t", ["text"]), ("i", ["image"]), ("p", ["text", "image"]))]
    lookup = {"t": {"text": "only", "image": "absent.jpg"}, "i": {"image": path},
              "p": {"text": "both", "image": path}}
    items = _build_rebq_items(records, lookup, {1: 0})
    assert "image" not in items[0] and "image_path" not in items[0] and "text" not in items[1]
    Image.new("RGB", (13, 7)).save(path)
    batch = rebq_collate_fn(items, lambda **kw: kw, training=True)
    assert batch["missing_types"] == [2, 1, 0, 3, 4]
    assert batch["inputs"]["text"] == ["only", "", "both", "", "both"]
    imgs = batch["inputs"]["images"]
    assert imgs[0].size == imgs[-1].size == (384, 384)
    assert imgs[0].tobytes() == imgs[-1].tobytes()
    assert imgs[1].size == (13, 7)
    path.unlink()
    text_only = [{**items[2], "missing_type": 2}]
    assert rebq_collate_fn(text_only, lambda **kw: kw, False)["inputs"]["images"][0].size == (384, 384)
    with pytest.raises(ValueError, match="observation mask"):
        _build_rebq_items([{**records[0], "mask": []}], lookup, {1: 0})


def test_crisismmd_checks_uid_path_and_independent_labels(tmp_path):
    archive = tmp_path / "splits.zip"
    uid = uid_hash("a", "b")
    ref = {"sample_id": uid, "image": "im", "label": 0, "label_text": 1, "label_image": 0}

    def write(n):
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("task_humanitarian_text_img_dev.tsv",
                       "tweet_id\timage_id\ttweet_text\timage\tlabel\tlabel_text\tlabel_image\n"
                       + "a\tb\tpost\tim\tnot_humanitarian\tother_relevant_information\tnot_humanitarian\n" * n)

    write(1)
    assert _read_crisismmd_tsv_texts(archive, "dev", [ref]) == {uid: "post"}
    for key, val in (("image", "wrong"), ("label", 1), ("label_text", 0), ("label_image", 1)):
        with pytest.raises(ValueError, match="mismatch"):
            _read_crisismmd_tsv_texts(archive, "dev", [{**ref, key: val}])
    for n in (0, 2):
        write(n)
        with pytest.raises(ValueError, match="UID"):
            _read_crisismmd_tsv_texts(archive, "dev", [ref])


def test_rebq_retries_overflow_before_advancing_schedule(monkeypatch):
    from types import SimpleNamespace

    import torch

    from mnarm.methods.rebq_trainer import train_rebq_stage

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vilt_model = torch.nn.Linear(1, 2, bias=False)
            torch.nn.init.zeros_(self.vilt_model.weight)
            self.cfg = SimpleNamespace(betas=(0.9, 0.999), eps=1e-8, warmup_ratio=0.0,
                                       max_length=40, freeze_logits=True)
            self.calls = []

        def process_task_count(self, task_id):
            assert task_id == 0

        def vilt_processor(self, **kwargs):
            return kwargs["text"]

        def forward(self, batch):
            self.calls.append(batch["inputs"])
            return {"logits": self.vilt_model(torch.ones(1, 1)), "labels": batch["labels"]}

    items = [{"missing_type": 2, "text": str(i), "label": i} for i in range(2)]
    kwargs = dict(task_id=0, valid_class_range=(0, 2), epochs=1, batch_size=1, lr=0.01, seed=11, use_amp=False)
    ref, retry = TinyModel(), TinyModel()
    train_rebq_stage(ref, items, **kwargs)
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    monkeypatch.setattr(torch.amp, "GradScaler", lambda *args, **kwargs: scaler)
    retry.vilt_model.weight.register_hook(
        lambda grad: torch.full_like(grad, float("inf")) if len(retry.calls) == 1 else grad)
    trace = train_rebq_stage(retry, items, **kwargs)
    assert retry.calls == [ref.calls[0], *ref.calls]
    assert trace["amp_overflow_retries"] == 1 and trace["optimizer_steps"] == 2
    torch.testing.assert_close(ref.vilt_model.weight, retry.vilt_model.weight)


def test_runner_imports_in_fresh_interpreter():
    # Pytest collection may preload mnarm.eval and conceal circular package imports.
    import subprocess
    import sys
    from pathlib import Path

    subprocess.run([sys.executable, "-m", "mnarm.runners.iccv_same_bank", "--help"],
                   cwd=Path(__file__).resolve().parents[1] / "src", check=True, timeout=120)


def test_closed_loop_recipe_changes_invalidate_resume_and_comparison():
    from mnarm.core.determinism import comparison_mismatches, compute_run_fingerprint
    from mnarm.core.recipe import V6_DEFAULTS, method_freeze
    from mnarm.data.replay_and_hashes import is_resume_config_and_lock_valid

    cfg = {"recipe_version": "v6", "seed": 11}
    assert method_freeze(cfg) == "same-bank-v6"
    fingerprint = compute_run_fingerprint(cfg)
    assert fingerprint == compute_run_fingerprint({**cfg, **V6_DEFAULTS})
    for key, v in V6_DEFAULTS.items():
        changed = {**cfg, key: v + 0.1}
        assert fingerprint != compute_run_fingerprint(changed)
        assert comparison_mismatches([{"config": cfg}, {"config": changed}]) == [key]
        assert not is_resume_config_and_lock_valid(cfg, changed)
    assert compute_run_fingerprint({}) != compute_run_fingerprint({"include_cs2_cl_v6": True})
    rebq = {"backbone": "vilt_b32_rebq"}
    assert compute_run_fingerprint(rebq) != compute_run_fingerprint({**rebq, "rebq_alpha": 0.2})
