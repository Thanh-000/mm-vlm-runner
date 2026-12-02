"""Round-5 verification tests: stream difficulty separation, 2x2 factorial contrasts, DiD bootstrap, & disagreement stratification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from mnarm.data import PreprocessedTensorStore, load_benchmark_contracts
from mnarm.eval import (
    eval_classification_metrics,
    evaluate_predictions_by_disagreement,
    holm_bonferroni_adjust,
    paired_bootstrap_interaction_diff,
)
from mnarm.runners.iccv_factorial_audit import audit_crisismmd_streams_and_labels
from mnarm.runners.iccv_same_bank import _is_v21_valid, run_single_protocol_same_bank
from mnarm.runners.iccv_supp_fmt import aggregate_within_stream_contrasts
from tests.test_v4_hygiene_and_controls import _DummyVLMForV4


def test_crisismmd_p3_stream_difficulty_fixed_order_and_disagreement_counts() -> None:
    repo = Path(__file__).resolve().parents[1]
    tar_p = repo / "assets" / "crisismmd_contracts_json.tar.xz"
    out = audit_crisismmd_streams_and_labels(tar_p, seeds=(11, 22, 33, 44, 55))

    coupled_txt = [(r["seed"], r["text_only"], r["paired"]) for r in out["coupled_p3_streams"]]
    assert coupled_txt == [(11, 11256, 730), (22, 9801, 2185), (33, 6918, 5068), (44, 7770, 4216), (55, 2030, 9956)]
    for r in out["fixed_order_p3_streams"]:
        assert (r["class_order_seed"], r["text_only"], r["paired"]) == (11, 11256, 730)

    dis = out["dev_label_disagreement"]
    assert (dis["n_dev"], dis["n_text_diff_joint"], dis["n_image_diff_joint"], dis["n_text_diff_image"]) == (2237, 628, 611, 1239)
    assert dis["dev_support_by_class"]["7"] == 4
    assert len(out["event_overlap"]["shared_events"]) == 7 and out["event_overlap"]["unseen_dev_events"] == []


def test_per_class_support_tp_fp_fn_did_bootstrap_and_disagreement_stratifier() -> None:
    # 1. per_class_support, tp, fp, fn
    logits = torch.tensor([[5.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    y = torch.tensor([0, 1, 1])
    m = eval_classification_metrics(logits, y, [0, 1])
    assert m["per_class_support"] == {"0": 1, "1": 2}
    assert m["per_class_tp"] == {"0": 1, "1": 1}
    assert m["per_class_fp"] == {"0": 1, "1": 0}
    assert m["per_class_fn"] == {"0": 0, "1": 1}

    # 2. DiD interaction bootstrap with fixed_trained_models_row_resample estimand
    a1 = torch.tensor([[5.0, 0.0]] * 10 + [[0.0, 5.0]] * 10)  # F1 = 1.0
    a0 = torch.tensor([[5.0, 0.0]] * 10 + [[5.0, 0.0]] * 10)  # all pred 0 -> binary skewed
    b1 = torch.tensor([[5.0, 0.0]] * 5 + [[0.0, 5.0]] * 5 + [[0.0, 5.0]] * 10)
    b0 = torch.tensor([[5.0, 0.0]] * 5 + [[0.0, 5.0]] * 5 + [[5.0, 0.0]] * 5 + [[0.0, 5.0]] * 5)
    y2 = torch.tensor([0] * 10 + [1] * 10)
    did = paired_bootstrap_interaction_diff(a1, a0, b1, b0, y2, [0, 1], n_resamples=99, seed=11)
    assert did["estimand"] == "fixed_trained_models_row_resample"
    assert did["ci95_low"] <= did["delta_macro_f1"] <= did["ci95_high"]
    adj = holm_bonferroni_adjust({"did": did})
    assert adj["did"]["estimand"] == "fixed_trained_models_row_resample" and "p_value_holm" in adj["did"]

    # 3. CPU disagreement stratification (joint vs label_image when image_disagree)
    eval_rows = [{"uid": f"u{i}", "label": 0 if i < 2 else 1} for i in range(4)]
    mod_lbls = {
        "u0": {"label": 0, "label_text": 0, "label_image": 0},
        "u1": {"label": 0, "label_text": 0, "label_image": 1},  # image disagrees with joint, image says 1
        "u2": {"label": 1, "label_text": 1, "label_image": 1},
        "u3": {"label": 1, "label_text": 0, "label_image": 0},  # image & text both disagree
    }
    preds = {"tsvm:zero_mnar": {"image": [0, 1, 1, 0], "text": [0, 0, 1, 0], "paired": [0, 0, 1, 1]}}
    strat = evaluate_predictions_by_disagreement(preds, eval_rows, mod_lbls, [0, 1])
    assert (strat["counts"]["n_total"], strat["counts"]["n_text_disagree"], strat["counts"]["n_image_disagree"], strat["counts"]["n_cross_annotator_disagree"]) == (4, 1, 2, 1)
    img_dis = strat["arms"]["tsvm:zero_mnar"]["image_disagree"]
    assert img_dis["n"] == 2 and img_dis["accuracy"] == 0.0 and img_dis["acc_vs_label_image"] == 1.0


def test_arms_subset_uid_preds_factorial_contrasts_and_p1_na(tmp_path: Path) -> None:
    class _MiniSubVLM(_DummyVLMForV4):
        def __init__(self, dim: int = 8) -> None:
            super().__init__(dim)
            self.rank, self.alpha = 2, 4

        @torch.no_grad()
        def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
            return torch.eye(self.embed_dim)[: len(prompts)]

        @torch.no_grad()
        def encode_prompts_current(self, prompts: list[str]) -> torch.Tensor:
            return self.encode_prompts(prompts)

        def apply_dense_delta(self, delta: dict[str, torch.Tensor]) -> None:
            self.zero_lora()
            with torch.no_grad():
                for k, m in self.qv_modules.items():
                    w0 = self.base_qv_weights[k]
                    m.base.weight.copy_(w0 + delta[k] if k in delta else w0)

        def extract_lora_delta(self, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {k: m.scale * (state[f"{k}.lora_b"] @ state[f"{k}.lora_a"]) for k, m in self.qv_modules.items() if f"{k}.lora_a" in state}

    syn_dir = tmp_path / "sqa_sub"
    (syn_dir / "images").mkdir(parents=True)
    rows = []
    for c in range(8):
        for i in range(6):
            rel = f"images/{c}_{i}.png"
            Image.new("RGB", (8, 8), color=((c * 37 + i) % 255, 80, 140)).save(syn_dir / rel)
            rows.append(json.dumps({"uid": f"sq:{c}_{i}", "group_id": f"sg:{c}_{i}", "label": c, "text": f"cls {c} {i}", "image_rel": rel}))
    (syn_dir / "scienceqa_mm8.jsonl").write_text("\n".join(rows) + "\n", encoding="utf8")

    vlm = _MiniSubVLM(8)
    for proto, exp_zs_status in (("P1", "not_applicable_completed_paired"), ("P4", "active")):
        cfg = {
            "dataset": "scienceqa_mm8", "backbone": "clip_b16", "model_id": "dummy/clip", "revision": None,
            "protocol": proto, "seed": 11, "split_seed": 11, "class_order_seed": 11, "mnar_missing_rate": 1.0,
            "lora_rank": 2, "lora_alpha": 4, "epochs": 1, "effective_batch_size": 4, "micro_batch_size": 4,
            "eval_batch_size": 4, "lr": 1e-3, "weight_decay": 0.0, "use_amp": False, "deterministic": True,
            "include_mg_clip": False, "device": "cpu", "arms_subset": ["tsvm", "mean", "opcm", "pal_rls", "theta0_frozen"], "save_checkpoints": True,
        }
        ds0 = load_benchmark_contracts("scienceqa_mm8", syn_dir, syn_dir, proto, allow_test=False, seed=11, mnar_missing_rate=1.0)
        store = PreprocessedTensorStore(ds0["lookup"], vlm)
        out_d = tmp_path / f"out_{proto}"
        res = run_single_protocol_same_bank(cfg, syn_dir, syn_dir, out_d, vlm, vlm.encode_prompts(ds0["orig_prompts"]), vlm.encode_prompts(ds0["unseen_prompts"]), store, {})
        assert set(res["arms"]) == set(cfg["arms_subset"])
        uid_doc = json.loads((out_d / "UID_PREDICTIONS_dev.json").read_bytes())
        expected = {f"{arm}:{reg}" for arm, arm_rec in res["arms"].items() for reg in arm_rec["regimes"]}
        assert set(uid_doc["predictions"]) == expected
        assert len(set(uid_doc["uids"])) == len(uid_doc["labels"])
        for name, scores in uid_doc["predictions"].items():
            arm, reg = name.split(":")
            assert set(scores) == {"text", "image", "paired"}
            for view, classes in scores.items():
                assert len(classes) == len(uid_doc["uids"])
                logits = torch.nn.functional.one_hot(torch.tensor(classes), num_classes=8).float()
                score = eval_classification_metrics(logits, torch.tensor(uid_doc["labels"]), list(range(8)))
                assert score["macro_f1"] == pytest.approx(res["arms"][arm]["regimes"][reg][view]["macro_f1"])
        fc = res["factorial_contrasts"]
        assert fc["zero_support_status"] == exp_zs_status
        assert fc["readout_gain_under_tsvm"]["paired_f1"] is not None
        assert fc["merge_gain_under_css_ct"]["paired_f1"] is not None
        assert fc["system_gain_over_theta0_frozen"]["paired_f1"] is not None
        assert fc["merge_readout_interaction_did"]["paired_f1"] is not None
        assert "did_tsvm_vs_mean_css_minus_ncm" in res["bootstrap"]
        assert (out_d / "UID_PREDICTIONS_dev.json").is_file() and (out_d / "STAGE_EXPERT_DELTAS.pt").is_file()
        lk = json.loads((out_d / "RUN_LOCK.json").read_text(encoding="utf8"))
        assert isinstance(lk.get("code_tree_sha256"), str) and len(lk["code_tree_sha256"]) == 64
        # Full-run resume check MUST NOT falsely accept an arms_subset checkpoint
        cfg_full = {k: v for k, v in cfg.items() if k != "arms_subset"}
        assert _is_v21_valid(out_d / "ICCV_PROTOCOL_RESULTS.json", cfg, ds0["hashes"], out_d / "RUN_LOCK.json", expected_split="dev", expected_turbo=False) is not None
        assert _is_v21_valid(out_d / "ICCV_PROTOCOL_RESULTS.json", cfg_full, ds0["hashes"], out_d / "RUN_LOCK.json", expected_split="dev", expected_turbo=False) is None

    # Within-stream contrast aggregator invariant to stream difficulty baseline shifts
    by_s = {
        11: {("dmd", "clip_b16", "P3"): {"arms": {
            "tsvm": {"regimes": {"zero_mnar": {"paired": {"macro_f1": 0.60}}, "ncm": {"paired": {"macro_f1": 0.40}}}},
            "mean": {"regimes": {"zero_mnar": {"paired": {"macro_f1": 0.56}}, "ncm": {"paired": {"macro_f1": 0.39}}}},
        }}},
        22: {("dmd", "clip_b16", "P3"): {"arms": {
            "tsvm": {"regimes": {"zero_mnar": {"paired": {"macro_f1": 0.90}}, "ncm": {"paired": {"macro_f1": 0.70}}}},
            "mean": {"regimes": {"zero_mnar": {"paired": {"macro_f1": 0.86}}, "ncm": {"paired": {"macro_f1": 0.69}}}},
        }}},
    }
    ws = aggregate_within_stream_contrasts(by_s, {("dmd", "clip_b16", "P3")})
    assert abs(ws["tsvm_css_minus_ncm"]["mean"] - 20.0) < 1e-6 and ws["tsvm_css_minus_ncm"]["std"] < 1e-6
    assert abs(ws["css_tsvm_minus_mean"]["mean"] - 4.0) < 1e-6
    assert abs(ws["did_tsvm_vs_mean_css_minus_ncm"]["mean"] - 3.0) < 1e-6


def test_contrast_sd_counts_seeds_and_matches_all_operands():
    from copy import deepcopy

    def rec(score):
        return {"arms": {"tsvm": {"regimes": {
            "zero_mnar": {"paired": {"macro_f1": score}}, "ncm": {"paired": {"macro_f1": 0.4}},
        }}}}

    p1, p2 = ("dmd", "clip_b16", "P1"), ("dmd", "clip_b16", "P2")
    rows = {11: {p1: rec(0.1), p2: rec(0.9)}}
    name = "tsvm_css_minus_ncm"
    one = aggregate_within_stream_contrasts(rows, {p1, p2})[name]
    assert one["std"] is None and one["n_seeds"] == 1 and one["n"] == 2
    rows[22] = deepcopy(rows[11])
    two = aggregate_within_stream_contrasts(rows, {p1, p2})[name]
    assert two["std"] == 0 and two["mean"] == 10 and two["n"] == 4
    del rows[22][p2]["arms"]["tsvm"]["regimes"]["ncm"]
    matched = aggregate_within_stream_contrasts(rows, {p1, p2})[name]
    assert matched["matched_cells"] == [list(p1)] and matched["mean"] == -30 and matched["n"] == 2


def test_stratum_fixed_vocabulary_and_incomplete_views():
    from mnarm.eval.metrics import eval_view_suite

    rows = [{"uid": "example", "label": 0}]
    anns = {"example": {"label": 0, "label_image": 1, "label_text": 0}}
    out = evaluate_predictions_by_disagreement({"method": {"image": [1]}}, rows, anns, [0, 1])
    subset = out["arms"]["method"]["image_disagree"]
    assert subset["macro_f1_vs_label_image"] == 0.5 and subset["acc_vs_label_image"] == 1
    assert subset["macro_f1_present_targets_vs_label_image"] == 1
    partial = eval_view_suite({"image": torch.tensor([[0., 1.]])}, torch.tensor([1]), [0, 1])
    assert partial["summary"]["n_views"] == 1 and partial["summary"]["view3_mean_f1"] is None
    with pytest.raises(ValueError, match="benchmark target"):
        evaluate_predictions_by_disagreement({}, [{"uid": "example", "label": 1}], anns, [0, 1])
