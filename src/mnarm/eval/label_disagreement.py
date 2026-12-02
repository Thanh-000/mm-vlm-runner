"""CPU post-hoc stratification of predictions by modality-specific annotator disagreement."""

from __future__ import annotations

from typing import Any

import torch


def _cls_scores(preds: list[int], targets: list[int], classes: list[int]) -> dict[str, Any]:
    k = len(classes)
    if not preds:
        return {"n": 0, "macro_f1": None, "macro_f1_present_targets": None, "accuracy": None, "present_classes": 0, "support_by_class": {str(c): 0 for c in classes}}
    cmap = {int(c): i for i, c in enumerate(classes)}
    p_t = torch.tensor([cmap[int(v)] for v in preds], dtype=torch.long)
    y_t = torch.tensor([cmap[int(v)] for v in targets], dtype=torch.long)
    cm = torch.bincount(k * y_t + p_t, minlength=k * k).reshape(k, k)
    supp = cm.sum(dim=1)
    tp = cm.diag().double()
    den = (cm.sum(dim=0) + supp).double()
    present = [i for i in range(k) if supp[i] > 0]
    f1s = [float(2.0 * tp[i] / den[i]) if den[i] > 0 else 0.0 for i in range(k)]
    acc = float((cm.diag().sum() / max(int(cm.sum().item()), 1)).item())
    return {
        "n": int(len(preds)),
        "macro_f1": round(sum(f1s) / max(len(f1s), 1), 6) if present else None,
        "macro_f1_present_targets": round(sum(f1s[i] for i in present) / len(present), 6),
        "accuracy": round(acc, 6),
        "present_classes": len(present),
        "support_by_class": {str(classes[i]): int(supp[i].item()) for i in range(k)},
    }


def summarize_modality_label_counts(
    eval_rows: list[dict[str, Any]],
    modality_labels: dict[str, dict[str, Any]],
    classes: list[int],
) -> dict[str, Any]:
    """Summarize joint vs label_text vs label_image disagreement counts without changing eval targets."""
    subsets: dict[str, list[int]] = {"all": [], "text_agree": [], "text_disagree": [], "image_agree": [], "image_disagree": []}
    n_cross = 0
    for r in eval_rows:
        uid = str(r.get("uid") or r.get("sample_id"))
        ml = modality_labels.get(uid)
        if not ml:
            continue
        y = int(ml["label"])
        if "label" in r and int(r["label"]) != y:
            raise ValueError(f"Modality annotations disagree with the benchmark target for {uid}")
        lt, li = int(ml["label_text"]), int(ml["label_image"])
        subsets["all"].append(y)
        subsets["text_agree" if lt == y else "text_disagree"].append(y)
        subsets["image_agree" if li == y else "image_disagree"].append(y)
        if lt != li:
            n_cross += 1
    supp = {
        k_s: {str(c): sum(1 for v in ys if v == int(c)) for c in classes}
        for k_s, ys in subsets.items()
    }
    return {
        "n_total": len(subsets["all"]),
        "n_without_modality_labels": len(eval_rows) - len(subsets["all"]),
        "macro_f1_classes": list(classes),
        "n_text_disagree": len(subsets["text_disagree"]),
        "n_image_disagree": len(subsets["image_disagree"]),
        "n_cross_annotator_disagree": n_cross,
        "support_by_class": supp,
    }


def evaluate_predictions_by_disagreement(
    preds_by_arm_reg: dict[str, dict[str, list[int]]],
    eval_rows: list[dict[str, Any]],
    modality_labels: dict[str, dict[str, Any]],
    classes: list[int],
) -> dict[str, Any]:
    """Re-score saved predictions across modality-label agreement vs disagreement strata."""
    meta = summarize_modality_label_counts(eval_rows, modality_labels, classes)
    idx_map = [
        (idx, modality_labels[str(r.get("uid") or r.get("sample_id"))])
        for idx, r in enumerate(eval_rows)
        if str(r.get("uid") or r.get("sample_id")) in modality_labels
    ]
    if not idx_map:
        return {"counts": meta, "arms": {}}
    cls_l = [int(c) for c in classes]
    arms_out: dict[str, Any] = {}
    for arm_reg, views_map in sorted(preds_by_arm_reg.items()):
        rec: dict[str, Any] = {}
        for vw, pred_all in views_map.items():
            if len(pred_all) != len(eval_rows):
                raise ValueError(f"Unaligned predictions for {arm_reg}/{vw}")
            if vw == "image":
                ag = [(pred_all[i], int(m["label"])) for i, m in idx_map if int(m["label_image"]) == int(m["label"])]
                dg_j = [(pred_all[i], int(m["label"])) for i, m in idx_map if int(m["label_image"]) != int(m["label"])]
                dg_m = [(pred_all[i], int(m["label_image"])) for i, m in idx_map if int(m["label_image"]) != int(m["label"])]
                dg_sc = _cls_scores([p for p, _ in dg_j], [y for _, y in dg_j], cls_l)
                dg_im = _cls_scores([p for p, _ in dg_m], [y for _, y in dg_m], cls_l)
                dg_sc["macro_f1_vs_label_image"] = dg_im["macro_f1"]
                dg_sc["macro_f1_present_targets_vs_label_image"] = dg_im["macro_f1_present_targets"]
                dg_sc["support_vs_label_image"] = dg_im["support_by_class"]
                dg_sc["acc_vs_label_image"] = dg_im["accuracy"]
                rec["image_agree"] = _cls_scores([p for p, _ in ag], [y for _, y in ag], cls_l)
                rec["image_disagree"] = dg_sc
            elif vw == "text":
                ag = [(pred_all[i], int(m["label"])) for i, m in idx_map if int(m["label_text"]) == int(m["label"])]
                dg_j = [(pred_all[i], int(m["label"])) for i, m in idx_map if int(m["label_text"]) != int(m["label"])]
                dg_m = [(pred_all[i], int(m["label_text"])) for i, m in idx_map if int(m["label_text"]) != int(m["label"])]
                dg_sc = _cls_scores([p for p, _ in dg_j], [y for _, y in dg_j], cls_l)
                dg_tx = _cls_scores([p for p, _ in dg_m], [y for _, y in dg_m], cls_l)
                dg_sc["macro_f1_vs_label_text"] = dg_tx["macro_f1"]
                dg_sc["macro_f1_present_targets_vs_label_text"] = dg_tx["macro_f1_present_targets"]
                dg_sc["support_vs_label_text"] = dg_tx["support_by_class"]
                dg_sc["acc_vs_label_text"] = dg_tx["accuracy"]
                rec["text_agree"] = _cls_scores([p for p, _ in ag], [y for _, y in ag], cls_l)
                rec["text_disagree"] = dg_sc
            elif vw == "paired":
                ag = [(pred_all[i], int(m["label"])) for i, m in idx_map if int(m["label_text"]) == int(m["label_image"])]
                dg = [(pred_all[i], int(m["label"])) for i, m in idx_map if int(m["label_text"]) != int(m["label_image"])]
                rec["annotator_agree"] = _cls_scores([p for p, _ in ag], [y for _, y in ag], cls_l)
                rec["annotator_disagree"] = _cls_scores([p for p, _ in dg], [y for _, y in dg], cls_l)
        if rec:
            arms_out[arm_reg] = rec
    return {"counts": meta, "arms": arms_out}

def evaluate_unseen_image_content(
    predictions: dict[str, dict[str, list[int]]], rows: list[dict[str, Any]],
    shared_uids: list[str], classes: list[int],
) -> dict[str, Any]:
    """Sensitivity of the official split to excluding images seen in earlier splits."""
    excluded = set(shared_uids)
    keep = [i for i, r in enumerate(rows) if r["uid"] not in excluded]
    targets = [int(rows[i]["label"]) for i in keep]
    arms = {}
    for arm, views in predictions.items():
        arms[arm] = {}
        for view, pred in views.items():
            if len(pred) != len(rows):
                raise ValueError(f"Unaligned predictions for {arm}/{view}")
            arms[arm][view] = _cls_scores([pred[i] for i in keep], targets, classes)
    return {
        "n_official": len(rows), "n_excluded": len(rows) - len(keep), "n_retained": len(keep),
        "support_by_class": {str(c): targets.count(c) for c in classes},
        "excluded_uids": [r["uid"] for r in rows if r["uid"] in excluded],
        "macro_f1_classes": classes, "arms": arms,
    }
