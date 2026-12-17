"""Two-tower adaptations of GDA-CLIP for the masked continual stream."""

from __future__ import annotations

from copy import copy
from typing import Any, Callable

from mnarm.eval import eval_view_suite
from mnarm.methods.gda_clip_baseline import AUTHOR_ALPHA_GRID, MultimodalGDACLIPClassifier

_MODES = {"gda_clip_ks": "ks_verbatim", "gda_clip_oas": "oas_norm"}
GDA_TAGS = {
    base + suffix: f"GDA-CLIP adaptation ({mode}, {policy})"
    for base, mode in _MODES.items()
    for suffix, policy in (("", "fixed alpha=1"), ("_val_a", "labeled D_cal accuracy"))
}
GDA_ARMS = tuple(GDA_TAGS)


def init_gda(embed_dim: int, subset: list[str] | None) -> dict[str, MultimodalGDACLIPClassifier]:
    return {
        base: MultimodalGDACLIPClassifier(embed_dim, cov_mode=mode)
        for base, mode in _MODES.items()
        if not subset or base in subset or base + "_val_a" in subset
    }


def supported_center(model, logits, xt, xi, protos, seen):
    """Exploratory dev diagnostic. Keep prompts and remove the shared supported-class offset."""
    result = {}
    for tw, x in (("text", xt), ("image", xi)):
        tower = model.towers[tw]
        indices = [i for i, c in enumerate(seen) if c in tower.counts]
        z = logits[tw].clone()
        if 0 < len(indices) < len(seen):
            zs = tower.score(x, protos, seen, alpha=0)
            z[:, indices] -= (z - zs)[:, indices].mean(1, keepdim=True)
        result[tw] = z
    result["paired"] = result["text"] + result["image"]
    return result


def score_gda(
    extras: dict[str, Any], want: Callable[[str], bool], cal_fx, protos, seen, splits, ds, **groups,
) -> None:
    """Fit once on eligible calibration views. Never use evaluation rows to select alpha."""
    for base, stream in extras.get("gda", {}).items():
        for tuned in (False, True):
            arm = base + "_val_a" if tuned else base
            if not want(arm):
                continue
            model = stream
            cal_n = {tw: 0 for tw in stream.towers}
            if tuned:
                # Share read-only fit statistics but isolate the selected coefficients.
                model = copy(stream)
                model.towers = {tw: copy(tower) for tw, tower in stream.towers.items()}
                labels = extras["cal0_labels"]
                for tw in model.towers:
                    n = len(labels[tw]) if tw in labels else 0
                    if n != len(cal_fx.get(tw, ())):
                        raise ValueError(f"GDA calibration features/labels mismatch for {tw}")
                    cal_n[tw] = n
                model.fit_alpha_on_cal(
                    cal_fx.get("text"), labels.get("text"), cal_fx.get("image"), labels.get("image"),
                    protos, seen, metric="accuracy",
                )
            info = {
                "cov_mode": model.cov_mode, "missing_class_mode": model.missing_class_mode,
                "zs_scale": model.zs_scale, "alpha_policy": "cal_accuracy" if tuned else "fixed",
                "alpha_grid": list(AUTHOR_ALPHA_GRID) if tuned else [],
                "alpha": {tw: t.alpha for tw, t in model.towers.items()},
                "fit_counts": {tw: dict(t.counts) for tw, t in model.towers.items()},
                "cal_n": cal_n, "fallback_fixed": [tw for tw, n in cal_n.items() if tuned and not n],
            }
            for split, st in splits.items():
                logits = model.predict_views(st["e0_t"], st["e0_i"], protos, seen)
                raw = eval_view_suite(logits, st["y"], seen, ds["early_classes"], ds["late_classes"], **groups)
                st["arms"][arm] = {"regimes": {"raw": raw}, "gda": info}
                st["boot"][arm] = {"raw": logits["paired"]}
                st["uid_preds"][arm + ":raw"] = {
                    vw: [seen[j] for j in z.argmax(-1).tolist()] for vw, z in logits.items()
                }
                if split == "dev" and extras.get("v6") and want("cs2_cl") and want("theta0_frozen"):
                    st.setdefault("gda_controls", {})[arm] = model
                    centered = supported_center(model, logits, st["e0_t"], st["e0_i"], protos, seen)
                    st["arms"][arm]["regimes"]["centered_dev"] = eval_view_suite(
                        centered, st["y"], seen, ds["early_classes"], ds["late_classes"], **groups)
                    st["uid_preds"][arm + ":centered_dev"] = {
                        vw: [seen[j] for j in z.argmax(-1).tolist()] for vw, z in centered.items()
                    }
