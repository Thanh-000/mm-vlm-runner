"""Dev interventions on identical samples using the already fitted v6 models."""

from __future__ import annotations

from typing import Any

from mnarm.methods.bayes_transport import SelfNormalizedBayesTransportHead


def matched_head(bank, prompts, seen, scale, shrinkage):
    """Fit the same v6 readout on a different bank without observing dev."""
    stats = bank.canonical_stats(seen)
    head = SelfNormalizedBayesTransportHead(
        bridge_mode="conjugate_bayes_v6", partial_cov_mode="marginal_epistemic",
        scale_by_n=True, shrinkage=shrinkage,
    )
    head.fit_from_sufficient_stats(
        stats["towers"], None, None, prompts, seen, fallback_scale=scale,
        paired_moments=stats["paired_moments"],
    )
    return head


def control_logits(head0, head1, frozen, adapted, unaligned, gda_controls, protos, seen):
    """B,T,I indicate adapted bank, text features and image features respectively."""
    from mnarm.runners.iccv_gda import supported_center

    for name, model in gda_controls.items():
        logits = model.predict_views(*adapted, protos, seen)
        yield name + "_aligned", logits
        yield name + "_aligned_centered", supported_center(model, logits, *adapted, protos, seen)
    for b, head in enumerate((head0, head1)):
        base = head.predict_views(*frozen)
        cur = head.predict_views(*adapted)
        for t in (0, 1):
            for i in (0, 1):
                if b == t == i == 1:
                    continue  # already scored as zero_mnar
                text, image = (base, cur)[t]["text"], (base, cur)[i]["image"]
                yield f"swap_b{b}t{t}i{i}", {"text": text, "image": image, "paired": text + image}
    yield "v6_no_alignment", head1.predict_views(*unaligned)
    # Keep the adapted discriminants and restore only the frozen readout's per-tower scale.
    z = head1.predict_views(*adapted)
    restored = {v: z[v] * (head0.taus[v] / head1.taus[v]) for v in ("text", "image")}
    yield "v6_frozen_tau", {**restored, "paired": restored["text"] + restored["image"]}


def describe_swaps(regimes: dict[str, Any], legacy: float) -> dict[str, Any]:
    """Exact decomposition in paired Macro-F1 points, conditional on this trained run."""
    def score(b, t, i):
        key = "zero_mnar" if b == t == i == 1 else f"swap_b{b}t{t}i{i}"
        return 100 * regimes[key]["paired"]["macro_f1"]

    z, end = score(0, 0, 0), score(1, 1, 1)
    bank, features = score(1, 0, 0), score(0, 1, 1)
    # Average the two possible intervention orders for each pair of factors.
    d_bank = ((bank - z) + (end - features)) / 2
    d_feat = ((features - z) + (end - bank)) / 2
    d_text = sum((score(b, 1, i) - score(b, 0, i)) for b in (0, 1) for i in (0, 1)) / 4
    return {
        "unit": "paired_macro_f1_points", "scope": "fixed_run_dev",
        "legacy_to_v6_readout_frozen": z - 100 * legacy,
        "bank_effect": d_bank, "aligned_feature_effect": d_feat,
        "aligned_text_effect": d_text, "aligned_image_effect": d_feat - d_text,
        "bank_feature_interaction": end - bank - features + z,
        "feature_effect_fixed_frozen_bank": features - z,
        "feature_effect_fixed_adapted_bank": end - bank,
        "alignment_effect_at_adapted_bank": end - 100 * regimes["v6_no_alignment"]["paired"]["macro_f1"],
        "tau_effect_at_adapted_bank": end - 100 * regimes["v6_frozen_tau"]["paired"]["macro_f1"],
        "total_vs_legacy_frozen": end - 100 * legacy,
    }
