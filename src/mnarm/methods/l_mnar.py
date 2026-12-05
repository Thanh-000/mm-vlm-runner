"""Co-observation graph analysis and Support-Aware Propensity Risk (L_MNAR)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch.nn import functional as F


def analyze_co_observation_graph(records: list[dict[str, Any]], seen_classes: list[int]) -> dict[str, Any]:
    """Build exact modality supports, propensities, and connected components of G_obs."""
    seen = sorted({int(c) for c in seen_classes})
    seen_set = set(seen)
    total_by_cls: dict[int, int] = defaultdict(int)
    mask_cls_counts: dict[tuple[str, ...], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    tower_cls_counts: dict[str, dict[int, int]] = {"text": defaultdict(int), "image": defaultdict(int)}

    for rec in records:
        cls = int(rec["label"])
        if cls not in seen_set:
            continue
        views = tuple(sorted(set(rec["mask"])))
        total_by_cls[cls] += 1
        mask_cls_counts[views][cls] += 1
        for tw in views:
            if tw in tower_cls_counts:
                tower_cls_counts[tw][cls] += 1

    # Connected components of G_obs under exact co-observed mask patterns M
    adj: dict[int, set[int]] = {c: set() for c in seen}
    mask_supports: dict[str, list[int]] = {}
    for views, cls_map in sorted(mask_cls_counts.items()):
        supp = sorted(c for c, cnt in cls_map.items() if cnt > 0)
        mask_supports["+".join(views)] = supp
        for c1 in supp:
            for c2 in supp:
                if c1 != c2:
                    adj[c1].add(c2)

    visited: set[int] = set()
    components: list[list[int]] = []
    for c in seen:
        if c in visited:
            continue
        comp: list[int] = []
        stack = [c]
        visited.add(c)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        components.append(sorted(comp))

    tower_supports = {
        tw: sorted(c for c in seen if tower_cls_counts[tw].get(c, 0) > 0)
        for tw in ("text", "image")
    }
    tower_propensities = {
        tw: {
            c: (
                float(tower_cls_counts[tw].get(c, 0)) / float(total_by_cls[c])
                if total_by_cls.get(c, 0) > 0
                else 0.0
            )
            for c in seen
        }
        for tw in ("text", "image")
    }
    tower_totals = {tw: sum(tower_cls_counts[tw].values()) for tw in ("text", "image")}
    tower_priors = {
        tw: {
            c: (float(tower_cls_counts[tw].get(c, 0)) / float(tower_totals[tw]) if tower_totals[tw] > 0 else 0.0)
            for c in seen
        }
        for tw in ("text", "image")
    }
    has_zero_support = any(
        tower_cls_counts[tw].get(c, 0) == 0 for tw in ("text", "image") for c in seen
    )
    zero_support_by_tower = {
        tw: sorted(c for c in seen if tower_cls_counts[tw].get(c, 0) == 0)
        for tw in ("text", "image")
    }
    bp_adj: dict[int, set[int]] = {c: set() for c in seen}
    for tw in ("text", "image"):
        tw_supp = [c for c in seen if tower_cls_counts[tw].get(c, 0) > 0]
        for c1 in tw_supp:
            for c2 in tw_supp:
                if c1 != c2:
                    bp_adj[c1].add(c2)
    bp_vis: set[int] = set()
    bipartite_components: list[list[int]] = []
    for c in seen:
        if c in bp_vis:
            continue
        comp: list[int] = []
        stack = [c]
        bp_vis.add(c)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(bp_adj[cur]):
                if nxt not in bp_vis:
                    bp_vis.add(nxt)
                    stack.append(nxt)
        bipartite_components.append(sorted(comp))

    return {
        "seen_classes": seen,
        "mask_supports": mask_supports,
        "tower_supports": tower_supports,
        "tower_propensities": tower_propensities,
        "tower_priors": tower_priors,
        "components": components,
        "num_components": len(components),
        "bipartite_components": bipartite_components,
        "zero_support_by_tower": zero_support_by_tower,
        "has_zero_support_mnar": has_zero_support,
    }


def tower_support_propensity_loss(
    logits: torch.Tensor,
    labels_global: torch.Tensor,
    seen_classes: list[int],
    supported_classes: list[int],
    propensities: dict[int, float],
) -> torch.Tensor:
    """Support-restricted propensity-adjusted CE giving exact 0 gradient on unsupported classes."""
    seen = [int(c) for c in seen_classes]
    supp = sorted({int(c) for c in supported_classes} & set(seen))
    if len(supp) < 2 or logits.numel() == 0:
        return logits.sum() * 0.0

    dev = logits.device
    seen_pos = {c: i for i, c in enumerate(seen)}
    max_c = max(seen)
    supp_lut = torch.full((max_c + 2,), -1, dtype=torch.long, device=dev)
    for i, c in enumerate(supp):
        supp_lut[c] = i
    y_g = labels_global.to(dev, non_blocking=True).long()
    y_safe = torch.where((y_g >= 0) & (y_g <= max_c), y_g, max_c + 1)
    y_local = supp_lut.index_select(0, y_safe)
    valid = y_local >= 0

    col_t = torch.tensor([seen_pos[c] for c in supp], dtype=torch.long, device=dev)
    pi_vals = [max(float(propensities.get(c, 1.0)), 1e-8) for c in supp]
    log_pi = torch.log(torch.tensor(pi_vals, dtype=logits.dtype, device=dev))
    z_sub = logits.index_select(1, col_t) + log_pi.unsqueeze(0)
    per_row = F.cross_entropy(z_sub, y_local.clamp_min(0), reduction="none") * valid.to(z_sub.dtype)
    return per_row.sum() / valid.sum().to(z_sub.dtype).clamp_min(1.0)


def compute_multimodal_lmnar_loss(
    feats_by_mod: dict[str, torch.Tensor],
    protos_full: torch.Tensor,
    scale: float,
    labels_global: torch.Tensor,
    seen_classes: list[int],
    graph_info: dict[str, Any],
    adjustment_mode: str = "propensity",
) -> torch.Tensor:
    """Compute per-tower support-aware L_MNAR risk summed/averaged over active modalities."""
    if adjustment_mode not in ("propensity", "prior"):
        raise ValueError(f"Unsupported adjustment_mode={adjustment_mode!r}")
    prop_key = "tower_propensities" if adjustment_mode == "propensity" else "tower_priors"
    seen = [int(c) for c in seen_classes]
    p_seen = F.normalize(protos_full[seen].float(), dim=-1)
    losses: list[torch.Tensor] = []
    for tw in ("text", "image"):
        feat = feats_by_mod.get(tw)
        if feat is None or feat.shape[0] == 0:
            continue
        u = F.normalize(feat.float(), dim=-1)
        z_tw = float(scale) * (u @ p_seen.to(u.device).T)
        loss_tw = tower_support_propensity_loss(
            z_tw,
            labels_global=labels_global,
            seen_classes=seen,
            supported_classes=graph_info["tower_supports"][tw],
            propensities=graph_info[prop_key][tw],
        )
        losses.append(loss_tw)
    if not losses:
        raise ValueError("No active modalities passed to compute_multimodal_lmnar_loss")
    return torch.stack(losses).mean()


def compute_per_tower_ce_loss(
    feats_by_mod: dict[str, torch.Tensor],
    protos_full: torch.Tensor,
    scale: float,
    labels_global: torch.Tensor,
    seen_classes: list[int],
) -> torch.Tensor:
    """Unrestricted per-tower CE control: matches L_MNAR tower factorization when S_m=Y_seen and pi=1."""
    seen = [int(c) for c in seen_classes]
    if len(seen) < 2:
        ref = next((t for t in feats_by_mod.values() if t is not None), protos_full)
        return ref.sum() * 0.0
    ref_t = next((t for t in feats_by_mod.values() if t is not None and t.shape[0] > 0), None)
    if ref_t is None:
        raise ValueError("No active modalities passed to compute_per_tower_ce_loss")
    dev = ref_t.device
    p_seen = F.normalize(protos_full.to(dev)[seen].float(), dim=-1)
    cls_lut = torch.full((max(seen) + 1,), -1, dtype=torch.long, device=dev)
    for i, c in enumerate(seen):
        cls_lut[c] = i
    y_local = cls_lut.index_select(0, labels_global.to(dev, non_blocking=True).long())
    losses: list[torch.Tensor] = []
    for tw in ("text", "image"):
        feat = feats_by_mod.get(tw)
        if feat is None or feat.shape[0] == 0:
            continue
        u = F.normalize(feat.float(), dim=-1)
        z_tw = float(scale) * (u @ p_seen.T)
        losses.append(F.cross_entropy(z_tw, y_local))
    return torch.stack(losses).mean()


def compute_standard_ce_loss(
    feats_by_mod: dict[str, torch.Tensor],
    protos_full: torch.Tensor,
    scale: float,
    labels_global: torch.Tensor,
    seen_classes: list[int],
) -> torch.Tensor:
    """Legacy full-class ERM cross-entropy baseline on averaged modality features."""
    seen = [int(c) for c in seen_classes]
    normed = [F.normalize(feats_by_mod[m].float(), dim=-1) for m in ("text", "image") if m in feats_by_mod]
    mean_u = torch.stack(normed).mean(dim=0)
    dev = mean_u.device
    p_seen = F.normalize(protos_full.to(dev)[seen].float(), dim=-1)
    logits = float(scale) * (mean_u @ p_seen.T)
    cls_lut = torch.full((max(seen) + 1,), -1, dtype=torch.long, device=dev)
    for i, c in enumerate(seen):
        cls_lut[c] = i
    y_local = cls_lut.index_select(0, labels_global.to(dev, non_blocking=True).long())
    return F.cross_entropy(logits, y_local)
