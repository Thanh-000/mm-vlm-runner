"""Exact signed sufficient-statistic updates and delayed-completion replacement for PAL-RLS."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from mnarm.methods.vlm_cl_sota import PALRLSClassifier


def pal_signed_update(
    pal: PALRLSClassifier,
    u_t: torch.Tensor | None,
    u_i: torch.Tensor | None,
    labels: torch.Tensor,
    mask: tuple[str, ...],
    sign: int = 1,
) -> None:
    """Apply a +1 (add) or -1 (exact downdate) to PAL-RLS normal equations and modality stats."""
    if sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign}")
    s = float(sign)
    if "text" in mask and u_t is not None and u_t.shape[0] > 0:
        ut_n = F.normalize(u_t.float().cpu(), dim=-1).to(torch.float64)
        pal.mod_sum["text"] += s * ut_n.sum(dim=0)
        pal.mod_count["text"] += sign * int(ut_n.shape[0])
    if "image" in mask and u_i is not None and u_i.shape[0] > 0:
        ui_n = F.normalize(u_i.float().cpu(), dim=-1).to(torch.float64)
        pal.mod_sum["image"] += s * ui_n.sum(dim=0)
        pal.mod_count["image"] += sign * int(ui_n.shape[0])
    if (u_t is None or u_t.shape[0] == 0) and (u_i is None or u_i.shape[0] == 0):
        return
    h = pal._expand(pal._fill_pair(u_t, u_i, tuple(mask)))
    y_oh = F.one_hot(labels.detach().cpu().long(), num_classes=pal.num_classes).to(torch.float64)
    pal.gram += s * (h.T @ h)
    pal.rhs += s * (h.T @ y_oh)
    pal.y_fro2 += s * float((y_oh * y_oh).sum().item())
    pal.n_samples += sign * int(h.shape[0])
    pal._dirty = True


def pal_replace_completion(
    pal: PALRLSClassifier,
    old_by_mask: dict[tuple[str, ...], tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]],
    new_by_mask: dict[tuple[str, ...], tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]],
) -> None:
    """Replace Stage-1 unimodal PAL-RLS entries with Stage-2 completed paired entries without double-counting."""
    for m_views, (m_t, m_i, m_y) in old_by_mask.items():
        pal_signed_update(pal, m_t, m_i, m_y, m_views, sign=-1)
    for m_views, (m_t, m_i, m_y) in new_by_mask.items():
        pal_signed_update(pal, m_t, m_i, m_y, m_views, sign=1)
