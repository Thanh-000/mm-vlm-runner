"""Unit tests verifying verbatim GDA-CLIP (ICLR 2024) parity and zero-support MNAR pathology."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from mnarm.eval.metrics import eval_view_suite
from mnarm.methods.bayes_transport import SelfNormalizedBayesTransportHead
from mnarm.methods.gda_clip_baseline import GDACLIPTower, MultimodalGDACLIPClassifier
from mnarm.methods.streaming_bank import StreamingClassBank


def test_gda_clip_streaming_matches_author_batch_formula() -> None:
    """Streaming Chan-Golub-LeVeque GDACLIPTower matches mrflogs/ICLR24/main_few_shots.py:49-57."""
    gen = torch.Generator().manual_seed(17)
    d, k = 32, 4
    vecs = F.normalize(torch.randn((80, d), generator=gen, dtype=torch.float64), dim=-1)
    labels = torch.arange(80) % k
    protos = F.normalize(torch.randn((k, d), generator=gen, dtype=torch.float64), dim=-1)

    # Exact verbatim mrflogs/ICLR24/main_few_shots.py:49-57 formula on full batch
    mus = torch.cat([vecs[labels == c].mean(dim=0, keepdim=True) for c in range(k)], dim=0)
    center_vecs = torch.cat([vecs[labels == c] - mus[c].unsqueeze(0) for c in range(k)], dim=0)
    cov_batch = center_vecs.T.cov()
    cov_inv_ref = d * torch.linalg.pinv((center_vecs.shape[0] - 1) * cov_batch + cov_batch.trace() * torch.eye(d, dtype=torch.float64))
    w_ref = mus @ cov_inv_ref
    b_ref = math.log(1.0 / k) - 0.5 * (mus * w_ref).sum(dim=-1)

    # Streaming update across 3 uneven stages with repeated classes
    tw = GDACLIPTower(embed_dim=d, cov_mode="ks_verbatim", missing_class_mode="zero_gda", zs_scale=100.0, alpha=1.0)
    tw.update(vecs[:23], labels[:23])
    tw.update(vecs[23:55], labels[23:55])
    tw.update(vecs[55:], labels[55:])

    w_str, b_str = tw.gda_weights_and_biases(protos, list(range(k)))
    assert float((w_str - w_ref).abs().max().item()) < 1e-10
    assert float((b_str - b_ref).abs().max().item()) < 1e-10

    q = F.normalize(torch.randn((15, d), generator=gen, dtype=torch.float64), dim=-1)
    z_ref = (100.0 * (q @ protos.T) + (q @ w_ref.T + b_ref.unsqueeze(0))).float()
    z_str = tw.score(q, protos, list(range(k)), alpha=1.0)
    assert float((z_str - z_ref).abs().max().item()) < 1e-5


def test_gda_clip_zero_support_pathology_vs_cs2_tf() -> None:
    """Under zero-support MNAR on a narrow low-rank VLM cone, CS2-TF beats GDA-CLIP on ZS-Uni & Paired F1."""
    gen = torch.Generator().manual_seed(42)
    d, k = 64, 6
    # Shared low-rank latent class directions in an 8D active subspace + orthogonal cone axes (modality gap)
    q_orth, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
    axis_t, axis_i, axis_p = q_orth[:, 0], q_orth[:, 1], q_orth[:, 2]
    basis_sem = q_orth[:, 3:11]  # 8D semantic subspace
    rot_ti, _ = torch.linalg.qr(torch.randn((8, 8), generator=gen, dtype=torch.float64))

    sem_coords = F.normalize(torch.randn((k, 8), generator=gen, dtype=torch.float64), dim=-1)
    # Prompts sit in a shifted cone with smaller alignment to raw image/text
    protos = F.normalize(0.85 * axis_p.unsqueeze(0) + 0.52 * (sem_coords @ basis_sem.T), dim=-1)
    true_mu_i = F.normalize(0.82 * axis_i.unsqueeze(0) + 0.57 * (sem_coords @ basis_sem.T), dim=-1)
    true_mu_t = F.normalize(0.82 * axis_t.unsqueeze(0) + 0.57 * ((sem_coords @ rot_ti) @ basis_sem.T), dim=-1)

    # P4-style zero-support: classes 0, 1, 2 have Image-only in training; classes 3, 4, 5 are paired
    n_tr = 120
    tr_t_list, tr_yt_list, tr_i_list, tr_yi_list, pt_list, pi_list = [], [], [], [], [], []
    ev_t_list, ev_i_list, ev_y_list = [], [], []
    for c in range(k):
        eps_i = 0.08 * (torch.randn((n_tr, 8), generator=gen, dtype=torch.float64) @ basis_sem.T) + 0.01 * torch.randn((n_tr, d), generator=gen, dtype=torch.float64)
        eps_t = 0.08 * (torch.randn((n_tr, 8), generator=gen, dtype=torch.float64) @ basis_sem.T) + 0.01 * torch.randn((n_tr, d), generator=gen, dtype=torch.float64)
        xi = F.normalize(true_mu_i[c].unsqueeze(0) + eps_i, dim=-1)
        xt = F.normalize(true_mu_t[c].unsqueeze(0) + eps_t, dim=-1)
        tr_i_list.append(xi)
        tr_yi_list.append(torch.full((n_tr,), c, dtype=torch.long))
        if c >= 3:
            tr_t_list.append(xt)
            tr_yt_list.append(torch.full((n_tr,), c, dtype=torch.long))
            pt_list.append(xt)
            pi_list.append(xi)
        # Eval paired samples across all 6 classes
        e_i = F.normalize(true_mu_i[c].unsqueeze(0) + 0.08 * (torch.randn((40, 8), generator=gen, dtype=torch.float64) @ basis_sem.T), dim=-1)
        e_t = F.normalize(true_mu_t[c].unsqueeze(0) + 0.08 * (torch.randn((40, 8), generator=gen, dtype=torch.float64) @ basis_sem.T), dim=-1)
        ev_i_list.append(e_i); ev_t_list.append(e_t); ev_y_list.append(torch.full((40,), c, dtype=torch.long))

    tr_t, tr_yt = torch.cat(tr_t_list), torch.cat(tr_yt_list)
    tr_i, tr_yi = torch.cat(tr_i_list), torch.cat(tr_yi_list)
    pt, pi = torch.cat(pt_list), torch.cat(pi_list)
    ev_t, ev_i, ev_y = torch.cat(ev_t_list).float(), torch.cat(ev_i_list).float(), torch.cat(ev_y_list)
    seen = list(range(k))
    zs_tw = {"text": [0, 1, 2], "image": []}

    # CS2-TF
    bank = StreamingClassBank()
    bank.update_stage(u_expert_t=tr_t, u_base_t=tr_t, y_t=tr_yt, u_expert_i=tr_i, u_base_i=tr_i, y_i=tr_yi, paired_base_t=pt, paired_base_i=pi)
    canon = bank.canonical_stats(seen)
    cs2 = SelfNormalizedBayesTransportHead(bridge_mode="conjugate_bayes", partial_cov_mode="marginal_epistemic")
    cs2.fit_from_sufficient_stats(canon["towers"], None, None, protos.float(), seen, fallback_scale=20.0, paired_moments=canon["paired_moments"])
    m_cs2 = eval_view_suite(cs2.predict_views(ev_t, ev_i), ev_y, seen, [0, 1, 2], [3, 4, 5], zero_support_by_tower=zs_tw)

    for cov_mode in ("ks_verbatim", "oas_norm"):
        for miss_mode in ("zero_gda", "prompt_proxy"):
            gda = MultimodalGDACLIPClassifier(embed_dim=d, cov_mode=cov_mode, missing_class_mode=miss_mode, zs_scale=100.0, alpha=1.0)
            gda.update_stage(tr_t, tr_yt, tr_i, tr_yi)
            m_gda = eval_view_suite(gda.predict_views(ev_t, ev_i, protos.float(), seen), ev_y, seen, [0, 1, 2], [3, 4, 5], zero_support_by_tower=zs_tw)
            assert m_cs2["summary"]["zero_support_unimodal_recall"] > m_gda["summary"]["zero_support_unimodal_recall"] + 0.15
            assert m_cs2["paired"]["macro_f1"] > m_gda["paired"]["macro_f1"] + 0.05
