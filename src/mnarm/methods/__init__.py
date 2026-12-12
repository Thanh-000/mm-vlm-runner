"""First-principles MNAR continual learning, merging, re-anchoring, and SOTA baselines."""

from mnarm.methods.author_analytic_cl import (
    FeCAMTower,
    MultimodalFeCAMClassifier,
    MultimodalRanPACClassifier,
    RanPACTower,
    fecam_normalize_cov,
    fecam_shrink_cov,
)
from mnarm.methods.bayes_transport import SelfNormalizedBayesTransportHead
from mnarm.methods.gda_clip_baseline import GDACLIPTower, MultimodalGDACLIPClassifier
from mnarm.methods.l_mnar import (
    analyze_co_observation_graph,
    compute_multimodal_lmnar_loss,
    compute_per_tower_ce_loss,
    compute_standard_ce_loss,
    tower_support_propensity_loss,
)
from mnarm.methods.logit_controls import (
    apply_bias,
    fit_cal_bias,
    fit_gr_clip_gap,
    fit_unlabeled_center,
    gr_clip_logits,
)
from mnarm.methods.merging import ALL_MERGE_METHODS, merge_task_deltas
from mnarm.methods.mg_clip_verbatim import (
    mg_clip_verbatim_eval_logits,
    mgclip_author_lora_scope,
    train_mg_clip_verbatim_stage,
)
from mnarm.methods.reanchor import apply_reanchor, fit_canonical_reanchor, verify_projection_weight_fold
from mnarm.methods.rebq_official import PromptPool, RebQConfig, RebQModel, eval_rebq_views, rebq_collate_fn, train_rebq_stage
from mnarm.methods.spherical_stats import _identity_anchored_procrustes, _procrustes_from_cross_moments
from mnarm.methods.streaming_bank import StreamingClassBank
from mnarm.methods.val_scaled_merging import (
    dc_lora_matrix_author_strict,
    merge_dc_lora_strict,
    select_val_scaling_alpha,
)
from mnarm.methods.vlm_cl_sota import (
    IntraModalCosineClassifier,
    PALRLSClassifier,
    mg_clip_eval_logits,
    train_mg_clip_stage,
)

__all__ = [
    "ALL_MERGE_METHODS",
    "FeCAMTower",
    "GDACLIPTower",
    "IntraModalCosineClassifier",
    "MultimodalFeCAMClassifier",
    "MultimodalGDACLIPClassifier",
    "MultimodalRanPACClassifier",
    "PALRLSClassifier",
    "PromptPool",
    "RanPACTower",
    "RebQConfig",
    "RebQModel",
    "SelfNormalizedBayesTransportHead",
    "StreamingClassBank",
    "analyze_co_observation_graph",
    "apply_bias",
    "apply_reanchor",
    "compute_multimodal_lmnar_loss",
    "compute_per_tower_ce_loss",
    "compute_standard_ce_loss",
    "dc_lora_matrix_author_strict",
    "eval_rebq_views",
    "fecam_normalize_cov",
    "fecam_shrink_cov",
    "fit_cal_bias",
    "fit_canonical_reanchor",
    "fit_gr_clip_gap",
    "fit_unlabeled_center",
    "gr_clip_logits",
    "merge_dc_lora_strict",
    "merge_task_deltas",
    "mg_clip_eval_logits",
    "mg_clip_verbatim_eval_logits",
    "mgclip_author_lora_scope",
    "rebq_collate_fn",
    "select_val_scaling_alpha",
    "tower_support_propensity_loss",
    "train_mg_clip_stage",
    "train_mg_clip_verbatim_stage",
    "train_rebq_stage",
    "verify_projection_weight_fold",
]
