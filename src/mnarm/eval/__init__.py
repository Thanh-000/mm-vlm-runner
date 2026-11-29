"""Evaluation metrics, calibration errors, cone geometry diagnostics, bootstrap stats, and profiler."""

from mnarm.eval.iccv_figures import generate_iccv_suite_figures
from mnarm.eval.label_disagreement import evaluate_predictions_by_disagreement, summarize_modality_label_counts
from mnarm.eval.metrics import (
    compute_balanced_ece,
    compute_ece,
    eval_classification_metrics,
    eval_retrieval_r1,
    eval_view_suite,
    holm_bonferroni_adjust,
    measure_cone_drift,
    paired_bootstrap_diff,
    paired_bootstrap_interaction_diff,
)
from mnarm.eval.profiler import Profiler

__all__ = [
    "Profiler",
    "compute_balanced_ece",
    "compute_ece",
    "eval_classification_metrics",
    "eval_retrieval_r1",
    "eval_view_suite",
    "evaluate_predictions_by_disagreement",
    "generate_iccv_suite_figures",
    "holm_bonferroni_adjust",
    "measure_cone_drift",
    "paired_bootstrap_diff",
    "paired_bootstrap_interaction_diff",
    "summarize_modality_label_counts",
]
