"""Evaluation runner, metrics, and latency profiling."""

from rmoe.evaluation.latency import LatencyTracker
from rmoe.evaluation.metrics import (
    ExperimentResult,
    OnlineCalibrationTracker,
    compute_holdout_accuracy,
    compute_recovery_slope,
    compute_simpson_auc,
    summarize_series,
)
from rmoe.evaluation.runner import (
    build_model,
    run_prequential_evaluation,
    save_experiment_summary,
)

__all__ = [
    "ExperimentResult",
    "LatencyTracker",
    "OnlineCalibrationTracker",
    "build_model",
    "compute_holdout_accuracy",
    "compute_recovery_slope",
    "compute_simpson_auc",
    "run_prequential_evaluation",
    "save_experiment_summary",
    "summarize_series",
]
