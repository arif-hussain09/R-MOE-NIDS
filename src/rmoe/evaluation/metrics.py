"""Evaluation metrics, calibration diagnostics, catastrophic forgetting, and recovery speed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.integrate import simpson
from scipy.stats import linregress

from rmoe.models.base import OnlineClassifier


class OnlineCalibrationTracker:
    """Tracks Expected Calibration Error (ECE), MCE, Brier Score, and Log Loss online."""

    def __init__(self, n_bins: int = 10, n_classes: int = 6) -> None:
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1.")
        if n_classes < 2:
            raise ValueError("n_classes must be >= 2.")
        self.n_bins = n_bins
        self.n_classes = n_classes
        self.total_samples = 0
        self.brier_sum = 0.0
        self.log_loss_sum = 0.0
        self.bin_counts = [0] * n_bins
        self.bin_conf_sums = [0.0] * n_bins
        self.bin_acc_sums = [0.0] * n_bins

    def update(self, y_true: int, y_proba: dict[int, float]) -> None:
        """Accumulate calibration statistics from one sample's predicted probabilities."""
        if not y_proba:
            return

        total_p = sum(max(0.0, float(v)) for v in y_proba.values())
        if total_p <= 0.0:
            return

        probs = {k: max(0.0, float(v)) / total_p for k, v in y_proba.items()}
        y_pred = max(probs, key=probs.__getitem__)
        conf = min(1.0, max(0.0, probs[y_pred]))
        acc = 1.0 if y_pred == y_true else 0.0

        bin_idx = min(self.n_bins - 1, int(conf * self.n_bins))
        self.total_samples += 1
        self.bin_counts[bin_idx] += 1
        self.bin_conf_sums[bin_idx] += conf
        self.bin_acc_sums[bin_idx] += acc

        # Multi-class Brier score: sum_c (p_c - 1[c == y_true])^2
        classes = set(range(self.n_classes)) | set(probs.keys()) | {y_true}
        brier = sum(
            (probs.get(c, 0.0) - (1.0 if c == y_true else 0.0)) ** 2 for c in classes
        )
        p_true = min(1.0, max(1e-15, probs.get(y_true, 0.0)))
        self.brier_sum += brier
        self.log_loss_sum += -math.log(p_true)

    def summary(self) -> dict[str, Any]:
        """Return ECE, MCE, Brier score, Log Loss, and per-bin reliability diagram data."""
        if self.total_samples == 0:
            return {
                "samples": 0,
                "ece": None,
                "mce": None,
                "brier_score": None,
                "log_loss": None,
                "bins": [],
            }

        ece = 0.0
        mce = 0.0
        bins_out: list[dict[str, float | int]] = []
        for idx in range(self.n_bins):
            cnt = self.bin_counts[idx]
            lower = idx / self.n_bins
            upper = (idx + 1) / self.n_bins
            if cnt == 0:
                continue
            avg_conf = self.bin_conf_sums[idx] / cnt
            avg_acc = self.bin_acc_sums[idx] / cnt
            gap = abs(avg_acc - avg_conf)
            ece += (cnt / self.total_samples) * gap
            mce = max(mce, gap)
            bins_out.append(
                {
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "count": cnt,
                    "avg_confidence": float(avg_conf),
                    "avg_accuracy": float(avg_acc),
                }
            )

        return {
            "samples": self.total_samples,
            "ece": float(ece),
            "mce": float(mce),
            "brier_score": float(self.brier_sum / self.total_samples),
            "log_loss": float(self.log_loss_sum / self.total_samples),
            "bins": bins_out,
        }


def compute_holdout_accuracy(
    model: OnlineClassifier,
    holdout_samples: list[tuple[dict[str, float], int]],
) -> float:
    """Evaluate static holdout accuracy without updating model state.

    Uninitialized (``None``) predictions count as misses so early cold-start
    runs cannot latch a spurious 100% accuracy peak on a single sample.
    """
    if not holdout_samples:
        return 0.0
    correct = sum(
        1 for x_val, y_val in holdout_samples if model.predict_one(x_val) == y_val
    )
    return float(correct / len(holdout_samples))


def compute_simpson_auc(values: np.ndarray) -> float:
    """Compute cumulative curve area using Simpson's rule."""
    if len(values) < 2:
        return 0.0
    return float(simpson(values, dx=1))


def compute_recovery_slope(
    steps: np.ndarray | list[int],
    acc_values: np.ndarray | list[float],
    drift_point: int,
    window_steps: int = 10_000,
) -> dict[str, Any] | None:
    """Estimate initial post-drift recovery speed in accuracy points per 1k steps.

    Locates the minimum accuracy valley strictly after ``drift_point`` and fits
    an ordinary least-squares line over ``[valley_step, valley_step + window_steps]``.
    """
    steps_arr = np.asarray(steps, dtype=np.float64)
    acc_arr = np.asarray(acc_values, dtype=np.float64)

    post_mask = steps_arr > drift_point
    steps_post = steps_arr[post_mask]
    acc_post = acc_arr[post_mask]
    if len(steps_post) < 2:
        return None

    min_idx = int(np.argmin(acc_post))
    valley_acc = float(acc_post[min_idx])
    valley_step = float(steps_post[min_idx])

    window_mask = (steps_post >= valley_step) & (steps_post <= valley_step + window_steps)
    x_reg = steps_post[window_mask]
    y_reg = acc_post[window_mask]
    if len(x_reg) < 2 or np.all(x_reg == x_reg[0]):
        return None

    result = linregress(x_reg, y_reg)
    return {
        "slope_per_1k": float(result.slope * 1000.0),
        "valley_step": valley_step,
        "valley_acc": valley_acc,
        "plot_x": x_reg,
        "plot_y": result.slope * x_reg + result.intercept,
    }


@dataclass
class ExperimentResult:
    """Structured metrics, calibration diagnostics, and time-series from a run."""

    model_type: str
    drift_mode: str
    total_samples: int
    steps: list[int]
    accuracy_values: list[float]
    kappa_values: list[float]
    macro_f1_values: list[float]
    forgetting_history: list[float]
    router_accuracy_values: list[float] = field(default_factory=list)
    router_kappa_values: list[float] = field(default_factory=list)
    routing_mode_counts: dict[str, int] = field(default_factory=dict)
    latency_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    calibration_summary: dict[str, Any] = field(default_factory=dict)
    router_calibration_summary: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, float | None] = field(default_factory=dict)


def summarize_series(
    steps: list[int],
    accuracy_values: list[float],
    kappa_values: list[float],
    macro_f1_values: list[float],
    forgetting_history: list[float],
    router_accuracy_values: list[float],
    router_kappa_values: list[float],
    drift_point: int | None,
    recovery_window_steps: int = 10_000,
) -> dict[str, float | None]:
    """Compute scalar benchmark KPIs, isolating cold-start vs post-drift minima."""
    acc = np.asarray(accuracy_values, dtype=np.float64)
    kappa = np.asarray(kappa_values, dtype=np.float64)
    f1 = np.asarray(macro_f1_values, dtype=np.float64)
    forg = np.asarray(forgetting_history, dtype=np.float64)
    steps_arr = np.asarray(steps, dtype=np.int64)

    if len(acc) == 0:
        return {}

    post_drift_min_acc: float | None = None
    recovery_slope_per_1k: float | None = None
    if drift_point is not None:
        post_mask = steps_arr > drift_point
        if np.any(post_mask):
            post_drift_min_acc = float(np.min(acc[post_mask]))
        slope_info = compute_recovery_slope(
            steps_arr,
            acc,
            drift_point=drift_point,
            window_steps=recovery_window_steps,
        )
        if slope_info is not None:
            recovery_slope_per_1k = float(slope_info["slope_per_1k"])

    router_acc_arr = np.asarray(router_accuracy_values, dtype=np.float64)
    router_kappa_arr = np.asarray(router_kappa_values, dtype=np.float64)

    return {
        "min_accuracy": float(np.min(acc)),
        "post_drift_min_accuracy": post_drift_min_acc,
        "max_accuracy": float(np.max(acc)),
        "mean_accuracy": float(np.mean(acc)),
        "final_accuracy": float(acc[-1]),
        "min_kappa": float(np.min(kappa)),
        "max_kappa": float(np.max(kappa)),
        "mean_kappa": float(np.mean(kappa)),
        "final_kappa": float(kappa[-1]),
        "min_macro_f1": float(np.min(f1)),
        "max_macro_f1": float(np.max(f1)),
        "mean_macro_f1": float(np.mean(f1)),
        "auc_accuracy": compute_simpson_auc(acc),
        "auc_kappa": compute_simpson_auc(kappa),
        "auc_forgetting": compute_simpson_auc(forg),
        "avg_forgetting": float(np.mean(forg)),
        "final_forgetting": float(forg[-1]),
        "accuracy_variance": float(np.var(acc)),
        "recovery_slope_per_1k": recovery_slope_per_1k,
        "router_auc_accuracy": compute_simpson_auc(router_acc_arr) if len(router_acc_arr) >= 2 else None,
        "router_auc_kappa": compute_simpson_auc(router_kappa_arr) if len(router_kappa_arr) >= 2 else None,
    }
