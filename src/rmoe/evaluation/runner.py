"""Unified prequential test-then-train runner for baseline and R-MoE models."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from river import metrics, utils

from rmoe.config import ExperimentConfig
from rmoe.data.labels import GROUP_0_LABELS, get_dataset_schema, label_to_group
from rmoe.drift.drift_map import SuddenDriftInjector
from rmoe.evaluation.latency import LatencyTracker
from rmoe.evaluation.metrics import (
    ExperimentResult,
    OnlineCalibrationTracker,
    compute_holdout_accuracy,
    summarize_series,
)
from rmoe.models.base import OnlineClassifier
from rmoe.models.baselines import MonolithicHATBaseline, NaiveBayesBaseline
from rmoe.models.rmoe import ResilientMoE


def build_model(
    config: ExperimentConfig,
    group_0_ids: frozenset[int] = GROUP_0_LABELS,
) -> OnlineClassifier:
    """Instantiate the configured baseline or R-MoE classifier."""
    if config.model_type == "naive_bayes":
        return NaiveBayesBaseline(use_scaler=False)
    if config.model_type == "hat":
        return MonolithicHATBaseline(seed=config.seed)
    if config.model_type == "rmoe":
        return ResilientMoE(
            router_config=config.router,
            stable_config=config.stable_expert,
            agile_config=config.agile_expert,
            group_0_ids=group_0_ids,
            seed=config.seed,
        )
    raise ValueError(f"Unsupported model_type: {config.model_type}")


def run_prequential_evaluation(
    model: OnlineClassifier,
    data_stream: Iterable[tuple[dict[str, float], int]],
    holdout_group_0: list[tuple[dict[str, float], int]],
    holdout_group_1: list[tuple[dict[str, float], int]],
    config: ExperimentConfig,
    group_0_ids: frozenset[int] | None = None,
) -> ExperimentResult:
    """Execute the online test-then-train loop with forgetting and latency tracking.

    Args:
        model: Online classifier implementing :class:`OnlineClassifier`.
        data_stream: Stream of ``(x_dict, y_true)`` tuples.
        holdout_group_0: Static holdout samples for Group 0 forgetting checks.
        holdout_group_1: Static holdout samples for Group 1 forgetting checks.
        config: Experiment settings.
        group_0_ids: Optional override for Group 0 label IDs.

    Returns:
        :class:`ExperimentResult` containing metrics, routing stats, and latencies.
    """
    if group_0_ids is None:
        if config.dataset == "synthetic":
            group_0_ids = GROUP_0_LABELS
        else:
            group_0_ids = get_dataset_schema(config.dataset).group_0_ids

    drift_active = config.drift_mode == "sudden"
    drift_injector = (
        SuddenDriftInjector(drift_point=config.drift_point, seed=config.seed)
        if drift_active
        else None
    )

    acc_metric = utils.Rolling(metrics.Accuracy(), window_size=config.window_size)
    kappa_metric = utils.Rolling(metrics.CohenKappa(), window_size=config.window_size)
    macro_f1_metric = utils.Rolling(metrics.MacroF1(), window_size=config.window_size)

    router_acc_metric = utils.Rolling(metrics.Accuracy(), window_size=config.window_size)
    router_kappa_metric = utils.Rolling(metrics.CohenKappa(), window_size=config.window_size)

    max_acc_g0 = 0.0
    max_acc_g1 = 0.0
    last_forgetting = 0.0
    holdout_interval = config.holdout_interval or config.log_interval

    steps: list[int] = []
    accuracy_values: list[float] = []
    kappa_values: list[float] = []
    macro_f1_values: list[float] = []
    forgetting_history: list[float] = []
    router_accuracy_values: list[float] = []
    router_kappa_values: list[float] = []

    mode_counts: Counter[str] = Counter()
    latency_tracker = LatencyTracker()
    model_cal = OnlineCalibrationTracker(n_bins=10, n_classes=6)
    router_cal = OnlineCalibrationTracker(n_bins=10, n_classes=2)
    track_router = isinstance(model, ResilientMoE)

    total_samples = 0
    for step, (x, y_raw) in enumerate(data_stream, start=1):
        total_samples = step
        y_true = (
            drift_injector.transform_label(step, y_raw)
            if drift_injector is not None
            else y_raw
        )

        # 1. Test phase (predict before revealing y_true)
        diag = model.predict_with_diagnostics(x)
        mode_counts[diag.routing_mode] += 1

        if diag.y_pred is not None:
            acc_metric.update(y_true, diag.y_pred)
            kappa_metric.update(y_true, diag.y_pred)
            macro_f1_metric.update(y_true, diag.y_pred)
        if diag.y_proba:
            model_cal.update(y_true, diag.y_proba)

        if track_router and diag.router_pred_group is not None:
            true_group = label_to_group(y_true, group_0_ids=group_0_ids)
            router_acc_metric.update(true_group, diag.router_pred_group)
            router_kappa_metric.update(true_group, diag.router_pred_group)
            if diag.router_proba:
                router_cal.update(true_group, diag.router_proba)

        # 2. Train phase (update model after true label is revealed)
        learn_start = time.perf_counter_ns()
        model.learn_one(x, y_true)
        learn_elapsed = time.perf_counter_ns() - learn_start

        latency_tracker.record(
            router_ns=diag.router_latency_ns,
            predict_total_ns=diag.total_latency_ns,
            learn_ns=learn_elapsed,
        )

        # 3. Periodic holdout forgetting & metric logging
        if step % holdout_interval == 0:
            cur_g0 = compute_holdout_accuracy(model, holdout_group_0)
            cur_g1 = compute_holdout_accuracy(model, holdout_group_1)

            # Freeze historical peak accuracy before sudden drift onset
            if not drift_active or step < config.drift_point:
                max_acc_g0 = max(max_acc_g0, cur_g0)
                max_acc_g1 = max(max_acc_g1, cur_g1)

            if holdout_group_0 and holdout_group_1:
                last_forgetting = (
                    max(0.0, max_acc_g0 - cur_g0) + max(0.0, max_acc_g1 - cur_g1)
                ) / 2.0
            elif holdout_group_0:
                last_forgetting = max(0.0, max_acc_g0 - cur_g0)
            elif holdout_group_1:
                last_forgetting = max(0.0, max_acc_g1 - cur_g1)
            else:
                last_forgetting = 0.0

        if step % config.log_interval == 0:
            steps.append(step)
            accuracy_values.append(float(acc_metric.get()))
            kappa_values.append(float(kappa_metric.get()))
            macro_f1_values.append(float(macro_f1_metric.get()))
            forgetting_history.append(last_forgetting)

            if track_router:
                router_accuracy_values.append(float(router_acc_metric.get()))
                router_kappa_values.append(float(router_kappa_metric.get()))

        if config.progress_interval is not None and step % config.progress_interval == 0:
            print(
                f"[{config.model_type}] Step {step} | "
                f"Acc: {acc_metric.get():.4f} | Kappa: {kappa_metric.get():.4f} | "
                f"Forgetting: {last_forgetting:.4f}",
                flush=True,
            )

    effective_drift_point = config.drift_point if drift_active else None
    summary = summarize_series(
        steps=steps,
        accuracy_values=accuracy_values,
        kappa_values=kappa_values,
        macro_f1_values=macro_f1_values,
        forgetting_history=forgetting_history,
        router_accuracy_values=router_accuracy_values,
        router_kappa_values=router_kappa_values,
        drift_point=effective_drift_point,
        recovery_window_steps=config.recovery_window_steps,
    )

    cal_summary = model_cal.summary()
    router_cal_summary = router_cal.summary() if track_router else {}
    summary["ece"] = cal_summary.get("ece")
    summary["brier_score"] = cal_summary.get("brier_score")
    summary["log_loss"] = cal_summary.get("log_loss")
    if track_router:
        summary["router_ece"] = router_cal_summary.get("ece")
        summary["router_brier_score"] = router_cal_summary.get("brier_score")

    return ExperimentResult(
        model_type=config.model_type,
        drift_mode=config.drift_mode,
        total_samples=total_samples,
        steps=steps,
        accuracy_values=accuracy_values,
        kappa_values=kappa_values,
        macro_f1_values=macro_f1_values,
        forgetting_history=forgetting_history,
        router_accuracy_values=router_accuracy_values,
        router_kappa_values=router_kappa_values,
        routing_mode_counts=dict(mode_counts),
        latency_summary=latency_tracker.summary(),
        calibration_summary=cal_summary,
        router_calibration_summary=router_cal_summary,
        summary=summary,
    )


def save_experiment_summary(result: ExperimentResult, output_path: Path) -> None:
    """Persist scalar KPIs, routing counts, calibration, and latency percentiles as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": result.model_type,
        "drift_mode": result.drift_mode,
        "total_samples": result.total_samples,
        "summary": result.summary,
        "routing_mode_counts": result.routing_mode_counts,
        "latency_summary": result.latency_summary,
        "calibration_summary": result.calibration_summary,
        "router_calibration_summary": result.router_calibration_summary,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
