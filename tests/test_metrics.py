"""Unit tests for recovery slope, Simpson AUC, summary KPIs, and latency tracking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rmoe.config import ExperimentConfig, RouterConfig, load_config
from rmoe.evaluation.latency import LatencyTracker
from rmoe.evaluation.metrics import (
    ExperimentResult,
    OnlineCalibrationTracker,
    compute_holdout_accuracy,
    compute_recovery_slope,
    compute_simpson_auc,
    summarize_series,
)
from rmoe.evaluation.runner import save_experiment_summary


def test_compute_recovery_slope_on_post_drift_valley() -> None:
    steps = [1000, 2000, 3000, 4000, 5000, 6000]
    # Pre-drift high; drops to 0.60 at step 4000, recovers +0.10 per 1000 steps
    acc = [0.95, 0.96, 0.70, 0.60, 0.70, 0.80]

    res = compute_recovery_slope(steps, acc, drift_point=2500, window_steps=3000)
    assert res is not None
    assert res["valley_step"] == 4000.0
    assert res["valley_acc"] == pytest.approx(0.60)
    assert res["slope_per_1k"] == pytest.approx(0.10, abs=1e-6)


def test_compute_recovery_slope_returns_none_without_post_drift_points() -> None:
    assert compute_recovery_slope([100, 200], [0.9, 0.9], drift_point=500) is None


def test_summarize_series_separates_cold_start_and_post_drift_minima() -> None:
    steps = [100, 200, 300, 400, 500]
    acc = [0.50, 0.90, 0.72, 0.80, 0.88]  # Cold start is 0.50; post-drift (after 250) is 0.72
    kappa = [0.40, 0.85, 0.65, 0.75, 0.84]
    f1 = [0.35, 0.80, 0.60, 0.70, 0.78]
    forg = [0.00, 0.00, 0.15, 0.10, 0.08]

    summary = summarize_series(
        steps=steps,
        accuracy_values=acc,
        kappa_values=kappa,
        macro_f1_values=f1,
        forgetting_history=forg,
        router_accuracy_values=[0.8, 0.95, 0.88, 0.92, 0.95],
        router_kappa_values=[0.7, 0.90, 0.80, 0.85, 0.90],
        drift_point=250,
        recovery_window_steps=300,
    )
    assert summary["min_accuracy"] == pytest.approx(0.50)
    assert summary["post_drift_min_accuracy"] == pytest.approx(0.72)
    assert summary["recovery_slope_per_1k"] is not None
    assert summary["recovery_slope_per_1k"] > 0.0
    assert compute_simpson_auc(np.ones(5)) == pytest.approx(4.0)


def test_latency_tracker_summarizes_percentiles() -> None:
    tracker = LatencyTracker()
    tracker.record(router_ns=1_000, predict_total_ns=3_000, learn_ns=4_000)
    tracker.record(router_ns=2_000, predict_total_ns=5_000, learn_ns=6_000)

    summary = tracker.summary()
    assert summary["router"]["mean_us"] == pytest.approx(1.5)
    assert summary["predict_total"]["p50_us"] == pytest.approx(4.0)
    assert summary["learn"]["p99_us"] >= summary["learn"]["p50_us"]


def test_compute_holdout_accuracy_counts_none_as_incorrect() -> None:
    class _PartialModel:
        def __init__(self) -> None:
            self.calls = 0

        def predict_one(self, x: dict[str, float]) -> int | None:
            self.calls += 1
            return 0 if self.calls == 1 else None

        def predict_with_diagnostics(self, x: dict[str, float]):
            raise NotImplementedError

        def learn_one(self, x: dict[str, float], y_true: int) -> None:
            pass

    holdout = [({"f": 1.0}, 0), ({"f": 2.0}, 1), ({"f": 3.0}, 2), ({"f": 4.0}, 0)]
    assert compute_holdout_accuracy(_PartialModel(), []) == 0.0
    assert compute_holdout_accuracy(_PartialModel(), holdout) == pytest.approx(0.25)


def test_summarize_series_empty_and_no_drift_and_config_validation(tmp_path: Path) -> None:
    assert summarize_series([], [], [], [], [], [], [], drift_point=None) == {}
    no_drift = summarize_series(
        steps=[10, 20],
        accuracy_values=[0.8, 0.9],
        kappa_values=[0.7, 0.85],
        macro_f1_values=[0.6, 0.8],
        forgetting_history=[0.0, 0.01],
        router_accuracy_values=[],
        router_kappa_values=[],
        drift_point=None,
    )
    assert no_drift["post_drift_min_accuracy"] is None
    assert no_drift["recovery_slope_per_1k"] is None

    with pytest.raises(ValueError):
        RouterConfig(confidence_threshold=1.5)
    with pytest.raises(ValueError):
        ExperimentConfig(log_interval=0)

    yaml_path = tmp_path / "null_sections.yaml"
    yaml_path.write_text("experiment:\nrouter:\nstable_expert:\nagile_expert:\n", encoding="utf-8")
    loaded = load_config(yaml_path)
    assert loaded.model_type == "rmoe"

    out_json = tmp_path / "summary.json"
    res = ExperimentResult(
        model_type="rmoe",
        drift_mode="none",
        total_samples=20,
        steps=[10, 20],
        accuracy_values=[0.8, 0.9],
        kappa_values=[0.7, 0.85],
        macro_f1_values=[0.6, 0.8],
        forgetting_history=[0.0, 0.01],
        summary=no_drift,
    )
    save_experiment_summary(res, out_json)
    assert out_json.exists() and '"model_type": "rmoe"' in out_json.read_text(encoding="utf-8")


def test_online_calibration_tracker_ece_brier_and_empty() -> None:
    empty = OnlineCalibrationTracker(n_bins=5, n_classes=6)
    assert empty.summary()["ece"] is None
    empty.update(0, {})
    assert empty.summary()["samples"] == 0

    perfect = OnlineCalibrationTracker(n_bins=10, n_classes=3)
    perfect.update(0, {0: 1.0, 1: 0.0, 2: 0.0})
    perfect.update(2, {0: 0.0, 1: 0.0, 2: 1.0})
    p_sum = perfect.summary()
    assert p_sum["ece"] == pytest.approx(0.0)
    assert p_sum["mce"] == pytest.approx(0.0)
    assert p_sum["brier_score"] == pytest.approx(0.0)

    overconf = OnlineCalibrationTracker(n_bins=10, n_classes=2)
    overconf.update(1, {0: 0.9, 1: 0.1})  # Confident 0.9 on class 0, but true class is 1
    o_sum = overconf.summary()
    assert o_sum["ece"] == pytest.approx(0.9)
    assert o_sum["brier_score"] == pytest.approx(0.9**2 + (0.1 - 1.0) ** 2)
    assert len(o_sum["bins"]) == 1
