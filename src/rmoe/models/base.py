"""Base model interfaces, shared HAT pipeline builder, and diagnostic structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from river import drift, preprocessing, tree

RoutingMode = Literal[
    "cold_start",
    "hard_g0",
    "hard_g1",
    "soft_confused",
    "soft_suppress_e1",
    "soft_suppress_e2",
    "monolithic",
]


@dataclass(frozen=True)
class RoutingDiagnostics:
    """Per-sample prediction output along with probabilities, routing telemetry, and latency."""

    y_pred: int | None
    routing_mode: RoutingMode
    y_proba: dict[int, float] = field(default_factory=dict)
    router_pred_group: int | None = None
    router_proba: dict[int, float] = field(default_factory=dict)
    router_latency_ns: int | None = None
    total_latency_ns: int = 0


class OnlineClassifier(Protocol):
    """Protocol implemented by all baseline and R-MoE streaming classifiers."""

    def predict_one(self, x: dict[str, float]) -> int | None:
        """Predict the integer class label for a single feature dictionary."""
        ...

    def predict_proba_one(self, x: dict[str, float]) -> dict[int, float]:
        """Predict normalized class probabilities for a single feature dictionary."""
        ...

    def predict_with_diagnostics(self, x: dict[str, float]) -> RoutingDiagnostics:
        """Predict class label together with probabilities, routing telemetry, and timings."""
        ...

    def learn_one(self, x: dict[str, float], y_true: int) -> None:
        """Update internal model state with one labeled sample."""
        ...


def build_hat_pipeline(
    grace_period: int,
    delta: float,
    tau: float,
    leaf_prediction: str,
    adwin_delta: float,
    use_scaler: bool,
    seed: int,
) -> Any:
    """Construct a River Hoeffding Adaptive Tree optionally preceded by StandardScaler."""
    hat = tree.HoeffdingAdaptiveTreeClassifier(
        grace_period=grace_period,
        delta=delta,
        tau=tau,
        leaf_prediction=leaf_prediction,
        drift_detector=drift.ADWIN(delta=adwin_delta),
        seed=seed,
    )
    return preprocessing.StandardScaler() | hat if use_scaler else hat
