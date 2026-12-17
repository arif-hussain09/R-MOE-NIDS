"""Baseline incremental classifiers: Gaussian Naive Bayes and Monolithic HAT."""

from __future__ import annotations

import time
from typing import Any

from river import naive_bayes, preprocessing

from rmoe.models.base import RoutingDiagnostics, build_hat_pipeline


def _argmax_proba(proba: dict[int, float]) -> int | None:
    if not proba:
        return None
    return max(proba, key=proba.__getitem__)


class NaiveBayesBaseline:
    """Incremental Gaussian Naive Bayes baseline wrapping ``river.naive_bayes.GaussianNB``."""

    def __init__(self, use_scaler: bool = False) -> None:
        estimator: Any = naive_bayes.GaussianNB()
        self.model: Any = (
            preprocessing.StandardScaler() | estimator if use_scaler else estimator
        )

    def predict_one(self, x: dict[str, float]) -> int | None:
        return self.model.predict_one(x)

    def predict_proba_one(self, x: dict[str, float]) -> dict[int, float]:
        return dict(self.model.predict_proba_one(x) or {})

    def predict_with_diagnostics(self, x: dict[str, float]) -> RoutingDiagnostics:
        start_ns = time.perf_counter_ns()
        y_proba = self.predict_proba_one(x)
        y_pred = _argmax_proba(y_proba) if y_proba else self.predict_one(x)
        elapsed_ns = time.perf_counter_ns() - start_ns
        return RoutingDiagnostics(
            y_pred=y_pred,
            routing_mode="monolithic",
            y_proba=y_proba,
            router_latency_ns=None,
            total_latency_ns=elapsed_ns,
        )

    def learn_one(self, x: dict[str, float], y_true: int) -> None:
        self.model.learn_one(x, y_true)


class MonolithicHATBaseline:
    """Monolithic Hoeffding Adaptive Tree baseline (matching notebook baseline config)."""

    def __init__(
        self,
        grace_period: int = 200,
        delta: float = 1e-7,
        tau: float = 0.05,
        leaf_prediction: str = "nba",
        adwin_delta: float = 0.002,
        use_scaler: bool = True,
        seed: int = 42,
    ) -> None:
        self.model: Any = build_hat_pipeline(
            grace_period=grace_period,
            delta=delta,
            tau=tau,
            leaf_prediction=leaf_prediction,
            adwin_delta=adwin_delta,
            use_scaler=use_scaler,
            seed=seed,
        )

    def predict_one(self, x: dict[str, float]) -> int | None:
        return self.model.predict_one(x)

    def predict_proba_one(self, x: dict[str, float]) -> dict[int, float]:
        return dict(self.model.predict_proba_one(x) or {})

    def predict_with_diagnostics(self, x: dict[str, float]) -> RoutingDiagnostics:
        start_ns = time.perf_counter_ns()
        y_proba = self.predict_proba_one(x)
        y_pred = _argmax_proba(y_proba) if y_proba else self.predict_one(x)
        elapsed_ns = time.perf_counter_ns() - start_ns
        return RoutingDiagnostics(
            y_pred=y_pred,
            routing_mode="monolithic",
            y_proba=y_proba,
            router_latency_ns=None,
            total_latency_ns=elapsed_ns,
        )

    def learn_one(self, x: dict[str, float], y_true: int) -> None:
        self.model.learn_one(x, y_true)
