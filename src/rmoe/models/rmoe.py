"""Resilient Mixture-of-Experts (R-MoE) hierarchical online architecture."""

from __future__ import annotations

import time
from typing import Any

from rmoe.config import ExpertConfig, RouterConfig, default_agile_expert_config
from rmoe.data.labels import GROUP_0_LABELS, label_to_group
from rmoe.models.base import RoutingDiagnostics, RoutingMode, build_hat_pipeline

# Small tolerance to prevent IEEE-754 float rounding (e.g. abs(0.45 - 0.55) > 0.10)
# from misclassifying exact boundary weights.
_BOUNDARY_EPS = 1e-12


class ResilientMoE:
    """Hierarchical Mixture-of-Experts with Dynamic Suppression routing.

    Decomposes online intrusion detection into:
      1. A **Gating Router** predicting super-group probabilities ``[P(G0), P(G1)]``.
      2. **Expert 1 (Stable)** specializing in Group 0 (BENIGN, DoS, PortScan).
      3. **Expert 2 (Agile)** specializing in Group 1 (DDoS, BruteForce, Bot).

    Routing switches between:
      - **Hard Routing** when ``max(P_R) >= confidence_threshold`` (queries only one expert).
      - **Soft Routing with Dynamic Suppression** otherwise:
        - If ``|w_g1 - w_g0| <= uncertainty_margin``, penalties are suspended (``1.0``).
        - Otherwise, the weaker-weighted expert's probabilities are multiplied by
          ``penalty_factor`` before weighted aggregation ``w_g0 * P'_E1 + w_g1 * P'_E2``.
    """

    def __init__(
        self,
        router_config: RouterConfig | None = None,
        stable_config: ExpertConfig | None = None,
        agile_config: ExpertConfig | None = None,
        group_0_ids: frozenset[int] = GROUP_0_LABELS,
        seed: int = 42,
        router_estimator: Any | None = None,
        expert_1_estimator: Any | None = None,
        expert_2_estimator: Any | None = None,
    ) -> None:
        self.router_config = router_config or RouterConfig()
        self.stable_config = stable_config or ExpertConfig()
        self.agile_config = agile_config or default_agile_expert_config()
        self.group_0_ids = group_0_ids

        router_seed = self.router_config.seed if self.router_config.seed is not None else seed
        stable_seed = self.stable_config.seed if self.stable_config.seed is not None else seed
        agile_seed = self.agile_config.seed if self.agile_config.seed is not None else seed

        self.router: Any = (
            router_estimator
            if router_estimator is not None
            else build_hat_pipeline(
                grace_period=self.router_config.grace_period,
                delta=self.router_config.delta,
                tau=self.router_config.tau,
                leaf_prediction="nba",
                adwin_delta=self.router_config.adwin_delta,
                use_scaler=self.router_config.use_scaler,
                seed=router_seed,
            )
        )
        self.expert_1: Any = (
            expert_1_estimator
            if expert_1_estimator is not None
            else build_hat_pipeline(
                grace_period=self.stable_config.grace_period,
                delta=self.stable_config.delta,
                tau=self.stable_config.tau,
                leaf_prediction=self.stable_config.leaf_prediction,
                adwin_delta=self.stable_config.adwin_delta,
                use_scaler=self.stable_config.use_scaler,
                seed=stable_seed,
            )
        )
        self.expert_2: Any = (
            expert_2_estimator
            if expert_2_estimator is not None
            else build_hat_pipeline(
                grace_period=self.agile_config.grace_period,
                delta=self.agile_config.delta,
                tau=self.agile_config.tau,
                leaf_prediction=self.agile_config.leaf_prediction,
                adwin_delta=self.agile_config.adwin_delta,
                use_scaler=self.agile_config.use_scaler,
                seed=agile_seed,
            )
        )

    def combine_predictions_with_proba(
        self,
        router_probs: dict[int, float],
        pred_e1: dict[int, float],
        pred_e2: dict[int, float],
    ) -> tuple[int | None, RoutingMode, dict[int, float]]:
        """Aggregate expert probability maps using Dynamic Suppression and normalize scores.

        Returns:
            Tuple of ``(predicted_label, routing_mode, normalized_proba)``.
        """
        w_g0 = float(router_probs.get(0, 0.0))
        w_g1 = float(router_probs.get(1, 0.0))
        margin = abs(w_g1 - w_g0)

        penalty_factor = self.router_config.penalty_factor
        if margin > self.router_config.uncertainty_margin + _BOUNDARY_EPS:
            if w_g1 > w_g0:
                penalty_e1, penalty_e2 = penalty_factor, 1.0
                mode: RoutingMode = "soft_suppress_e1"
            else:
                penalty_e1, penalty_e2 = 1.0, penalty_factor
                mode = "soft_suppress_e2"
        else:
            # Router is in maximum confusion: suspend suppression to avoid blinding the agile expert
            penalty_e1, penalty_e2 = 1.0, 1.0
            mode = "soft_confused"

        combined_scores: dict[int, float] = {}
        for label, conf in pred_e1.items():
            combined_scores[label] = combined_scores.get(label, 0.0) + (
                float(conf) * w_g0 * penalty_e1
            )
        for label, conf in pred_e2.items():
            combined_scores[label] = combined_scores.get(label, 0.0) + (
                float(conf) * w_g1 * penalty_e2
            )

        if not combined_scores:
            return None, mode, {}

        total_score = sum(combined_scores.values())
        normalized = (
            {k: v / total_score for k, v in combined_scores.items()}
            if total_score > 0.0
            else dict(combined_scores)
        )
        return max(combined_scores, key=combined_scores.__getitem__), mode, normalized

    def combine_predictions(
        self,
        router_probs: dict[int, float],
        pred_e1: dict[int, float],
        pred_e2: dict[int, float],
    ) -> tuple[int | None, RoutingMode]:
        """Aggregate expert probability maps using Dynamic Suppression."""
        y_pred, mode, _ = self.combine_predictions_with_proba(router_probs, pred_e1, pred_e2)
        return y_pred, mode

    def _route_and_predict(
        self,
        x: dict[str, float],
        router_proba: dict[int, float],
        with_proba: bool = False,
    ) -> tuple[int | None, RoutingMode, int | None, dict[int, float]]:
        """Execute Hard or Soft Dynamic Suppression routing from router probabilities."""
        if not router_proba:
            if with_proba:
                proba = dict(self.expert_1.predict_proba_one(x) or {})
                y_pred = max(proba, key=proba.__getitem__) if proba else self.expert_1.predict_one(x)
                return y_pred, "cold_start", None, proba
            return self.expert_1.predict_one(x), "cold_start", None, {}

        best_group = max(router_proba, key=router_proba.__getitem__)
        confidence = float(router_proba[best_group])

        if confidence + _BOUNDARY_EPS >= self.router_config.confidence_threshold:
            expert = self.expert_1 if best_group == 0 else self.expert_2
            mode: RoutingMode = "hard_g0" if best_group == 0 else "hard_g1"
            if with_proba:
                proba = dict(expert.predict_proba_one(x) or {})
                y_pred = max(proba, key=proba.__getitem__) if proba else expert.predict_one(x)
                return y_pred, mode, best_group, proba
            return expert.predict_one(x), mode, best_group, {}

        pred_e1 = self.expert_1.predict_proba_one(x) or {}
        pred_e2 = self.expert_2.predict_proba_one(x) or {}
        y_pred, mode, y_proba = self.combine_predictions_with_proba(router_proba, pred_e1, pred_e2)
        return y_pred, mode, best_group, y_proba

    def predict_proba_one(self, x: dict[str, float]) -> dict[int, float]:
        """Predict normalized class probabilities for a single feature dictionary."""
        router_proba: dict[int, float] = self.router.predict_proba_one(x) or {}
        _, _, _, y_proba = self._route_and_predict(x, router_proba, with_proba=True)
        return y_proba

    def predict_with_diagnostics(self, x: dict[str, float]) -> RoutingDiagnostics:
        """Predict class label for ``x`` and return probabilities, routing mode, and timings."""
        t_start = time.perf_counter_ns()
        router_proba: dict[int, float] = self.router.predict_proba_one(x) or {}
        t_router = time.perf_counter_ns() - t_start

        y_pred, mode, best_group, y_proba = self._route_and_predict(
            x, router_proba, with_proba=True
        )
        return RoutingDiagnostics(
            y_pred=y_pred,
            routing_mode=mode,
            y_proba=y_proba,
            router_pred_group=best_group,
            router_proba=dict(router_proba),
            router_latency_ns=t_router,
            total_latency_ns=time.perf_counter_ns() - t_start,
        )

    def predict_one(self, x: dict[str, float]) -> int | None:
        """Predict the integer class label without timing overhead (used for holdouts)."""
        router_proba: dict[int, float] = self.router.predict_proba_one(x) or {}
        y_pred, _, _, _ = self._route_and_predict(x, router_proba, with_proba=False)
        return y_pred

    def learn_one(self, x: dict[str, float], y_true: int) -> None:
        """Update the router on ``true_group`` and only the expert owning ``y_true``."""
        true_group = label_to_group(y_true, group_0_ids=self.group_0_ids)
        self.router.learn_one(x, true_group)
        if true_group == 0:
            self.expert_1.learn_one(x, y_true)
        else:
            self.expert_2.learn_one(x, y_true)
