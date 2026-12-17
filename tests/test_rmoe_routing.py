"""Deterministic unit tests for ResilientMoE Hard/Soft/Suppression routing & feedback."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from rmoe.config import RouterConfig
from rmoe.models.rmoe import ResilientMoE


@dataclass
class StubEstimator:
    """Minimal stub recording calls and returning deterministic probabilities."""

    proba_out: dict[int, float]
    pred_out: int | None
    predict_one_calls: int = 0
    predict_proba_calls: int = 0
    learn_calls: list[tuple[dict[str, float], int]] = field(default_factory=list)

    def predict_one(self, x: dict[str, float]) -> int | None:
        self.predict_one_calls += 1
        return self.pred_out

    def predict_proba_one(self, x: dict[str, float]) -> dict[int, float]:
        self.predict_proba_calls += 1
        return dict(self.proba_out)

    def learn_one(self, x: dict[str, float], y: int) -> None:
        self.learn_calls.append((x, y))


def _make_stub_rmoe(
    router_proba: dict[int, float],
    e1_proba: dict[int, float] | None = None,
    e2_proba: dict[int, float] | None = None,
    e1_pred: int = 0,
    e2_pred: int = 3,
) -> tuple[ResilientMoE, StubEstimator, StubEstimator, StubEstimator]:
    router = StubEstimator(proba_out=router_proba, pred_out=0)
    expert_1 = StubEstimator(proba_out=e1_proba or {}, pred_out=e1_pred)
    expert_2 = StubEstimator(proba_out=e2_proba or {}, pred_out=e2_pred)
    model = ResilientMoE(
        router_config=RouterConfig(
            confidence_threshold=0.65,
            penalty_factor=0.30,
            uncertainty_margin=0.10,
        ),
        router_estimator=router,
        expert_1_estimator=expert_1,
        expert_2_estimator=expert_2,
    )
    return model, router, expert_1, expert_2


def test_cold_start_falls_back_to_expert_1() -> None:
    model, _, e1, e2 = _make_stub_rmoe(router_proba={}, e1_pred=1, e2_pred=4)
    diag = model.predict_with_diagnostics({"f_0": 1.0})
    assert diag.routing_mode == "cold_start"
    assert diag.y_pred == 1
    assert diag.router_pred_group is None
    assert e1.predict_one_calls == 1
    assert e2.predict_one_calls == 0


def test_hard_routing_selects_single_expert_without_calling_other() -> None:
    model_g0, _, e1, e2 = _make_stub_rmoe(router_proba={0: 0.72, 1: 0.28}, e1_pred=2, e2_pred=5)
    diag_g0 = model_g0.predict_with_diagnostics({"f_0": 0.1})
    assert diag_g0.routing_mode == "hard_g0"
    assert diag_g0.y_pred == 2
    assert e1.predict_one_calls == 1
    assert e2.predict_one_calls == 0
    assert e2.predict_proba_calls == 0

    model_g1, _, e1_b, e2_b = _make_stub_rmoe(router_proba={0: 0.35, 1: 0.65}, e1_pred=2, e2_pred=5)
    diag_g1 = model_g1.predict_with_diagnostics({"f_0": 0.1})
    assert diag_g1.routing_mode == "hard_g1"
    assert diag_g1.y_pred == 5
    assert e2_b.predict_one_calls == 1
    assert e1_b.predict_one_calls == 0


def test_soft_routing_maximum_confusion_suspends_penalties() -> None:
    # Margin |0.47 - 0.53| = 0.06 <= 0.10 -> Scenario 1 (no suppression)
    # Without suppression: label 0 score = 0.53 * 0.90 = 0.477, label 3 score = 0.47 * 0.95 = 0.4465
    # vs label 3 = 0.47 * 0.98 = 0.4606, label 0 = 0.53 * 0.80 = 0.424 -> label 3 wins!
    # If Expert 2 HAD been suppressed by 0.3, label 3 would drop to 0.47 * 0.98 * 0.3 = 0.138 and lose.
    model, _, _, _ = _make_stub_rmoe(
        router_proba={0: 0.53, 1: 0.47},
        e1_proba={0: 0.80},
        e2_proba={3: 0.98},
    )
    diag = model.predict_with_diagnostics({"f_0": 0.5})
    assert diag.routing_mode == "soft_confused"
    assert diag.y_pred == 3


@pytest.mark.parametrize(
    "router_proba",
    [
        {0: 0.55, 1: 0.45},  # IEEE-754 abs(0.45 - 0.55) == 0.10000000000000003
        {0: 0.45, 1: 0.55},
    ],
)
def test_soft_routing_exact_uncertainty_margin_boundary(router_proba: dict[int, float]) -> None:
    model, _, _, _ = _make_stub_rmoe(
        router_proba=router_proba,
        e1_proba={0: 0.60},
        e2_proba={3: 0.60},
    )
    diag = model.predict_with_diagnostics({"f_0": 0.5})
    assert diag.routing_mode == "soft_confused"


def test_soft_routing_empty_expert_probas_returns_none() -> None:
    model, _, _, _ = _make_stub_rmoe(
        router_proba={0: 0.50, 1: 0.50},
        e1_proba={},
        e2_proba={},
    )
    diag = model.predict_with_diagnostics({"f_0": 0.5})
    assert diag.routing_mode == "soft_confused"
    assert diag.y_pred is None


def test_hard_routing_with_single_key_router_proba() -> None:
    model, _, e1, e2 = _make_stub_rmoe(router_proba={0: 1.0}, e1_pred=1, e2_pred=4, e1_proba={1: 0.85, 0: 0.15})
    diag = model.predict_with_diagnostics({"f_0": 0.2})
    assert diag.routing_mode == "hard_g0"
    assert diag.y_pred == 1
    assert diag.y_proba == {1: 0.85, 0: 0.15}
    assert e1.predict_proba_calls == 1
    assert e2.predict_one_calls == 0


def test_soft_routing_normalizes_y_proba() -> None:
    model, _, _, _ = _make_stub_rmoe(
        router_proba={0: 0.50, 1: 0.50},
        e1_proba={0: 0.80, 1: 0.20},
        e2_proba={3: 0.60, 4: 0.40},
    )
    proba = model.predict_proba_one({"f_0": 0.3})
    assert sum(proba.values()) == pytest.approx(1.0)
    assert set(proba.keys()) == {0, 1, 3, 4}


def test_soft_routing_weak_inclination_suppresses_weaker_expert() -> None:
    # Scenario 2: w_g1=0.60, w_g0=0.40 -> margin 0.20 > 0.10 -> suppress Expert 1 by 0.3
    # Score(label 0) = 0.90 * 0.40 * 0.30 = 0.108
    # Score(label 3) = 0.50 * 0.60 * 1.00 = 0.300 -> label 3 wins because Expert 1 is suppressed
    model_s2, _, _, _ = _make_stub_rmoe(
        router_proba={0: 0.40, 1: 0.60},
        e1_proba={0: 0.90},
        e2_proba={3: 0.50},
    )
    diag_s2 = model_s2.predict_with_diagnostics({"f_0": 0.5})
    assert diag_s2.routing_mode == "soft_suppress_e1"
    assert diag_s2.y_pred == 3

    # Scenario 3: w_g0=0.60, w_g1=0.40 -> margin 0.20 > 0.10 -> suppress Expert 2 by 0.3
    # Score(label 0) = 0.50 * 0.60 * 1.00 = 0.300
    # Score(label 3) = 0.90 * 0.40 * 0.30 = 0.108 -> label 0 wins because Expert 2 is suppressed
    model_s3, _, _, _ = _make_stub_rmoe(
        router_proba={0: 0.60, 1: 0.40},
        e1_proba={0: 0.50},
        e2_proba={3: 0.90},
    )
    diag_s3 = model_s3.predict_with_diagnostics({"f_0": 0.5})
    assert diag_s3.routing_mode == "soft_suppress_e2"
    assert diag_s3.y_pred == 0


@pytest.mark.parametrize("y_true,expected_group", [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 1)])
def test_learn_one_isolates_expert_updates_by_true_group(y_true: int, expected_group: int) -> None:
    model, router, e1, e2 = _make_stub_rmoe(router_proba={0: 0.5, 1: 0.5})
    x = {"f_0": 1.2}
    model.learn_one(x, y_true)

    assert router.learn_calls == [(x, expected_group)]
    if expected_group == 0:
        assert e1.learn_calls == [(x, y_true)]
        assert e2.learn_calls == []
    else:
        assert e1.learn_calls == []
        assert e2.learn_calls == [(x, y_true)]
