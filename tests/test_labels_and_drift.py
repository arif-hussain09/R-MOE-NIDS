"""Unit tests for canonical paper label mappings and sudden drift injection."""

from __future__ import annotations

import pytest

from rmoe.data.labels import (
    CICIDS2017_LABEL_TO_ID,
    GROUP_0_LABELS,
    GROUP_1_LABELS,
    label_to_group,
)
from rmoe.drift.drift_map import SuddenDriftInjector


def test_canonical_paper_label_and_group_mapping() -> None:
    assert CICIDS2017_LABEL_TO_ID == {
        "BENIGN": 0,
        "DoS": 1,
        "PortScan": 2,
        "DDoS": 3,
        "BruteForce": 4,
        "Bot": 5,
    }
    for label_id in GROUP_0_LABELS:
        assert label_to_group(label_id) == 0
    for label_id in GROUP_1_LABELS:
        assert label_to_group(label_id) == 1
    with pytest.raises(ValueError):
        label_to_group(99)


def test_sudden_drift_injector_pre_and_post_drift() -> None:
    injector = SuddenDriftInjector(drift_point=100, seed=42)

    # Pre-drift: every label passes through unchanged
    for label_id in range(6):
        assert injector.transform_label(step=50, y_true=label_id) == label_id
        assert injector.transform_label(step=99, y_true=label_id) == label_id

    # At/after drift_point: deterministic cross-group swap 2 <-> 3 and stable 4, 5
    assert injector.transform_label(step=100, y_true=2) == 3
    assert injector.transform_label(step=101, y_true=3) == 2
    assert injector.transform_label(step=102, y_true=4) == 4
    assert injector.transform_label(step=103, y_true=5) == 5


def test_sudden_drift_injector_is_reproducible_and_probabilistic() -> None:
    inj_a = SuddenDriftInjector(drift_point=10, seed=123)
    inj_b = SuddenDriftInjector(drift_point=10, seed=123)

    seq_a = [inj_a.transform_label(step=i, y_true=0) for i in range(10, 510)]
    seq_b = [inj_b.transform_label(step=i, y_true=0) for i in range(10, 510)]

    assert seq_a == seq_b
    frac_zero = seq_a.count(0) / len(seq_a)
    assert 0.72 <= frac_zero <= 0.88

    # Check DoS (1) -> 80% 1, 20% 0 probabilistic shift
    seq_dos = [inj_a.transform_label(step=i, y_true=1) for i in range(10, 510)]
    frac_one = seq_dos.count(1) / len(seq_dos)
    assert 0.72 <= frac_one <= 0.88
