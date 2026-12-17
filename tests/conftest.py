"""Shared pytest fixtures for R-MoE unit and integration tests."""

from __future__ import annotations

import pandas as pd
import pytest

from rmoe.config import ExperimentConfig
from rmoe.data.stream import generate_synthetic_nids_dataframe


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Return a deterministic 1,200-row synthetic 6-class NIDS DataFrame."""
    return generate_synthetic_nids_dataframe(n_samples=1_200, n_features=12, seed=42)


@pytest.fixture
def fast_experiment_config() -> ExperimentConfig:
    """Return a compact ExperimentConfig suited for fast unit/integration tests."""
    return ExperimentConfig(
        model_type="rmoe",
        dataset="synthetic",
        synthetic_samples=1_200,
        synthetic_features=12,
        drift_mode="sudden",
        drift_point=500,
        window_size=200,
        log_interval=100,
        holdout_per_group=50,
        seed=42,
    )
