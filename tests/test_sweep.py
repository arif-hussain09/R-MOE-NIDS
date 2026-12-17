"""Unit tests for Stage 2 routing threshold sweep utilities."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from rmoe.config import ExperimentConfig
from rmoe.data.labels import CICIDS2017_SCHEMA
from rmoe.evaluation.sweep import (
    ThresholdSweepSpec,
    build_parameter_tuples,
    run_threshold_sweep,
    save_sweep_artifacts,
)


def test_build_parameter_tuples_oat_and_grid_deduplicate() -> None:
    spec_oat = ThresholdSweepSpec(
        confidence_thresholds=(0.60, 0.65, 0.70),
        penalty_factors=(0.20, 0.30),
        uncertainty_margins=(0.05, 0.10),
        mode="oat",
    )
    oat_tuples = build_parameter_tuples(spec_oat)
    # 3 taus + 1 extra lambda + 1 extra U = 5 unique combinations
    assert len(oat_tuples) == 5

    spec_grid = ThresholdSweepSpec(
        confidence_thresholds=(0.60, 0.70),
        penalty_factors=(0.20, 0.30),
        uncertainty_margins=(0.05, 0.10),
        mode="grid",
    )
    assert len(build_parameter_tuples(spec_grid)) == 8


def test_run_threshold_sweep_produces_metrics_and_artifacts(
    tmp_path: Path,
    synthetic_df,
    fast_experiment_config: ExperimentConfig,
) -> None:
    cfg = replace(fast_experiment_config, drift_point=300, holdout_per_group=30)
    spec = ThresholdSweepSpec(
        confidence_thresholds=(0.60, 0.65),
        penalty_factors=(0.30,),
        uncertainty_margins=(0.10,),
        mode="oat",
    )
    df_res = run_threshold_sweep(
        base_config=cfg,
        df=synthetic_df,
        schema=CICIDS2017_SCHEMA,
        spec=spec,
        max_samples=600,
    )
    assert len(df_res) == 2
    assert set(["tau", "mean_accuracy", "post_drift_min_accuracy", "hard_routing_pct", "predict_mean_us"]).issubset(
        df_res.columns
    )
    csv_path = save_sweep_artifacts(df_res, tmp_path / "sweep")
    assert csv_path.exists()
    assert (tmp_path / "sweep" / "best_params.json").exists()
