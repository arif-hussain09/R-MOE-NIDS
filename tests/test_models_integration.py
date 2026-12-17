"""End-to-end integration tests on synthetic streaming data for all 3 models."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from rmoe.config import ExperimentConfig, load_config
from rmoe.data.labels import CICIDS2017_SCHEMA
from rmoe.data.stream import (
    generate_synthetic_nids_dataframe,
    prepare_dataframe_stream_and_holdouts,
)
from rmoe.evaluation.runner import build_model, run_prequential_evaluation
from rmoe.visualization.plots import (
    plot_experiment_metrics,
    plot_reliability_diagram,
    plot_router_metrics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_base_experiment_yaml() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "base_experiment.yaml")
    assert cfg.model_type == "rmoe"
    assert cfg.router.confidence_threshold == pytest.approx(0.65)
    assert cfg.router.penalty_factor == pytest.approx(0.30)
    assert cfg.router.uncertainty_margin == pytest.approx(0.10)

    cicids_cfg = load_config(REPO_ROOT / "configs" / "cicids2017.yaml")
    assert cicids_cfg.dataset == "cicids2017"
    assert cicids_cfg.drift_point == 200_000

    iot_cfg = load_config(REPO_ROOT / "configs" / "ciciot2023.yaml")
    assert iot_cfg.dataset == "ciciot2023"
    assert iot_cfg.drift_point == 200_000


@pytest.mark.parametrize("model_type", ["naive_bayes", "hat", "rmoe"])
@pytest.mark.parametrize("drift_mode", ["none", "sudden"])
def test_prequential_smoke_runs_all_models(
    tmp_path: Path,
    synthetic_df,
    fast_experiment_config: ExperimentConfig,
    model_type: str,
    drift_mode: str,
) -> None:
    cfg = replace(
        fast_experiment_config,
        model_type=model_type,  # type: ignore[arg-type]
        drift_mode=drift_mode,  # type: ignore[arg-type]
        output_dir=tmp_path,
    )
    train_stream, holdout_g0, holdout_g1 = prepare_dataframe_stream_and_holdouts(
        df=synthetic_df,
        schema=CICIDS2017_SCHEMA,
        holdout_per_group=cfg.holdout_per_group,
        seed=cfg.seed,
    )
    model = build_model(cfg)
    result = run_prequential_evaluation(
        model=model,
        data_stream=train_stream,
        holdout_group_0=holdout_g0,
        holdout_group_1=holdout_g1,
        config=cfg,
    )

    assert result.total_samples == 1_100  # 1200 - (50 + 50) holdouts
    assert len(result.steps) == 11
    assert 0.0 <= result.summary["mean_accuracy"] <= 1.0  # type: ignore[operator]
    assert result.latency_summary["predict_total"]["mean_us"] > 0.0
    assert result.summary["ece"] is not None
    assert result.summary["brier_score"] is not None

    chart_path = plot_experiment_metrics(result, tmp_path / f"{model_type}_{drift_mode}.png")
    assert chart_path.exists()
    cal_path = plot_reliability_diagram(result, tmp_path / f"cal_{model_type}_{drift_mode}.png")
    assert cal_path is not None and cal_path.exists()

    if model_type == "rmoe":
        assert len(result.router_accuracy_values) == 11
        assert sum(result.routing_mode_counts.values()) == 1_100
        assert result.summary["router_ece"] is not None
        router_chart = plot_router_metrics(result, tmp_path / f"router_{drift_mode}.png")
        assert router_chart is not None and router_chart.exists()


def test_rmoe_run_is_reproducible_with_identical_seed(fast_experiment_config: ExperimentConfig) -> None:
    def _run_once() -> dict[str, float | None]:
        df = generate_synthetic_nids_dataframe(n_samples=800, n_features=10, seed=99)
        cfg = replace(fast_experiment_config, seed=99, drift_point=400)
        train_stream, h0, h1 = prepare_dataframe_stream_and_holdouts(
            df=df, schema=CICIDS2017_SCHEMA, holdout_per_group=40, seed=99
        )
        res = run_prequential_evaluation(build_model(cfg), train_stream, h0, h1, cfg)
        return res.summary

    assert _run_once() == _run_once()


def test_cli_scripts_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "data.csv").write_text(
        "f1,f2,Label\n" + "1.0,2.0,BENIGN\n" * 6 + "3.0,4.0,DDoS\n" * 6,
        encoding="cp1252",
    )
    prep_out = tmp_path / "prepared.csv"
    prep_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_data.py"),
            "--dataset",
            "cicids2017",
            "--raw-dir",
            str(raw_dir),
            "--output",
            str(prep_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert prep_proc.returncode == 0, prep_proc.stderr
    assert prep_out.exists()

    run_out = tmp_path / "cli_run"
    run_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_experiment.py"),
            "--config",
            str(REPO_ROOT / "configs" / "base_experiment.yaml"),
            "--model",
            "rmoe",
            "--drift-mode",
            "sudden",
            "--output-dir",
            str(run_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    assert (run_out / "rmoe_sudden" / "summary.json").exists()
    assert (run_out / "rmoe_sudden" / "metrics.png").exists()
    assert (run_out / "rmoe_sudden" / "router_metrics.png").exists()
    assert (run_out / "rmoe_sudden" / "calibration.png").exists()
