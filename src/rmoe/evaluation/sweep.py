"""Hyperparameter sensitivity and ablation sweep for R-MoE routing constants."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path

import pandas as pd

from rmoe.config import ExperimentConfig
from rmoe.data.labels import DatasetSchema
from rmoe.data.stream import prepare_dataframe_stream_and_holdouts
from rmoe.evaluation.runner import build_model, run_prequential_evaluation


@dataclass(frozen=True)
class ThresholdSweepSpec:
    """Grid/OAT specification for routing constants (tau, lambda, uncertainty_margin)."""

    confidence_thresholds: tuple[float, ...] = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
    penalty_factors: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50, 0.70, 1.00)
    uncertainty_margins: tuple[float, ...] = (0.00, 0.05, 0.10, 0.15, 0.20)
    mode: str = "oat"  # "oat" (one-at-a-time around baseline) or "grid"


def build_parameter_tuples(
    spec: ThresholdSweepSpec,
    baseline_tau: float = 0.65,
    baseline_lambda: float = 0.30,
    baseline_margin: float = 0.10,
) -> list[tuple[str, float, float, float]]:
    """Generate unique ``(sweep_axis, tau, lambda, U)`` combinations."""
    combos: list[tuple[str, float, float, float]] = []
    seen: set[tuple[float, float, float]] = set()

    if spec.mode == "grid":
        for tau in spec.confidence_thresholds:
            for lam in spec.penalty_factors:
                for u in spec.uncertainty_margins:
                    key = (round(tau, 6), round(lam, 6), round(u, 6))
                    if key not in seen:
                        seen.add(key)
                        combos.append(("grid", tau, lam, u))
        return combos

    # One-at-a-time sensitivity around the paper baseline (0.65, 0.30, 0.10)
    for tau in spec.confidence_thresholds:
        key = (round(tau, 6), round(baseline_lambda, 6), round(baseline_margin, 6))
        if key not in seen:
            seen.add(key)
            combos.append(("tau", tau, baseline_lambda, baseline_margin))

    for lam in spec.penalty_factors:
        key = (round(baseline_tau, 6), round(lam, 6), round(baseline_margin, 6))
        if key not in seen:
            seen.add(key)
            combos.append(("penalty_factor", baseline_tau, lam, baseline_margin))

    for u in spec.uncertainty_margins:
        key = (round(baseline_tau, 6), round(baseline_lambda, 6), round(u, 6))
        if key not in seen:
            seen.add(key)
            combos.append(("uncertainty_margin", baseline_tau, baseline_lambda, u))

    return combos


def run_threshold_sweep(
    base_config: ExperimentConfig,
    df: pd.DataFrame,
    schema: DatasetSchema,
    spec: ThresholdSweepSpec,
    max_samples: int | None = None,
    axis_filter: str | None = None,
) -> pd.DataFrame:
    """Evaluate R-MoE across routing parameter tuples on a fixed shuffled stream.

    Using a fixed shuffle + holdout split ensures observed differences stem
    strictly from the routing constants rather than sample ordering variance.
    """
    work_df = df.sample(frac=1.0, random_state=base_config.seed).reset_index(drop=True)
    if max_samples is not None and max_samples < len(work_df):
        work_df = work_df.iloc[:max_samples].reset_index(drop=True)

    tuples = build_parameter_tuples(
        spec=spec,
        baseline_tau=base_config.router.confidence_threshold,
        baseline_lambda=base_config.router.penalty_factor,
        baseline_margin=base_config.router.uncertainty_margin,
    )
    if axis_filter is not None and axis_filter != "all":
        tuples = [t for t in tuples if t[0] == axis_filter]

    rows: list[dict[str, float | int | str | None]] = []
    for axis, tau, lam, margin in tuples:
        router_cfg = replace(
            base_config.router,
            confidence_threshold=tau,
            penalty_factor=lam,
            uncertainty_margin=margin,
        )
        cfg = replace(base_config, model_type="rmoe", router=router_cfg)
        train_stream, h0, h1 = prepare_dataframe_stream_and_holdouts(
            df=work_df,
            schema=schema,
            holdout_per_group=cfg.holdout_per_group,
            seed=cfg.seed,
        )
        model = build_model(cfg, group_0_ids=schema.group_0_ids)
        res = run_prequential_evaluation(
            model=model,
            data_stream=train_stream,
            holdout_group_0=h0,
            holdout_group_1=h1,
            config=cfg,
            group_0_ids=schema.group_0_ids,
        )

        total = max(1, res.total_samples)
        counts = res.routing_mode_counts
        hard_cnt = counts.get("hard_g0", 0) + counts.get("hard_g1", 0)
        confused_cnt = counts.get("soft_confused", 0)
        suppress_cnt = counts.get("soft_suppress_e1", 0) + counts.get("soft_suppress_e2", 0)

        rows.append(
            {
                "sweep_axis": axis,
                "tau": tau,
                "penalty_factor": lam,
                "uncertainty_margin": margin,
                "total_samples": res.total_samples,
                "mean_accuracy": res.summary.get("mean_accuracy"),
                "post_drift_min_accuracy": res.summary.get("post_drift_min_accuracy"),
                "final_accuracy": res.summary.get("final_accuracy"),
                "mean_kappa": res.summary.get("mean_kappa"),
                "mean_macro_f1": res.summary.get("mean_macro_f1"),
                "avg_forgetting": res.summary.get("avg_forgetting"),
                "final_forgetting": res.summary.get("final_forgetting"),
                "accuracy_variance": res.summary.get("accuracy_variance"),
                "recovery_slope_per_1k": res.summary.get("recovery_slope_per_1k"),
                "router_auc_accuracy": res.summary.get("router_auc_accuracy"),
                "hard_routing_pct": 100.0 * hard_cnt / total,
                "soft_confused_pct": 100.0 * confused_cnt / total,
                "soft_suppressed_pct": 100.0 * suppress_cnt / total,
                "router_mean_us": res.latency_summary.get("router", {}).get("mean_us", 0.0),
                "predict_mean_us": res.latency_summary.get("predict_total", {}).get("mean_us", 0.0),
                "learn_mean_us": res.latency_summary.get("learn", {}).get("mean_us", 0.0),
            }
        )

    return pd.DataFrame(rows)


def save_sweep_artifacts(results_df: pd.DataFrame, output_dir: Path) -> Path:
    """Save sweep CSV and top-ranked parameter summary JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sweep_results.csv"
    results_df.to_csv(csv_path, index=False)

    ranked = results_df.sort_values(
        by=["mean_accuracy", "post_drift_min_accuracy", "final_forgetting"],
        ascending=[False, False, True],
    )
    best_row = ranked.iloc[0].to_dict() if not ranked.empty else {}
    (output_dir / "best_params.json").write_text(
        json.dumps(best_row, indent=2),
        encoding="utf-8",
    )
    return csv_path
