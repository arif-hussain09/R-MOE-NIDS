"""CLI entrypoint for Stage 2 routing constant sensitivity & ablation sweeps."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import yaml

from rmoe.config import load_config
from rmoe.data.labels import CICIDS2017_SCHEMA, get_dataset_schema
from rmoe.data.stream import generate_synthetic_nids_dataframe
from rmoe.evaluation.sweep import (
    ThresholdSweepSpec,
    run_threshold_sweep,
    save_sweep_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run R-MoE parameter sensitivity sweep.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cicids2017.yaml"),
        help="Base experiment YAML config.",
    )
    parser.add_argument(
        "--sweep-config",
        type=Path,
        default=Path("configs/sweep_thresholds.yaml"),
        help="Sweep parameter grid YAML.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional sample cap for fast sweep iteration.",
    )
    parser.add_argument(
        "--drift-point",
        type=int,
        default=None,
        help="Optional drift_point override (recommended when --max-samples is set).",
    )
    parser.add_argument(
        "--axis",
        choices=["all", "tau", "penalty_factor", "uncertainty_margin"],
        default="all",
        help="Optional OAT axis filter for parallel execution.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write sweep_results.csv and best_params.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = load_config(args.config)
    if args.drift_point is not None:
        base_cfg = replace(base_cfg, drift_point=args.drift_point)

    raw_sweep = yaml.safe_load(args.sweep_config.read_text(encoding="utf-8")) or {}
    spec = ThresholdSweepSpec(
        confidence_thresholds=tuple(raw_sweep.get("confidence_thresholds", (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85))),
        penalty_factors=tuple(raw_sweep.get("penalty_factors", (0.10, 0.20, 0.30, 0.50, 0.70, 1.00))),
        uncertainty_margins=tuple(raw_sweep.get("uncertainty_margins", (0.00, 0.05, 0.10, 0.15, 0.20))),
        mode=str(raw_sweep.get("mode", "oat")),
    )

    if base_cfg.dataset == "synthetic":
        import pandas as pd  # noqa: F401

        df = generate_synthetic_nids_dataframe(
            n_samples=base_cfg.synthetic_samples,
            n_features=base_cfg.synthetic_features,
            seed=base_cfg.seed,
        )
        schema = CICIDS2017_SCHEMA
    else:
        import pandas as pd

        if base_cfg.data_path is None:
            raise ValueError(f"data_path must be set when dataset='{base_cfg.dataset}'.")
        df = pd.read_csv(base_cfg.data_path)
        schema = get_dataset_schema(base_cfg.dataset)

    results_df = run_threshold_sweep(
        base_config=base_cfg,
        df=df,
        schema=schema,
        spec=spec,
        max_samples=args.max_samples,
        axis_filter=args.axis,
    )
    out_dir = args.output_dir or (Path(base_cfg.output_dir) / "sweep")
    csv_path = save_sweep_artifacts(results_df, out_dir)
    print(f"Saved {len(results_df)} sweep rows to {csv_path}")
    print(
        results_df[
            [
                "sweep_axis",
                "tau",
                "penalty_factor",
                "uncertainty_margin",
                "mean_accuracy",
                "post_drift_min_accuracy",
                "final_forgetting",
                "recovery_slope_per_1k",
                "hard_routing_pct",
                "predict_mean_us",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
