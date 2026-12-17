"""CLI entrypoint to run Naive Bayes, Monolithic HAT, or R-MoE benchmarks."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from rmoe.config import ExperimentConfig, load_config
from rmoe.data.labels import CICIDS2017_SCHEMA
from rmoe.data.stream import (
    generate_synthetic_nids_dataframe,
    load_processed_csv_stream,
    prepare_dataframe_stream_and_holdouts,
)
from rmoe.evaluation.runner import (
    build_model,
    run_prequential_evaluation,
    save_experiment_summary,
)
from rmoe.visualization.plots import (
    plot_experiment_metrics,
    plot_reliability_diagram,
    plot_router_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run R-MoE or baseline prequential evaluation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base_experiment.yaml"),
        help="Path to YAML experiment config.",
    )
    parser.add_argument(
        "--model",
        choices=["rmoe", "hat", "naive_bayes"],
        default=None,
        help="Override model_type from config.",
    )
    parser.add_argument(
        "--drift-mode",
        choices=["none", "sudden"],
        default=None,
        help="Override drift_mode from config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output_dir from config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg: ExperimentConfig = load_config(args.config)
    if args.model is not None:
        cfg = replace(cfg, model_type=args.model)
    if args.drift_mode is not None:
        cfg = replace(cfg, drift_mode=args.drift_mode)
    if args.output_dir is not None:
        cfg = replace(cfg, output_dir=args.output_dir)

    if cfg.dataset == "synthetic":
        synth_df = generate_synthetic_nids_dataframe(
            n_samples=cfg.synthetic_samples,
            n_features=cfg.synthetic_features,
            seed=cfg.seed,
        )
        train_stream, holdout_g0, holdout_g1 = prepare_dataframe_stream_and_holdouts(
            df=synth_df,
            schema=CICIDS2017_SCHEMA,
            holdout_per_group=cfg.holdout_per_group,
            seed=cfg.seed,
        )
    else:
        if cfg.data_path is None:
            raise ValueError(f"data_path must be set when dataset='{cfg.dataset}'.")
        train_stream, holdout_g0, holdout_g1 = load_processed_csv_stream(
            csv_path=cfg.data_path,
            dataset_name=cfg.dataset,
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

    out_dir = Path(cfg.output_dir) / f"{cfg.model_type}_{cfg.drift_mode}"
    save_experiment_summary(result, out_dir / "summary.json")
    drift_pt = cfg.drift_point if cfg.drift_mode == "sudden" else None
    plot_experiment_metrics(result, out_dir / "metrics.png", drift_point=drift_pt)
    plot_router_metrics(result, out_dir / "router_metrics.png", drift_point=drift_pt)
    plot_reliability_diagram(result, out_dir / "calibration.png")

    print(f"Completed {cfg.model_type} ({cfg.drift_mode}) over {result.total_samples} samples.")
    for k, v in result.summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
