"""Phase 0: Train and export the unified multi-domain ResilientMoE production artifact."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from rmoe.config import ExpertConfig, RouterConfig, default_agile_expert_config
from rmoe.data.labels import CANONICAL_CICFLOWMETER_FEATURES, GROUP_0_LABELS
from rmoe.data.registry_helpers import split_unified_train_and_eval  # noqa: F401
from rmoe.evaluation.metrics import OnlineCalibrationTracker
from rmoe.models.registry import compute_reference_stats, save_model_bundle
from rmoe.models.rmoe import ResilientMoE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and export a clean unified ResilientMoE bundle for live IDS deployment."
    )
    parser.add_argument(
        "--cicids-csv",
        type=Path,
        default=Path("data/processed/cicids2017.csv"),
    )
    parser.add_argument(
        "--ciciot-csv",
        type=Path,
        default=Path("data/processed/ciciot2023.csv"),
    )
    parser.add_argument(
        "--version",
        default="v1.0.0-unified",
    )
    parser.add_argument(
        "--eval-size",
        type=int,
        default=6000,
        help="Total frozen ground-truth samples held out for Manual Health Checks.",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional cap on training rows (for fast smoke tests).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/models"),
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("data/eval"),
    )
    return parser.parse_args()


def evaluate_frozen_holdout(
    model: ResilientMoE,
    eval_df: pd.DataFrame,
    feature_names: tuple[str, ...] = CANONICAL_CICFLOWMETER_FEATURES,
) -> dict[str, float]:
    """Evaluate a trained model on frozen holdout rows without mutating weights."""
    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    latencies_us: list[float] = []
    cal = OnlineCalibrationTracker(n_bins=10, n_classes=6)

    records = eval_df[list(feature_names)].to_dict(orient="records")
    labels = eval_df["Label_encoded"].astype(int).tolist()

    for x_row, y_true in zip(records, labels, strict=True):
        diag = model.predict_with_diagnostics(x_row)
        y_pred = diag.y_pred if diag.y_pred is not None else -1
        y_true_list.append(y_true)
        y_pred_list.append(y_pred)
        latencies_us.append(diag.total_latency_ns / 1_000.0)
        if diag.y_proba:
            cal.update(y_true, diag.y_proba)

    y_true_arr = np.asarray(y_true_list)
    y_pred_arr = np.asarray(y_pred_list)

    # Binary Benign (0) vs Malicious (!= 0) FPR / FNR
    benign_mask = y_true_arr == 0
    malicious_mask = y_true_arr != 0
    fpr = float(np.mean(y_pred_arr[benign_mask] != 0)) if np.any(benign_mask) else 0.0
    fnr = float(np.mean(y_pred_arr[malicious_mask] == 0)) if np.any(malicious_mask) else 0.0
    cal_sum = cal.summary()

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_precision": float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "fpr": fpr,
        "fnr": fnr,
        "ece": float(cal_sum["ece"]) if cal_sum["ece"] is not None else 0.0,
        "brier_score": float(cal_sum["brier_score"]) if cal_sum["brier_score"] is not None else 0.0,
        "avg_latency_us": float(np.mean(latencies_us)),
    }


def main() -> None:
    args = parse_args()
    df_2017 = pd.read_csv(args.cicids_csv)
    df_2017["dataset_origin"] = "cicids2017"
    df_2023 = pd.read_csv(args.ciciot_csv)
    df_2023["dataset_origin"] = "ciciot2023"

    combined = pd.concat([df_2017, df_2023], axis=0, ignore_index=True)
    train_df, eval_df = split_unified_train_and_eval(
        combined=combined,
        eval_size=args.eval_size,
        seed=args.seed,
        max_train_rows=args.max_train_rows,
    )

    # Save frozen ground-truth holdout separately from training & live monitoring DB
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    eval_path = args.eval_dir / f"{args.version}_holdout.csv"
    eval_out = eval_df.copy()
    eval_out.insert(0, "sample_id", [f"eval_{i:06d}" for i in range(len(eval_out))])
    eval_out.to_csv(eval_path, index=False)
    print(f"Saved {len(eval_out)} frozen holdout rows to {eval_path}", flush=True)

    router_cfg = RouterConfig(
        confidence_threshold=0.65,
        penalty_factor=0.30,
        uncertainty_margin=0.05,
        seed=args.seed,
    )
    stable_cfg = ExpertConfig(seed=args.seed)
    agile_cfg = default_agile_expert_config()
    model = ResilientMoE(
        router_config=router_cfg,
        stable_config=stable_cfg,
        agile_config=agile_cfg,
        group_0_ids=GROUP_0_LABELS,
        seed=args.seed,
    )

    feature_cols = list(CANONICAL_CICFLOWMETER_FEATURES)
    t_start = time.perf_counter()
    # Stream rows in batches to avoid huge full-table Python dict allocation at once
    batch_size = 50_000
    total_train = len(train_df)
    for start in range(0, total_train, batch_size):
        chunk = train_df.iloc[start : start + batch_size]
        records = chunk[feature_cols].to_dict(orient="records")
        labels = chunk["Label_encoded"].astype(int).tolist()
        for offset, (x_row, y_true) in enumerate(zip(records, labels, strict=True), start=start + 1):
            model.learn_one(x_row, y_true)
            if offset % 100_000 == 0:
                elapsed = time.perf_counter() - t_start
                print(f"[train_export] Trained {offset}/{total_train} rows ({elapsed:.1f}s)", flush=True)

    train_elapsed = time.perf_counter() - t_start
    print(f"Training completed in {train_elapsed:.1f}s over {total_train} rows.", flush=True)

    baseline_metrics = evaluate_frozen_holdout(model, eval_df)
    print("Frozen Holdout Baseline Metrics:", baseline_metrics, flush=True)

    ref_sample = train_df.sample(n=min(100_000, len(train_df)), random_state=args.seed)
    ref_stats = compute_reference_stats(ref_sample)

    bundle_dir = args.output_root / args.version
    manifest = save_model_bundle(
        model=model,
        version=args.version,
        dataset_source="cicids2017+ciciot2023",
        trained_samples=total_train,
        eval_holdout_samples=len(eval_out),
        baseline_metrics=baseline_metrics,
        reference_stats=ref_stats,
        output_dir=bundle_dir,
    )
    print(f"Exported model bundle {manifest.version} (sha256={manifest.artifact_sha256[:12]}...) to {bundle_dir}", flush=True)


if __name__ == "__main__":
    main()
