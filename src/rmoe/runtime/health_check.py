"""Non-blocking Manual Model Health Check runner using an isolated model clone."""

from __future__ import annotations

import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from rmoe.data.labels import CANONICAL_CICFLOWMETER_FEATURES, CANONICAL_ID_TO_LABEL
from rmoe.models.registry import clone_model
from rmoe.models.rmoe import ResilientMoE
from rmoe.runtime.ingestion import validate_and_prepare_features
from rmoe.storage.database import MonitoringDatabase


def compute_explicit_health_score(macro_f1: float, accuracy: float, fpr: float) -> float:
    """Explicit composite health score on [0, 100]: 0.50*MacroF1 + 0.30*Acc + 0.20*(1-FPR)."""
    raw = (0.50 * macro_f1) + (0.30 * accuracy) + (0.20 * max(0.0, 1.0 - fpr))
    return float(round(100.0 * max(0.0, min(1.0, raw)), 2))


def run_manual_health_check(
    model_snapshot: ResilientMoE,
    eval_dataset_path: Path | str,
    db: MonitoringDatabase,
    model_version: str,
    sample_size: int = 300,
    seed: int | None = None,
    feature_names: tuple[str, ...] = CANONICAL_CICFLOWMETER_FEATURES,
) -> dict[str, Any]:
    """Evaluate an isolated read-only clone on a random subset of frozen eval data.

    Never interrupts or mutates the live background inference worker.
    """
    eval_path = Path(eval_dataset_path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {eval_path}")

    df = pd.read_csv(eval_path)
    if df.empty:
        raise ValueError(f"Evaluation dataset at {eval_path} is empty.")

    actual_n = min(sample_size, len(df))
    rng_seed = seed if seed is not None else random.SystemRandom().randint(1, 10_000_000)
    sampled = df.sample(n=actual_n, random_state=rng_seed).reset_index(drop=True)

    # Isolate evaluation in a snapshot copy so live inference is completely unaffected
    eval_model = clone_model(model_snapshot)

    sample_ids = (
        sampled["sample_id"].astype(str).tolist()
        if "sample_id" in sampled.columns
        else [f"row_{i}" for i in range(actual_n)]
    )
    y_true_list = sampled["Label_encoded"].astype(int).tolist()
    y_pred_list: list[int] = []
    latencies_us: list[float] = []

    raw_rows = sampled[list(feature_names)].to_dict(orient="records")
    for raw_row in raw_rows:
        features = validate_and_prepare_features(raw_row, expected_features=feature_names)
        t0 = time.perf_counter_ns()
        y_pred = eval_model.predict_one(features)
        latencies_us.append((time.perf_counter_ns() - t0) / 1_000.0)
        y_pred_list.append(int(y_pred) if y_pred is not None else -1)

    y_true_arr = np.asarray(y_true_list, dtype=int)
    y_pred_arr = np.asarray(y_pred_list, dtype=int)

    correct_count = int(np.sum(y_true_arr == y_pred_arr))
    incorrect_count = int(actual_n - correct_count)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_prec = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    benign_mask = y_true_arr == 0
    mal_mask = y_true_arr != 0
    fpr = float(np.mean(y_pred_arr[benign_mask] != 0)) if np.any(benign_mask) else 0.0
    fnr = float(np.mean(y_pred_arr[mal_mask] == 0)) if np.any(mal_mask) else 0.0

    labels_order = sorted(CANONICAL_ID_TO_LABEL.keys())
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_order).tolist()

    per_class: dict[str, dict[str, float | int]] = {}
    p_cls = precision_score(y_true_arr, y_pred_arr, labels=labels_order, average=None, zero_division=0)
    r_cls = recall_score(y_true_arr, y_pred_arr, labels=labels_order, average=None, zero_division=0)
    f_cls = f1_score(y_true_arr, y_pred_arr, labels=labels_order, average=None, zero_division=0)
    for idx, cid in enumerate(labels_order):
        cname = CANONICAL_ID_TO_LABEL[cid]
        per_class[cname] = {
            "precision": float(p_cls[idx]),
            "recall": float(r_cls[idx]),
            "f1": float(f_cls[idx]),
            "support": int(np.sum(y_true_arr == cid)),
        }

    health_score = compute_explicit_health_score(macro_f1=macro_f1, accuracy=acc, fpr=fpr)
    prev_checks = db.list_health_checks(limit=1)
    prev = prev_checks[0] if prev_checks else None
    comparison = (
        {
            "previous_check_id": prev["check_id"],
            "previous_run_at": prev["run_at"],
            "accuracy_delta": round(acc - float(prev["accuracy"]), 4),
            "macro_f1_delta": round(macro_f1 - float(prev["macro_f1"]), 4),
            "health_score_delta": round(health_score - float(prev["health_score"]), 2),
        }
        if prev is not None
        else None
    )

    report = {
        "check_id": f"hc_{uuid.uuid4().hex[:12]}",
        "run_at": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "sample_size": actual_n,
        "correct_count": correct_count,
        "incorrect_count": incorrect_count,
        "sample_ids": sample_ids,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "fpr": fpr,
        "fnr": fnr,
        "per_class": per_class,
        "confusion_matrix": cm,
        "avg_latency_us": float(np.mean(latencies_us)),
        "health_score": health_score,
        "config": {
            "eval_dataset_path": str(eval_path),
            "sample_size": actual_n,
            "seed": rng_seed,
            "score_formula": "100 * (0.50*MacroF1 + 0.30*Accuracy + 0.20*(1-FPR))",
        },
    }
    db.insert_health_check(report)
    report["comparison_with_previous"] = comparison
    return report
