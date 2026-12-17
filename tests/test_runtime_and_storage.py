"""Unit tests for SQLite WAL persistence, 77-feature validator, alerts, health check, and drift."""

from __future__ import annotations

import queue
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rmoe.config import RouterConfig
from rmoe.data.labels import CANONICAL_CICFLOWMETER_FEATURES
from rmoe.models.registry import compute_reference_stats, save_model_bundle
from rmoe.models.rmoe import ResilientMoE
from rmoe.runtime.alerts import AlertPolicy
from rmoe.runtime.drift_monitor import DriftThresholds, OnlineDriftMonitor
from rmoe.runtime.health_check import compute_explicit_health_score, run_manual_health_check
from rmoe.runtime.inference_worker import InferenceWorker
from rmoe.runtime.ingestion import (
    FeatureValidationError,
    envelope_from_row,
    validate_and_prepare_features,
)
from rmoe.storage.batch_writer import AsyncBatchWriter
from rmoe.storage.database import MonitoringDatabase


def _make_canonical_df(n_rows: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {col: rng.normal(loc=0.0, scale=1.0, size=n_rows) for col in CANONICAL_CICFLOWMETER_FEATURES}
    labels = rng.choice([0, 1, 2, 3, 4, 5], size=n_rows)
    for idx, col in enumerate(CANONICAL_CICFLOWMETER_FEATURES[:6]):
        data[col] = data[col] + (labels == idx) * 3.0
    df = pd.DataFrame(data)
    df["Label_encoded"] = labels
    df["sample_id"] = [f"eval_{i:04d}" for i in range(n_rows)]
    return df


def test_validate_and_prepare_features_handles_aliases_and_rejects_bad_rows() -> None:
    good = {col: 1.5 for col in CANONICAL_CICFLOWMETER_FEATURES}
    # Replace Destination Port with CIC-IoT-2023 alias Dst Port
    del good["Destination Port"]
    good["Dst Port"] = 443
    cleaned = validate_and_prepare_features(good)
    assert len(cleaned) == 77
    assert cleaned["Destination Port"] == 443.0

    # Reject Inf / NaN / Missing
    bad_nan = dict(good)
    bad_nan["Flow Duration"] = float("nan")
    with pytest.raises(FeatureValidationError, match="Non-finite"):
        validate_and_prepare_features(bad_nan)

    bad_missing = dict(good)
    del bad_missing["Flow Duration"]
    with pytest.raises(FeatureValidationError, match="Missing"):
        validate_and_prepare_features(bad_missing)


def test_alert_policy_severity_levels() -> None:
    policy = AlertPolicy()
    assert policy.classify_severity(0, 0.99, "hard_g0") is None
    assert policy.classify_severity(3, 0.85, "hard_g1") == "Critical"
    assert policy.classify_severity(5, 0.82, "hard_g1") == "Critical"
    assert policy.classify_severity(4, 0.88, "hard_g1") == "Critical"
    assert policy.classify_severity(1, 0.72, "hard_g0") == "High"
    assert policy.classify_severity(2, 0.80, "hard_g0") == "Medium"
    assert policy.classify_severity(1, 0.60, "soft_suppress_e2") == "Medium"
    assert policy.classify_severity(3, 0.45, "soft_confused") == "Low"


def test_inference_worker_sqlite_wal_alerts_health_check_and_drift(tmp_path: Path) -> None:
    df = _make_canonical_df(n_rows=150, seed=11)
    model = ResilientMoE(router_config=RouterConfig(uncertainty_margin=0.05))
    for row, lbl in zip(
        df[list(CANONICAL_CICFLOWMETER_FEATURES)].to_dict(orient="records"),
        df["Label_encoded"].tolist(),
        strict=True,
    ):
        model.learn_one(row, int(lbl))

    ref_stats = compute_reference_stats(df)
    eval_csv = tmp_path / "eval_holdout.csv"
    df.iloc[:40].to_csv(eval_csv, index=False)

    db = MonitoringDatabase(tmp_path / "ids_monitoring.db")
    db.register_model_version(
        version="v1.0.0-test",
        dataset_source="synthetic",
        artifact_path=str(tmp_path),
        sha256="abc123",
        trained_at="2026-12-17T00:00:00Z",
        baseline_metrics={"macro_f1": 0.80, "accuracy": 0.85},
        is_active=True,
    )

    writer = AsyncBatchWriter(db=db, batch_size=10, flush_interval_s=0.1)
    drift_mon = OnlineDriftMonitor(
        reference_stats=ref_stats,
        model_version="v1.0.0-test",
        db=db,
        thresholds=DriftThresholds(window_size=25, psi_warning=0.15),
    )
    q: queue.Queue = queue.Queue(maxsize=100)
    worker = InferenceWorker(
        model=model,
        manifest=save_model_bundle(
            model=model,
            version="v1.0.0-test",
            dataset_source="synthetic",
            trained_samples=150,
            eval_holdout_samples=40,
            baseline_metrics={"macro_f1": 0.80, "accuracy": 0.85},
            reference_stats=ref_stats,
            output_dir=tmp_path / "bundle",
        ),
        reference_stats=ref_stats,
        input_queue=q,
        batch_writer=writer,
        alert_policy=AlertPolicy(),
        drift_monitor=drift_mon,
    )

    # Process shifted flows (huge shift on Destination Port / Flow Duration -> triggers Feature Drift)
    shifted_rows = df.iloc[40:70].to_dict(orient="records")
    for r in shifted_rows:
        r["Destination Port"] = 999999.0
        r["Flow Duration"] = 999999.0
        r["Src IP"] = "192.168.1.50"
        r["Dst IP"] = "10.0.0.5"
        r["Protocol"] = 6
        worker.process_one(envelope_from_row(r, source_type="replayed"))

    # Also process one malformed row -> recorded as error without crashing
    bad_row = dict(shifted_rows[0])
    bad_row["Flow Duration"] = float("nan")
    worker.process_one(envelope_from_row(bad_row, source_type="live"))

    writer.flush_now()
    overview = db.query_overview_stats()
    assert overview["total_flows"] == 31
    assert overview["error_count"] == 1

    # Verify drift event logged
    drift_events = db.list_drift_events()
    assert any(d["drift_type"] == "feature" for d in drift_events)

    # Verify alert status update + audit history if alerts exist
    alerts = db.query_alerts()
    if alerts:
        aid = alerts[0]["alert_id"]
        updated = db.update_alert_status(aid, "investigating", actor="sec_ops", note="Checking IP")
        assert updated is not None and updated["status"] == "investigating"
        assert len(updated["history"]) == 2

    # Run Manual Health Check on frozen eval subset twice to verify comparison delta
    hc1 = run_manual_health_check(model, eval_csv, db, "v1.0.0-test", sample_size=20, seed=1)
    hc2 = run_manual_health_check(model, eval_csv, db, "v1.0.0-test", sample_size=20, seed=2)
    assert hc1["sample_size"] == 20
    assert hc2["comparison_with_previous"] is not None
    assert compute_explicit_health_score(1.0, 1.0, 0.0) == 100.0

    # Verify backup works
    backup_path = db.backup_to(tmp_path / "backup.db")
    assert backup_path.exists()
    db.close()
