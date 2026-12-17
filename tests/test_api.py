"""End-to-end FastAPI integration tests using TestClient."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from rmoe.api.app import create_app
from rmoe.config import RouterConfig
from rmoe.data.labels import CANONICAL_CICFLOWMETER_FEATURES
from rmoe.models.registry import compute_reference_stats, save_model_bundle
from rmoe.models.rmoe import ResilientMoE


def _make_canonical_df(n_rows: int = 100, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {col: rng.normal(loc=0.0, scale=1.0, size=n_rows) for col in CANONICAL_CICFLOWMETER_FEATURES}
    labels = rng.choice([0, 1, 2, 3, 4, 5], size=n_rows)
    for idx, col in enumerate(CANONICAL_CICFLOWMETER_FEATURES[:6]):
        data[col] = data[col] + (labels == idx) * 3.0
    df = pd.DataFrame(data)
    df["Label_encoded"] = labels
    df["sample_id"] = [f"eval_{i:04d}" for i in range(n_rows)]
    return df


def test_fastapi_endpoints_ingest_alerts_health_check_and_drift(tmp_path: Path) -> None:
    df = _make_canonical_df(n_rows=100, seed=5)
    model = ResilientMoE(router_config=RouterConfig(uncertainty_margin=0.05))
    for row, lbl in zip(
        df[list(CANONICAL_CICFLOWMETER_FEATURES)].to_dict(orient="records"),
        df["Label_encoded"].tolist(),
        strict=True,
    ):
        model.learn_one(row, int(lbl))

    bundle_dir = tmp_path / "model"
    save_model_bundle(
        model=model,
        version="v1.0.0-api-test",
        dataset_source="synthetic",
        trained_samples=100,
        eval_holdout_samples=30,
        baseline_metrics={"macro_f1": 0.90, "accuracy": 0.90},
        reference_stats=compute_reference_stats(df),
        output_dir=bundle_dir,
    )
    eval_csv = tmp_path / "eval.csv"
    df.iloc[:30].to_csv(eval_csv, index=False)

    app = create_app(
        runtime_config_path=tmp_path / "nonexistent.yaml",
        runtime_overrides={
            "runtime": {
                "model_dir": str(bundle_dir),
                "eval_dataset_path": str(eval_csv),
                "db_path": str(tmp_path / "test_ids.db"),
                "backup_dir": str(tmp_path / "backups"),
            },
            "storage": {"batch_size": 1, "flush_interval_seconds": 0.1},
        },
    )

    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200

        sample_feats = {col: float(df.iloc[0][col]) for col in CANONICAL_CICFLOWMETER_FEATURES}
        ingest_res = client.post(
            "/api/v1/flows/ingest",
            json={
                "flows": [
                    {
                        "source_type": "live",
                        "src_ip": "10.1.1.10",
                        "dst_ip": "10.1.1.20",
                        "src_port": 50000,
                        "dst_port": 80,
                        "protocol": "TCP",
                        "features": sample_feats,
                    }
                ]
            },
        )
        assert ingest_res.status_code == 200
        assert ingest_res.json()["accepted"] == 1

        time.sleep(0.35)
        overview = client.get("/api/v1/overview").json()
        assert overview["overview"]["total_flows"] >= 1

        flows = client.get("/api/v1/flows").json()["flows"]
        assert len(flows) >= 1
        fid = flows[0]["flow_id"]
        assert client.get(f"/api/v1/flows/{fid}").status_code == 200

        # Trigger non-blocking Manual Health Check
        hc_res = client.post("/api/v1/health-checks/run", json={"sample_size": 15, "seed": 42})
        assert hc_res.status_code == 200
        assert hc_res.json()["report"]["sample_size"] == 15

        # Backup endpoint
        bk = client.post("/api/v1/storage/backup")
        assert bk.status_code == 200
        assert Path(bk.json()["backup_path"]).exists()
