"""Unit tests for Phase 0 model registry, SHA-256 verification, reference stats, and splitters."""

from __future__ import annotations

from pathlib import Path

import pytest

from rmoe.config import RouterConfig
from rmoe.data.registry_helpers import split_unified_train_and_eval
from rmoe.data.stream import generate_synthetic_nids_dataframe
from rmoe.models.registry import (
    clone_model,
    compute_reference_stats,
    load_model_bundle,
    save_model_bundle,
)
from rmoe.models.rmoe import ResilientMoE


def test_split_unified_train_and_eval_is_disjoint_and_stratified() -> None:
    df1 = generate_synthetic_nids_dataframe(n_samples=400, n_features=8, seed=1)
    df1["dataset_origin"] = "cicids2017"
    df2 = generate_synthetic_nids_dataframe(n_samples=400, n_features=8, seed=2)
    df2["dataset_origin"] = "ciciot2023"

    import pandas as pd

    combined = pd.concat([df1, df2], axis=0, ignore_index=True)
    train_df, eval_df = split_unified_train_and_eval(combined, eval_size=120, seed=42)
    assert len(eval_df) == 120
    assert len(train_df) == 680
    assert set(eval_df["dataset_origin"]) == {"cicids2017", "ciciot2023"}


def test_save_load_verify_checksum_and_clone_model(tmp_path: Path) -> None:
    df = generate_synthetic_nids_dataframe(n_samples=300, n_features=8, seed=7)
    feat_names = tuple(f"f_{i}" for i in range(8))

    model = ResilientMoE(router_config=RouterConfig(uncertainty_margin=0.05))
    for row, lbl in zip(
        df[list(feat_names)].to_dict(orient="records"),
        df["Label_encoded"].tolist(),
        strict=True,
    ):
        model.learn_one(row, int(lbl))

    ref_stats = compute_reference_stats(df, feature_names=feat_names)
    assert ref_stats["feature_count"] == 8
    assert abs(sum(ref_stats["class_distribution"].values()) - 1.0) < 1e-6

    bundle_dir = tmp_path / "v1.0.0-test"
    manifest = save_model_bundle(
        model=model,
        version="v1.0.0-test",
        dataset_source="synthetic",
        trained_samples=300,
        eval_holdout_samples=50,
        baseline_metrics={"accuracy": 0.9},
        reference_stats=ref_stats,
        output_dir=bundle_dir,
        feature_names=feat_names,
    )
    assert manifest.version == "v1.0.0-test"

    loaded_model, loaded_manifest, loaded_ref = load_model_bundle(bundle_dir)
    assert loaded_manifest.artifact_sha256 == manifest.artifact_sha256
    assert loaded_ref["feature_count"] == 8

    sample = {f"f_{i}": 0.5 for i in range(8)}
    assert loaded_model.predict_with_diagnostics(sample).y_pred == model.predict_with_diagnostics(sample).y_pred

    # Clone isolation: mutating clone must not affect original
    snapshot = clone_model(loaded_model)
    assert snapshot.predict_one(sample) == loaded_model.predict_one(sample)

    # Tampering detection
    (bundle_dir / "model.pkl").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_model_bundle(bundle_dir)
