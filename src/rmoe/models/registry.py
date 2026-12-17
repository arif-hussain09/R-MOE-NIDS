"""Versioned model registry, SHA-256 verification, and reference distribution stats."""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rmoe.data.labels import CANONICAL_CICFLOWMETER_FEATURES, CANONICAL_LABEL_TO_ID
from rmoe.models.rmoe import ResilientMoE


@dataclass(frozen=True)
class ModelManifest:
    """Metadata and integrity manifest for a serialized ResilientMoE checkpoint."""

    version: str
    model_type: str
    dataset_source: str
    feature_names: tuple[str, ...]
    label_to_id: dict[str, int]
    group_0_ids: list[int]
    router_config: dict[str, Any]
    trained_samples: int
    eval_holdout_samples: int
    baseline_metrics: dict[str, Any]
    trained_at: str
    artifact_sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_reference_stats(
    df: pd.DataFrame,
    feature_names: tuple[str, ...] = CANONICAL_CICFLOWMETER_FEATURES,
    label_col: str = "Label_encoded",
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute per-feature reference distributions and class priors for drift monitoring."""
    features_stats: dict[str, dict[str, Any]] = {}
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)

    for col in feature_names:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals))
        raw_edges = np.quantile(vals, quantiles)
        # Deduplicate edges for heavily skewed or near-constant network features
        edges = np.unique(raw_edges)
        if len(edges) < 2:
            edges = np.array([mean_val - 1.0, mean_val + 1.0], dtype=np.float64)
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
        counts, _ = np.histogram(vals, bins=edges)
        total = max(1, int(counts.sum()))
        proportions = [float(max(c / total, 1e-6)) for c in counts]
        finite_edges = [float(e) if np.isfinite(e) else (None if e < 0 else None) for e in edges]
        features_stats[col] = {
            "mean": mean_val,
            "std": std_val if std_val > 1e-12 else 1.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "bin_edges": finite_edges,
            "bin_proportions": proportions,
        }

    class_dist: dict[str, float] = {}
    if label_col in df.columns and len(df) > 0:
        vc = df[label_col].value_counts(normalize=True)
        class_dist = {str(int(k)): float(v) for k, v in vc.items()}

    return {
        "n_reference_rows": int(len(df)),
        "feature_count": len(features_stats),
        "features": features_stats,
        "class_distribution": class_dist,
    }


def save_model_bundle(
    model: ResilientMoE,
    version: str,
    dataset_source: str,
    trained_samples: int,
    eval_holdout_samples: int,
    baseline_metrics: dict[str, Any],
    reference_stats: dict[str, Any],
    output_dir: Path,
    feature_names: tuple[str, ...] = CANONICAL_CICFLOWMETER_FEATURES,
) -> ModelManifest:
    """Persist ``model.pkl``, ``manifest.json``, and ``reference_stats.json`` to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_path = out / "model.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)

    sha256 = _sha256_file(model_path)
    manifest = ModelManifest(
        version=version,
        model_type="rmoe",
        dataset_source=dataset_source,
        feature_names=tuple(feature_names),
        label_to_id=dict(CANONICAL_LABEL_TO_ID),
        group_0_ids=sorted(model.group_0_ids),
        router_config=asdict(model.router_config),
        trained_samples=int(trained_samples),
        eval_holdout_samples=int(eval_holdout_samples),
        baseline_metrics=baseline_metrics,
        trained_at=datetime.now(timezone.utc).isoformat(),
        artifact_sha256=sha256,
    )

    manifest_dict = asdict(manifest)
    manifest_dict["feature_names"] = list(manifest.feature_names)
    (out / "manifest.json").write_text(json.dumps(manifest_dict, indent=2), encoding="utf-8")
    (out / "reference_stats.json").write_text(json.dumps(reference_stats, indent=2), encoding="utf-8")
    return manifest


def load_model_bundle(model_dir: Path) -> tuple[ResilientMoE, ModelManifest, dict[str, Any]]:
    """Load and checksum-verify a serialized ResilientMoE bundle from ``model_dir``."""
    base = Path(model_dir)
    manifest_raw = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    model_path = base / "model.pkl"

    actual_sha = _sha256_file(model_path)
    expected_sha = manifest_raw.get("artifact_sha256")
    if actual_sha != expected_sha:
        raise ValueError(
            f"Model checksum mismatch for {model_path}: expected {expected_sha}, got {actual_sha}."
        )

    with model_path.open("rb") as handle:
        model: ResilientMoE = pickle.load(handle)

    manifest = ModelManifest(
        version=manifest_raw["version"],
        model_type=manifest_raw["model_type"],
        dataset_source=manifest_raw["dataset_source"],
        feature_names=tuple(manifest_raw["feature_names"]),
        label_to_id={str(k): int(v) for k, v in manifest_raw["label_to_id"].items()},
        group_0_ids=[int(x) for x in manifest_raw["group_0_ids"]],
        router_config=dict(manifest_raw["router_config"]),
        trained_samples=int(manifest_raw["trained_samples"]),
        eval_holdout_samples=int(manifest_raw["eval_holdout_samples"]),
        baseline_metrics=dict(manifest_raw["baseline_metrics"]),
        trained_at=str(manifest_raw["trained_at"]),
        artifact_sha256=str(expected_sha),
    )
    reference_stats = json.loads((base / "reference_stats.json").read_text(encoding="utf-8"))
    return model, manifest, reference_stats


def clone_model(model: ResilientMoE) -> ResilientMoE:
    """Return an isolated in-memory clone for non-blocking Health Check evaluation."""
    return pickle.loads(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
