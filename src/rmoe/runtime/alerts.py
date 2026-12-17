"""Configurable severity policy and evidence builder for suspicious IDS alerts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rmoe.data.labels import CANONICAL_ID_TO_LABEL
from rmoe.models.base import RoutingDiagnostics


@dataclass(frozen=True)
class AlertPolicy:
    """Severity mapping rules grounded in R-MoE class labels and confidence scores."""

    benign_class_id: int = 0
    min_confidence_for_high: float = 0.65
    critical_confidence_group1: float = 0.80
    critical_confidence_bruteforce: float = 0.85
    low_confidence_cutoff: float = 0.50

    @classmethod
    def from_yaml(cls, path: Path | str) -> AlertPolicy:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            benign_class_id=int(raw.get("benign_class_id", 0)),
            min_confidence_for_high=float(raw.get("min_confidence_for_high", 0.65)),
            critical_confidence_group1=float(raw.get("critical_confidence_group1", 0.80)),
            critical_confidence_bruteforce=float(raw.get("critical_confidence_bruteforce", 0.85)),
            low_confidence_cutoff=float(raw.get("low_confidence_cutoff", 0.50)),
        )

    def classify_severity(
        self,
        predicted_class: int,
        confidence: float,
        routing_mode: str,
    ) -> str | None:
        """Return severity ('Critical'|'High'|'Medium'|'Low') or None for benign predictions."""
        if predicted_class == self.benign_class_id:
            return None

        if routing_mode == "soft_confused" or confidence < self.low_confidence_cutoff:
            return "Low"

        if predicted_class in (3, 5) and confidence >= self.critical_confidence_group1 and routing_mode.startswith("hard"):
            return "Critical"

        if predicted_class == 4 and confidence >= self.critical_confidence_bruteforce and routing_mode.startswith("hard"):
            return "Critical"

        if routing_mode.startswith("soft_") or predicted_class == 2:
            return "Medium"

        if confidence >= self.min_confidence_for_high:
            return "High"

        return "Medium"


def build_alert_evidence(
    diag: RoutingDiagnostics,
    features: dict[str, float],
    reference_stats: dict[str, Any] | None = None,
    top_k_features: int = 5,
) -> dict[str, Any]:
    """Assemble explainable model + feature anomaly evidence for an alert."""
    pred_class = diag.y_pred if diag.y_pred is not None else -1
    pred_label = CANONICAL_ID_TO_LABEL.get(pred_class, f"Class_{pred_class}")

    top_anomalies: list[dict[str, float | str]] = []
    ref_features = (reference_stats or {}).get("features", {})
    if ref_features:
        scored: list[tuple[float, str, float, float]] = []
        for fname, val in features.items():
            ref = ref_features.get(fname)
            if not ref:
                continue
            mean_v = float(ref.get("mean", 0.0))
            std_v = float(ref.get("std", 1.0)) or 1.0
            z_score = abs(float(val) - mean_v) / std_v
            scored.append((z_score, fname, float(val), mean_v))
        scored.sort(reverse=True)
        for z_val, fname, obs, mean_v in scored[:top_k_features]:
            top_anomalies.append(
                {
                    "feature": fname,
                    "observed": round(obs, 4),
                    "reference_mean": round(mean_v, 4),
                    "z_score": round(z_val, 2),
                }
            )

    return {
        "classification_note": f"Suspicious flow predicted as {pred_label} (not a confirmed attack).",
        "routing_mode": diag.routing_mode,
        "router_probabilities": {str(k): round(float(v), 4) for k, v in diag.router_proba.items()},
        "class_probabilities": {
            CANONICAL_ID_TO_LABEL.get(int(k), str(k)): round(float(v), 4)
            for k, v in diag.y_proba.items()
        },
        "top_anomalous_features": top_anomalies,
    }
