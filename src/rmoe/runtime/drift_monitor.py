"""Three-way statistical drift detection (Feature, Prediction, Concept) & controlled recovery."""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import norm

from rmoe.data.labels import CANONICAL_ID_TO_LABEL
from rmoe.storage.database import MonitoringDatabase


@dataclass(frozen=True)
class DriftThresholds:
    """Configurable thresholds for Feature, Prediction, and Concept drift alarms."""

    window_size: int = 1000
    psi_warning: float = 0.15
    psi_critical: float = 0.25
    ks_pvalue_threshold: float = 0.01
    prediction_jsd_threshold: float = 0.10
    concept_f1_drop_threshold: float = 0.05


def compute_psi(expected_props: list[float], observed_counts: np.ndarray) -> float:
    """Compute Population Stability Index (PSI) between reference and current bins."""
    total = max(1, int(observed_counts.sum()))
    obs_props = np.maximum(observed_counts / total, 1e-6)
    exp_props = np.maximum(np.asarray(expected_props, dtype=np.float64), 1e-6)
    if len(obs_props) != len(exp_props):
        return 0.0
    return float(np.sum((obs_props - exp_props) * np.log(obs_props / exp_props)))


def compute_ks_against_reference(values: np.ndarray, ref_mean: float, ref_std: float) -> tuple[float, float]:
    """Approximate 1-sample KS statistic & p-value against reference Gaussian parameters."""
    if len(values) < 10 or ref_std <= 1e-12:
        return 0.0, 1.0
    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    cdf_ref = norm.cdf((sorted_vals - ref_mean) / ref_std)
    ecdf_upper = np.arange(1, n + 1) / n
    ecdf_lower = np.arange(0, n) / n
    d_stat = float(max(np.max(np.abs(ecdf_upper - cdf_ref)), np.max(np.abs(cdf_ref - ecdf_lower))))
    # Asymptotic Kolmogorov distribution p-value approximation
    en = np.sqrt(n)
    lam = (en + 0.12 + 0.11 / en) * d_stat
    p_val = float(min(1.0, max(0.0, 2.0 * np.exp(-2.0 * lam * lam)))) if lam > 0 else 1.0
    return d_stat, p_val


class OnlineDriftMonitor:
    """Monitors Feature Drift (PSI/KS), Prediction Drift (JSD), and Concept Drift."""

    def __init__(
        self,
        reference_stats: dict[str, Any],
        model_version: str,
        db: MonitoringDatabase,
        thresholds: DriftThresholds | None = None,
    ) -> None:
        self.reference_stats = reference_stats
        self.model_version = model_version
        self.db = db
        self.thresholds = thresholds or DriftThresholds()

        self._feature_window: deque[dict[str, float]] = deque(maxlen=self.thresholds.window_size)
        self._pred_window: deque[int] = deque(maxlen=self.thresholds.window_size)
        self._samples_since_check = 0
        self.latest_status: dict[str, Any] = {
            "feature_drift": {"score": 0.0, "status": "ok", "affected_features": []},
            "prediction_drift": {"score": 0.0, "status": "ok", "class_shifts": {}},
            "concept_drift": {"score": 0.0, "status": "ok"},
        }

    def observe(self, features: dict[str, float], predicted_class: int) -> list[dict[str, Any]]:
        """Record one validated inference sample; evaluate window drift every ``window_size``."""
        self._feature_window.append(features)
        self._pred_window.append(predicted_class)
        self._samples_since_check += 1

        if len(self._feature_window) >= self.thresholds.window_size and self._samples_since_check >= self.thresholds.window_size:
            self._samples_since_check = 0
            return self.evaluate_data_and_prediction_drift()
        return []

    def evaluate_data_and_prediction_drift(self) -> list[dict[str, Any]]:
        """Evaluate Feature Drift (PSI + KS) and Prediction Drift (JSD) on current window."""
        emitted: list[dict[str, Any]] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        ref_features = self.reference_stats.get("features", {})

        affected: list[dict[str, Any]] = []
        max_psi = 0.0
        for fname, ref in ref_features.items():
            vals = np.array([row[fname] for row in self._feature_window if fname in row], dtype=np.float64)
            if len(vals) < 10:
                continue
            raw_edges = ref.get("bin_edges", [])
            if len(raw_edges) >= 2:
                edges = np.array(
                    [-np.inf if e is None and i == 0 else (np.inf if e is None else float(e)) for i, e in enumerate(raw_edges)],
                    dtype=np.float64,
                )
                counts, _ = np.histogram(vals, bins=edges)
                psi_val = compute_psi(ref["bin_proportions"], counts)
            else:
                psi_val = 0.0

            ks_stat, ks_p = compute_ks_against_reference(vals, float(ref["mean"]), float(ref["std"]))
            max_psi = max(max_psi, psi_val)
            if psi_val >= self.thresholds.psi_warning or ks_p < self.thresholds.ks_pvalue_threshold:
                affected.append(
                    {
                        "feature": fname,
                        "psi": round(psi_val, 4),
                        "ks_stat": round(ks_stat, 4),
                        "ks_pvalue": round(ks_p, 6),
                        "window_mean": round(float(np.mean(vals)), 4),
                        "reference_mean": round(float(ref["mean"]), 4),
                    }
                )

        affected.sort(key=lambda x: x["psi"], reverse=True)
        if max_psi >= self.thresholds.psi_warning:
            sev = "Critical" if max_psi >= self.thresholds.psi_critical else "Medium"
            event = {
                "event_id": f"drift_{uuid.uuid4().hex[:12]}",
                "detected_at": now_iso,
                "drift_type": "feature",
                "drift_score": round(max_psi, 4),
                "severity": sev,
                "affected_features": [a["feature"] for a in affected[:10]],
                "details": {
                    "top_features": affected[:10],
                    "window_size": len(self._feature_window),
                    "recommended_actions": [
                        "Inspect top PSI/KS shifted features for traffic regime changes.",
                        "Trigger a Manual Health Check on the frozen evaluation dataset.",
                        "If persistent, prepare candidate model retraining with operator approval.",
                    ],
                },
                "recovery_status": "pending_investigation",
                "model_version": self.model_version,
            }
            self.db.insert_drift_event(event)
            emitted.append(event)
            self.latest_status["feature_drift"] = {
                "score": round(max_psi, 4),
                "status": "drift_detected",
                "affected_features": affected[:10],
            }
        else:
            self.latest_status["feature_drift"] = {
                "score": round(max_psi, 4),
                "status": "ok",
                "affected_features": affected[:5],
            }

        # Prediction Drift: JSD between rolling predicted classes and reference priors
        ref_dist_raw = self.reference_stats.get("class_distribution", {})
        classes = sorted({int(k) for k in ref_dist_raw} | set(CANONICAL_ID_TO_LABEL.keys()))
        p_ref = np.array([float(ref_dist_raw.get(str(c), 1e-6)) for c in classes], dtype=np.float64)
        p_ref = p_ref / p_ref.sum()

        pred_counts = {c: 0 for c in classes}
        for p in self._pred_window:
            pred_counts[p] = pred_counts.get(p, 0) + 1
        p_cur = np.array([max(pred_counts[c] / max(1, len(self._pred_window)), 1e-6) for c in classes], dtype=np.float64)
        p_cur = p_cur / p_cur.sum()

        jsd_val = float(jensenshannon(p_ref, p_cur, base=2.0) ** 2)
        class_shifts = {
            CANONICAL_ID_TO_LABEL.get(c, str(c)): {
                "reference_pct": round(100.0 * float(p_ref[i]), 2),
                "observed_pct": round(100.0 * float(p_cur[i]), 2),
            }
            for i, c in enumerate(classes)
        }
        if jsd_val >= self.thresholds.prediction_jsd_threshold:
            event = {
                "event_id": f"drift_{uuid.uuid4().hex[:12]}",
                "detected_at": now_iso,
                "drift_type": "prediction",
                "drift_score": round(jsd_val, 4),
                "severity": "High" if jsd_val >= 2 * self.thresholds.prediction_jsd_threshold else "Medium",
                "affected_features": [],
                "details": {
                    "jsd": round(jsd_val, 4),
                    "class_shifts": class_shifts,
                    "recommended_actions": [
                        "Inspect whether traffic shift reflects an active attack wave or benign distribution change.",
                        "Review open alerts and run Manual Health Check.",
                    ],
                },
                "recovery_status": "pending_investigation",
                "model_version": self.model_version,
            }
            self.db.insert_drift_event(event)
            emitted.append(event)
            self.latest_status["prediction_drift"] = {
                "score": round(jsd_val, 4),
                "status": "drift_detected",
                "class_shifts": class_shifts,
            }
        else:
            self.latest_status["prediction_drift"] = {
                "score": round(jsd_val, 4),
                "status": "ok",
                "class_shifts": class_shifts,
            }

        return emitted

    def evaluate_concept_drift(
        self,
        health_report: dict[str, Any],
        baseline_metrics: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Detect Concept Drift / Performance Degradation using verified ground-truth labels."""
        base_f1 = float(baseline_metrics.get("macro_f1", 0.0))
        cur_f1 = float(health_report.get("macro_f1", 0.0))
        f1_drop = max(0.0, base_f1 - cur_f1)

        if f1_drop >= self.thresholds.concept_f1_drop_threshold:
            event = {
                "event_id": f"drift_{uuid.uuid4().hex[:12]}",
                "detected_at": datetime.now(timezone.utc).isoformat(),
                "drift_type": "concept",
                "drift_score": round(f1_drop, 4),
                "severity": "Critical" if f1_drop >= 2 * self.thresholds.concept_f1_drop_threshold else "High",
                "affected_features": [],
                "details": {
                    "baseline_macro_f1": round(base_f1, 4),
                    "observed_macro_f1": round(cur_f1, 4),
                    "f1_drop": round(f1_drop, 4),
                    "health_check_id": health_report.get("check_id"),
                    "recommended_actions": [
                        "Stage candidate retraining on newly labeled/verified traffic.",
                        "Validate candidate model on frozen eval holdout before approval.",
                        "Human authorization required before promoting candidate to production.",
                    ],
                },
                "recovery_status": "pending_investigation",
                "model_version": self.model_version,
            }
            self.db.insert_drift_event(event)
            self.latest_status["concept_drift"] = {"score": round(f1_drop, 4), "status": "drift_detected"}
            return event

        self.latest_status["concept_drift"] = {"score": round(f1_drop, 4), "status": "ok"}
        return None
