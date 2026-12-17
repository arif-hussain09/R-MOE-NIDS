"""Continuous background ResilientMoE inference worker and rollup aggregator."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import numpy as np
import psutil

from rmoe.data.labels import CANONICAL_ID_TO_LABEL
from rmoe.models.registry import ModelManifest
from rmoe.models.rmoe import ResilientMoE
from rmoe.runtime.alerts import AlertPolicy, build_alert_evidence
from rmoe.runtime.drift_monitor import OnlineDriftMonitor
from rmoe.runtime.ingestion import (
    FeatureValidationError,
    FlowEnvelope,
    validate_and_prepare_features,
)
from rmoe.storage.batch_writer import AsyncBatchWriter


class InferenceWorker:
    """Single-writer background worker scoring flows without mutating model weights."""

    def __init__(
        self,
        model: ResilientMoE,
        manifest: ModelManifest,
        reference_stats: dict[str, Any],
        input_queue: queue.Queue[FlowEnvelope],
        batch_writer: AsyncBatchWriter,
        alert_policy: AlertPolicy,
        drift_monitor: OnlineDriftMonitor,
        rollup_bucket_seconds: int = 60,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.model = model
        self.manifest = manifest
        self.reference_stats = reference_stats
        self.input_queue = input_queue
        self.batch_writer = batch_writer
        self.alert_policy = alert_policy
        self.drift_monitor = drift_monitor
        self.rollup_bucket_seconds = rollup_bucket_seconds
        self.on_event = on_event

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at: float | None = None
        self._process = psutil.Process(os.getpid())

        self.total_processed = 0
        self.total_errors = 0
        self.total_alerts = 0
        self._recent_timestamps: list[float] = []

        # Active rollup bucket state
        self._bucket_key: str | None = None
        self._bucket_total = 0
        self._bucket_benign = 0
        self._bucket_suspicious = 0
        self._bucket_errors = 0
        self._bucket_classes: Counter[str] = Counter()
        self._bucket_protocols: Counter[str] = Counter()
        self._bucket_latencies: list[float] = []
        self._bucket_confidences: list[float] = []

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._started_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="rmoe-inference-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        self._flush_bucket()

    def status_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        self._recent_timestamps = [t for t in self._recent_timestamps if now - t <= 5.0]
        throughput_fps = len(self._recent_timestamps) / 5.0
        mem_mb = float(self._process.memory_info().rss / (1024 * 1024))
        cpu_pct = float(self._process.cpu_percent(interval=None))
        return {
            "status": "running" if self.is_running else "stopped",
            "model_version": self.manifest.version,
            "uptime_seconds": round(now - self._started_at, 1) if self._started_at else 0.0,
            "queue_depth": self.input_queue.qsize(),
            "total_processed": self.total_processed,
            "total_errors": self.total_errors,
            "total_alerts": self.total_alerts,
            "throughput_fps": round(throughput_fps, 2),
            "dropped_db_writes": self.batch_writer.dropped_count,
            "cpu_percent": round(cpu_pct, 1),
            "memory_mb": round(mem_mb, 1),
            "drift_status": self.drift_monitor.latest_status,
        }

    def _current_bucket_ts(self) -> str:
        epoch = int(time.time())
        floored = epoch - (epoch % self.rollup_bucket_seconds)
        return datetime.fromtimestamp(floored, tz=timezone.utc).isoformat()

    def _flush_bucket(self) -> None:
        if self._bucket_key is None or self._bucket_total == 0:
            return
        lats = np.asarray(self._bucket_latencies, dtype=np.float64)
        avg_lat = float(np.mean(lats)) if len(lats) else 0.0
        p50 = float(np.percentile(lats, 50)) if len(lats) else 0.0
        p95 = float(np.percentile(lats, 95)) if len(lats) else 0.0
        p99 = float(np.percentile(lats, 99)) if len(lats) else 0.0
        avg_conf = float(np.mean(self._bucket_confidences)) if self._bucket_confidences else 0.0

        self.batch_writer.enqueue_rollup(
            {
                "bucket_ts": self._bucket_key,
                "bucket_seconds": self.rollup_bucket_seconds,
                "total_flows": self._bucket_total,
                "benign_count": self._bucket_benign,
                "suspicious_count": self._bucket_suspicious,
                "class_counts_json": json.dumps(dict(self._bucket_classes)),
                "protocol_counts_json": json.dumps(dict(self._bucket_protocols)),
                "avg_latency_us": avg_lat,
                "p50_latency_us": p50,
                "p95_latency_us": p95,
                "p99_latency_us": p99,
                "avg_confidence": avg_conf,
                "error_count": self._bucket_errors,
            }
        )

    def _reset_bucket(self, new_key: str) -> None:
        self._bucket_key = new_key
        self._bucket_total = 0
        self._bucket_benign = 0
        self._bucket_suspicious = 0
        self._bucket_errors = 0
        self._bucket_classes.clear()
        self._bucket_protocols.clear()
        self._bucket_latencies.clear()
        self._bucket_confidences.clear()

    def process_one(self, env: FlowEnvelope) -> None:
        """Validate, infer, alert, monitor drift, and enqueue persistent records for one flow."""
        bkey = self._current_bucket_ts()
        if self._bucket_key is None:
            self._bucket_key = bkey
        elif bkey != self._bucket_key:
            self._flush_bucket()
            self._reset_bucket(bkey)

        self._bucket_total += 1
        self._bucket_protocols[env.protocol or "UNKNOWN"] += 1

        try:
            features = validate_and_prepare_features(
                env.raw_features,
                expected_features=self.manifest.feature_names,
            )
            diag = self.model.predict_with_diagnostics(features)
        except FeatureValidationError as exc:
            self.total_errors += 1
            self._bucket_errors += 1
            self.batch_writer.enqueue_flow(
                {
                    "flow_id": env.flow_id,
                    "timestamp": env.timestamp,
                    "source_type": env.source_type,
                    "src_ip": env.src_ip,
                    "dst_ip": env.dst_ip,
                    "src_port": env.src_port,
                    "dst_port": env.dst_port,
                    "protocol": env.protocol,
                    "duration": env.duration,
                    "fwd_packets": env.fwd_packets,
                    "bwd_packets": env.bwd_packets,
                    "fwd_bytes": env.fwd_bytes,
                    "bwd_bytes": env.bwd_bytes,
                    "features_json": None,
                    "predicted_class": None,
                    "predicted_label": None,
                    "confidence": None,
                    "routing_mode": None,
                    "router_proba_json": None,
                    "y_proba_json": None,
                    "latency_us": 0.0,
                    "status": "error",
                    "error_message": str(exc),
                    "model_version": self.manifest.version,
                }
            )
            return

        pred_class = int(diag.y_pred) if diag.y_pred is not None else 0
        pred_label = CANONICAL_ID_TO_LABEL.get(pred_class, f"Class_{pred_class}")
        confidence = float(diag.y_proba.get(pred_class, 0.0)) if diag.y_proba else 0.0
        latency_us = diag.total_latency_ns / 1_000.0

        self.total_processed += 1
        self._recent_timestamps.append(time.monotonic())
        if pred_class == 0:
            self._bucket_benign += 1
        else:
            self._bucket_suspicious += 1
        self._bucket_classes[pred_label] += 1
        self._bucket_latencies.append(latency_us)
        self._bucket_confidences.append(confidence)

        self.batch_writer.enqueue_flow(
            {
                "flow_id": env.flow_id,
                "timestamp": env.timestamp,
                "source_type": env.source_type,
                "src_ip": env.src_ip,
                "dst_ip": env.dst_ip,
                "src_port": env.src_port,
                "dst_port": env.dst_port,
                "protocol": env.protocol,
                "duration": env.duration,
                "fwd_packets": env.fwd_packets,
                "bwd_packets": env.bwd_packets,
                "fwd_bytes": env.fwd_bytes,
                "bwd_bytes": env.bwd_bytes,
                "features_json": json.dumps(features),
                "predicted_class": pred_class,
                "predicted_label": pred_label,
                "confidence": confidence,
                "routing_mode": diag.routing_mode,
                "router_proba_json": json.dumps({str(k): v for k, v in diag.router_proba.items()}),
                "y_proba_json": json.dumps({str(k): v for k, v in diag.y_proba.items()}),
                "latency_us": latency_us,
                "status": "processed",
                "error_message": None,
                "model_version": self.manifest.version,
            }
        )

        severity = self.alert_policy.classify_severity(
            predicted_class=pred_class,
            confidence=confidence,
            routing_mode=diag.routing_mode,
        )
        if severity is not None:
            self.total_alerts += 1
            alert_id = f"alt_{uuid.uuid4().hex[:12]}"
            evidence = build_alert_evidence(
                diag=diag,
                features=features,
                reference_stats=self.reference_stats,
            )
            alert_record = {
                "alert_id": alert_id,
                "flow_id": env.flow_id,
                "timestamp": env.timestamp,
                "predicted_class": pred_class,
                "predicted_label": pred_label,
                "severity": severity,
                "confidence": confidence,
                "status": "open",
                "evidence_json": json.dumps(evidence),
                "model_version": self.manifest.version,
            }
            self.batch_writer.enqueue_alert(alert_record)
            if self.on_event is not None:
                self.on_event(
                    {
                        "type": "alert",
                        "alert_id": alert_id,
                        "flow_id": env.flow_id,
                        "timestamp": env.timestamp,
                        "predicted_label": pred_label,
                        "severity": severity,
                        "confidence": confidence,
                        "src_ip": env.src_ip,
                        "dst_ip": env.dst_ip,
                        "source_type": env.source_type,
                    }
                )

        drift_events = self.drift_monitor.observe(features=features, predicted_class=pred_class)
        if drift_events and self.on_event is not None:
            for dev in drift_events:
                self.on_event({"type": "drift", "event": dev})

    def _run(self) -> None:
        last_rollup_flush = time.monotonic()
        while not self._stop_event.is_set() or not self.input_queue.empty():
            try:
                env = self.input_queue.get(timeout=0.2)
                self.process_one(env)
            except queue.Empty:
                pass
            if time.monotonic() - last_rollup_flush >= 5.0:
                self._flush_bucket()
                last_rollup_flush = time.monotonic()
