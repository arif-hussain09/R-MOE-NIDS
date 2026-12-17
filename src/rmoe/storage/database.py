"""SQLite WAL persistent repository for flows, alerts, rollups, health checks, and drift."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


class MonitoringDatabase:
    """Thread-safe SQLite WAL repository logically isolated from training/eval datasets."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._create_schema()

    def _configure_pragmas(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
            self._conn.execute("PRAGMA busy_timeout=5000;")

    def _create_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    version TEXT PRIMARY KEY,
                    dataset_source TEXT NOT NULL,
                    artifact_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    trained_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    baseline_metrics_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS flow_records (
                    flow_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    src_ip TEXT,
                    dst_ip TEXT,
                    src_port INTEGER,
                    dst_port INTEGER,
                    protocol TEXT,
                    duration REAL,
                    fwd_packets INTEGER,
                    bwd_packets INTEGER,
                    fwd_bytes REAL,
                    bwd_bytes REAL,
                    features_json TEXT,
                    predicted_class INTEGER,
                    predicted_label TEXT,
                    confidence REAL,
                    routing_mode TEXT,
                    router_proba_json TEXT,
                    y_proba_json TEXT,
                    latency_us REAL NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    model_version TEXT NOT NULL,
                    FOREIGN KEY (model_version) REFERENCES model_versions(version)
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    flow_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    predicted_class INTEGER NOT NULL,
                    predicted_label TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    evidence_json TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    FOREIGN KEY (flow_id) REFERENCES flow_records(flow_id) ON DELETE CASCADE,
                    FOREIGN KEY (model_version) REFERENCES model_versions(version)
                );

                CREATE TABLE IF NOT EXISTS alert_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    changed_at TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    from_status TEXT,
                    to_status TEXT NOT NULL,
                    note TEXT NOT NULL,
                    FOREIGN KEY (alert_id) REFERENCES alerts(alert_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS metric_rollups (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bucket_ts TEXT NOT NULL,
                    bucket_seconds INTEGER NOT NULL,
                    total_flows INTEGER NOT NULL,
                    benign_count INTEGER NOT NULL,
                    suspicious_count INTEGER NOT NULL,
                    class_counts_json TEXT NOT NULL,
                    protocol_counts_json TEXT NOT NULL,
                    avg_latency_us REAL NOT NULL,
                    p50_latency_us REAL NOT NULL,
                    p95_latency_us REAL NOT NULL,
                    p99_latency_us REAL NOT NULL,
                    avg_confidence REAL NOT NULL,
                    error_count INTEGER NOT NULL,
                    UNIQUE (bucket_ts, bucket_seconds)
                );

                CREATE TABLE IF NOT EXISTS health_checks (
                    check_id TEXT PRIMARY KEY,
                    run_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    sample_size INTEGER NOT NULL,
                    correct_count INTEGER NOT NULL,
                    incorrect_count INTEGER NOT NULL,
                    sample_ids_json TEXT NOT NULL,
                    accuracy REAL NOT NULL,
                    macro_precision REAL NOT NULL,
                    macro_recall REAL NOT NULL,
                    macro_f1 REAL NOT NULL,
                    fpr REAL NOT NULL,
                    fnr REAL NOT NULL,
                    per_class_json TEXT NOT NULL,
                    confusion_matrix_json TEXT NOT NULL,
                    avg_latency_us REAL NOT NULL,
                    health_score REAL NOT NULL,
                    config_json TEXT NOT NULL,
                    FOREIGN KEY (model_version) REFERENCES model_versions(version)
                );

                CREATE TABLE IF NOT EXISTS drift_events (
                    event_id TEXT PRIMARY KEY,
                    detected_at TEXT NOT NULL,
                    drift_type TEXT NOT NULL,
                    drift_score REAL NOT NULL,
                    severity TEXT NOT NULL,
                    affected_features_json TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    recovery_status TEXT NOT NULL DEFAULT 'pending_investigation',
                    model_version TEXT NOT NULL,
                    FOREIGN KEY (model_version) REFERENCES model_versions(version)
                );

                CREATE INDEX IF NOT EXISTS idx_flows_ts ON flow_records(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_flows_label_ts ON flow_records(predicted_label, timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_flows_src_dst ON flow_records(src_ip, dst_ip, timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_alerts_status_sev_ts ON alerts(status, severity, timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_rollups_bucket ON metric_rollups(bucket_seconds, bucket_ts DESC);
                CREATE INDEX IF NOT EXISTS idx_drift_type_ts ON drift_events(drift_type, detected_at DESC);
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def register_model_version(
        self,
        version: str,
        dataset_source: str,
        artifact_path: str,
        sha256: str,
        trained_at: str,
        baseline_metrics: dict[str, Any],
        is_active: bool = True,
    ) -> None:
        with self._lock:
            self._conn.execute("BEGIN")
            if is_active:
                self._conn.execute("UPDATE model_versions SET is_active = 0")
            self._conn.execute(
                """
                INSERT INTO model_versions (version, dataset_source, artifact_path, sha256, trained_at, is_active, baseline_metrics_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    dataset_source=excluded.dataset_source,
                    artifact_path=excluded.artifact_path,
                    sha256=excluded.sha256,
                    trained_at=excluded.trained_at,
                    is_active=excluded.is_active,
                    baseline_metrics_json=excluded.baseline_metrics_json
                """,
                (
                    version,
                    dataset_source,
                    artifact_path,
                    sha256,
                    trained_at,
                    1 if is_active else 0,
                    json.dumps(baseline_metrics),
                ),
            )
            self._conn.execute("COMMIT")

    def get_active_model_version(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM model_versions WHERE is_active = 1 ORDER BY trained_at DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            out = dict(row)
            out["baseline_metrics"] = json.loads(out.pop("baseline_metrics_json"))
            return out

    def write_batch(
        self,
        flows: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
        rollups: list[dict[str, Any]] | None = None,
    ) -> None:
        """Persist a batch of flows, alerts, initial alert history, and rollups atomically."""
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                if flows:
                    self._conn.executemany(
                        """
                        INSERT INTO flow_records (
                            flow_id, timestamp, source_type, src_ip, dst_ip, src_port, dst_port,
                            protocol, duration, fwd_packets, bwd_packets, fwd_bytes, bwd_bytes,
                            features_json, predicted_class, predicted_label, confidence, routing_mode,
                            router_proba_json, y_proba_json, latency_us, status, error_message, model_version
                        ) VALUES (
                            :flow_id, :timestamp, :source_type, :src_ip, :dst_ip, :src_port, :dst_port,
                            :protocol, :duration, :fwd_packets, :bwd_packets, :fwd_bytes, :bwd_bytes,
                            :features_json, :predicted_class, :predicted_label, :confidence, :routing_mode,
                            :router_proba_json, :y_proba_json, :latency_us, :status, :error_message, :model_version
                        )
                        """,
                        flows,
                    )
                if alerts:
                    self._conn.executemany(
                        """
                        INSERT INTO alerts (
                            alert_id, flow_id, timestamp, predicted_class, predicted_label,
                            severity, confidence, status, evidence_json, model_version
                        ) VALUES (
                            :alert_id, :flow_id, :timestamp, :predicted_class, :predicted_label,
                            :severity, :confidence, :status, :evidence_json, :model_version
                        )
                        """,
                        alerts,
                    )
                    history_rows = [
                        (
                            a["alert_id"],
                            a["timestamp"],
                            "ids_engine",
                            None,
                            a["status"],
                            f"Alert generated for predicted {a['predicted_label']} ({a['severity']}).",
                        )
                        for a in alerts
                    ]
                    self._conn.executemany(
                        """
                        INSERT INTO alert_history (alert_id, changed_at, actor, from_status, to_status, note)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        history_rows,
                    )
                if rollups:
                    self._conn.executemany(
                        """
                        INSERT INTO metric_rollups (
                            bucket_ts, bucket_seconds, total_flows, benign_count, suspicious_count,
                            class_counts_json, protocol_counts_json, avg_latency_us,
                            p50_latency_us, p95_latency_us, p99_latency_us, avg_confidence, error_count
                        ) VALUES (
                            :bucket_ts, :bucket_seconds, :total_flows, :benign_count, :suspicious_count,
                            :class_counts_json, :protocol_counts_json, :avg_latency_us,
                            :p50_latency_us, :p95_latency_us, :p99_latency_us, :avg_confidence, :error_count
                        )
                        ON CONFLICT(bucket_ts, bucket_seconds) DO UPDATE SET
                            total_flows=excluded.total_flows,
                            benign_count=excluded.benign_count,
                            suspicious_count=excluded.suspicious_count,
                            class_counts_json=excluded.class_counts_json,
                            protocol_counts_json=excluded.protocol_counts_json,
                            avg_latency_us=excluded.avg_latency_us,
                            p50_latency_us=excluded.p50_latency_us,
                            p95_latency_us=excluded.p95_latency_us,
                            p99_latency_us=excluded.p99_latency_us,
                            avg_confidence=excluded.avg_confidence,
                            error_count=excluded.error_count
                        """,
                        rollups,
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def query_flows(
        self,
        limit: int = 100,
        offset: int = 0,
        predicted_label: str | None = None,
        source_type: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if predicted_label:
            clauses.append("predicted_label = ?")
            params.append(predicted_label)
        if source_type:
            clauses.append("source_type = ?")
            params.append(source_type)
        if search:
            clauses.append("(src_ip LIKE ? OR dst_ip LIKE ? OR flow_id LIKE ? OR predicted_label LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT flow_id, timestamp, source_type, src_ip, dst_ip, src_port, dst_port,
                   protocol, duration, fwd_packets, bwd_packets, fwd_bytes, bwd_bytes,
                   predicted_class, predicted_label, confidence, routing_mode,
                   latency_us, status, error_message, model_version
            FROM flow_records
            {where}
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def get_flow_detail(self, flow_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM flow_records WHERE flow_id = ?", (flow_id,)
            ).fetchone()
            if row is None:
                return None
            out = dict(row)
            for key in ("features_json", "router_proba_json", "y_proba_json"):
                raw = out.pop(key, None)
                out[key.replace("_json", "")] = json.loads(raw) if raw else {}
            return out

    def query_alerts(
        self,
        limit: int = 100,
        offset: int = 0,
        severity: str | None = None,
        status: str | None = None,
        predicted_label: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if severity:
            clauses.append("a.severity = ?")
            params.append(severity)
        if status:
            clauses.append("a.status = ?")
            params.append(status)
        if predicted_label:
            clauses.append("a.predicted_label = ?")
            params.append(predicted_label)
        if search:
            clauses.append("(a.alert_id LIKE ? OR a.flow_id LIKE ? OR f.src_ip LIKE ? OR f.dst_ip LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT a.*, f.src_ip, f.dst_ip, f.src_port, f.dst_port, f.protocol, f.source_type
            FROM alerts a
            JOIN flow_records f ON a.flow_id = f.flow_id
            {where}
            ORDER BY a.timestamp DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["evidence"] = json.loads(item.pop("evidence_json"))
                out.append(item)
            return out

    def update_alert_status(
        self,
        alert_id: str,
        new_status: str,
        actor: str = "analyst",
        note: str = "",
    ) -> dict[str, Any] | None:
        valid_statuses = {"open", "investigating", "resolved", "false_positive"}
        if new_status not in valid_statuses:
            raise ValueError(f"Invalid status '{new_status}'. Expected one of {sorted(valid_statuses)}.")

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute("BEGIN")
            row = self._conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            if row is None:
                self._conn.execute("ROLLBACK")
                return None

            old_status = row["status"]
            self._conn.execute(
                "UPDATE alerts SET status = ? WHERE alert_id = ?",
                (new_status, alert_id),
            )
            self._conn.execute(
                """
                INSERT INTO alert_history (alert_id, changed_at, actor, from_status, to_status, note)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (alert_id, now_iso, actor, old_status, new_status, note or f"Status set to {new_status}"),
            )
            self._conn.execute("COMMIT")
            return self.get_alert_detail(alert_id)

    def get_alert_detail(self, alert_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT a.*, f.src_ip, f.dst_ip, f.src_port, f.dst_port, f.protocol, f.source_type,
                       f.duration, f.fwd_packets, f.bwd_packets, f.fwd_bytes, f.bwd_bytes
                FROM alerts a
                JOIN flow_records f ON a.flow_id = f.flow_id
                WHERE a.alert_id = ?
                """,
                (alert_id,),
            ).fetchone()
            if row is None:
                return None
            history_rows = self._conn.execute(
                "SELECT changed_at, actor, from_status, to_status, note FROM alert_history WHERE alert_id = ? ORDER BY id ASC",
                (alert_id,),
            ).fetchall()
            out = dict(row)
            out["evidence"] = json.loads(out.pop("evidence_json"))
            out["history"] = [dict(h) for h in history_rows]
            return out

    def insert_health_check(self, report: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO health_checks (
                    check_id, run_at, model_version, sample_size, correct_count, incorrect_count,
                    sample_ids_json, accuracy, macro_precision, macro_recall, macro_f1,
                    fpr, fnr, per_class_json, confusion_matrix_json, avg_latency_us,
                    health_score, config_json
                ) VALUES (
                    :check_id, :run_at, :model_version, :sample_size, :correct_count, :incorrect_count,
                    :sample_ids_json, :accuracy, :macro_precision, :macro_recall, :macro_f1,
                    :fpr, :fnr, :per_class_json, :confusion_matrix_json, :avg_latency_us,
                    :health_score, :config_json
                )
                """,
                {
                    **report,
                    "sample_ids_json": json.dumps(report["sample_ids"]),
                    "per_class_json": json.dumps(report["per_class"]),
                    "confusion_matrix_json": json.dumps(report["confusion_matrix"]),
                    "config_json": json.dumps(report["config"]),
                },
            )

    def list_health_checks(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM health_checks ORDER BY run_at DESC LIMIT ?", (limit,)
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["sample_ids"] = json.loads(item.pop("sample_ids_json"))
                item["per_class"] = json.loads(item.pop("per_class_json"))
                item["confusion_matrix"] = json.loads(item.pop("confusion_matrix_json"))
                item["config"] = json.loads(item.pop("config_json"))
                out.append(item)
            return out

    def insert_drift_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO drift_events (
                    event_id, detected_at, drift_type, drift_score, severity,
                    affected_features_json, details_json, recovery_status, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["detected_at"],
                    event["drift_type"],
                    float(event["drift_score"]),
                    event["severity"],
                    json.dumps(event["affected_features"]),
                    json.dumps(event["details"]),
                    event.get("recovery_status", "pending_investigation"),
                    event["model_version"],
                ),
            )

    def list_drift_events(self, limit: int = 50, drift_type: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if drift_type:
                rows = self._conn.execute(
                    "SELECT * FROM drift_events WHERE drift_type = ? ORDER BY detected_at DESC LIMIT ?",
                    (drift_type, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM drift_events ORDER BY detected_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["affected_features"] = json.loads(item.pop("affected_features_json"))
                item["details"] = json.loads(item.pop("details_json"))
                out.append(item)
            return out

    def update_drift_recovery_status(self, event_id: str, recovery_status: str) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE drift_events SET recovery_status = ? WHERE event_id = ?",
                (recovery_status, event_id),
            )
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT * FROM drift_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            item = dict(row)
            item["affected_features"] = json.loads(item.pop("affected_features_json"))
            item["details"] = json.loads(item.pop("details_json"))
            return item

    def query_overview_stats(self, limit_rollups: int = 60) -> dict[str, Any]:
        """Compute aggregate traffic, alert, class, protocol, and latency stats."""
        with self._lock:
            totals = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_flows,
                    SUM(CASE WHEN status = 'processed' AND predicted_class = 0 THEN 1 ELSE 0 END) AS benign_flows,
                    SUM(CASE WHEN status = 'processed' AND predicted_class != 0 THEN 1 ELSE 0 END) AS suspicious_flows,
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_count,
                    AVG(CASE WHEN status = 'processed' THEN confidence END) AS avg_confidence
                FROM flow_records
                """
            ).fetchone()

            class_rows = self._conn.execute(
                """
                SELECT predicted_label, COUNT(*) AS cnt
                FROM flow_records
                WHERE status = 'processed' AND predicted_label IS NOT NULL
                GROUP BY predicted_label
                """
            ).fetchall()

            proto_rows = self._conn.execute(
                """
                SELECT COALESCE(protocol, 'UNKNOWN') AS proto, COUNT(*) AS cnt
                FROM flow_records
                GROUP BY proto
                """
            ).fetchall()

            alert_rows = self._conn.execute(
                """
                SELECT severity, status, COUNT(*) AS cnt
                FROM alerts
                GROUP BY severity, status
                """
            ).fetchall()

            lat_rows = self._conn.execute(
                """
                SELECT latency_us
                FROM flow_records
                WHERE status = 'processed'
                ORDER BY timestamp DESC
                LIMIT 5000
                """
            ).fetchall()

            rollups = self._conn.execute(
                """
                SELECT bucket_ts, total_flows, benign_count, suspicious_count,
                       avg_latency_us, p50_latency_us, p95_latency_us, p99_latency_us, error_count
                FROM metric_rollups
                ORDER BY bucket_ts DESC
                LIMIT ?
                """,
                (limit_rollups,),
            ).fetchall()

        lat_vals = sorted(float(r["latency_us"]) for r in lat_rows)
        if lat_vals:
            n = len(lat_vals)
            avg_lat = sum(lat_vals) / n
            p50 = lat_vals[int(0.50 * (n - 1))]
            p95 = lat_vals[int(0.95 * (n - 1))]
            p99 = lat_vals[int(0.99 * (n - 1))]
        else:
            avg_lat = p50 = p95 = p99 = 0.0

        alert_by_severity: dict[str, int] = {}
        open_alerts = 0
        for ar in alert_rows:
            sev = ar["severity"]
            cnt = int(ar["cnt"])
            alert_by_severity[sev] = alert_by_severity.get(sev, 0) + cnt
            if ar["status"] in ("open", "investigating"):
                open_alerts += cnt

        return {
            "total_flows": int(totals["total_flows"] or 0),
            "benign_flows": int(totals["benign_flows"] or 0),
            "suspicious_flows": int(totals["suspicious_flows"] or 0),
            "error_count": int(totals["error_count"] or 0),
            "avg_confidence": float(totals["avg_confidence"] or 0.0),
            "class_distribution": {r["predicted_label"]: int(r["cnt"]) for r in class_rows},
            "protocol_distribution": {r["proto"]: int(r["cnt"]) for r in proto_rows},
            "alert_by_severity": alert_by_severity,
            "open_alerts": open_alerts,
            "latency_us": {
                "avg": avg_lat,
                "p50": p50,
                "p95": p95,
                "p99": p99,
            },
            "timeline": [dict(r) for r in reversed(rollups)],
        }

    def prune_old_flows(self, retention_days: int = 7, max_rows: int = 5_000_000) -> int:
        """Delete expired flow rows per configurable retention policy."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
        with self._lock:
            self._conn.execute("BEGIN")
            cur = self._conn.execute(
                "DELETE FROM flow_records WHERE timestamp < ?", (cutoff,)
            )
            deleted = cur.rowcount
            count_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM flow_records").fetchone()
            total = int(count_row["cnt"])
            if total > max_rows:
                excess = total - max_rows
                cur2 = self._conn.execute(
                    """
                    DELETE FROM flow_records
                    WHERE flow_id IN (
                        SELECT flow_id FROM flow_records ORDER BY timestamp ASC LIMIT ?
                    )
                    """,
                    (excess,),
                )
                deleted += cur2.rowcount
            self._conn.execute("COMMIT")
            return deleted

    def backup_to(self, destination: Path | str) -> Path:
        """Create a consistent online SQLite backup without stopping writers."""
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            backup_conn = sqlite3.connect(str(dest))
            try:
                self._conn.backup(backup_conn)
            finally:
                backup_conn.close()
        return dest
