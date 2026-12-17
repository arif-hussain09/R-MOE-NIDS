"""Non-blocking background batch writer decoupling inference from SQLite disk I/O."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

from rmoe.storage.database import MonitoringDatabase


class AsyncBatchWriter:
    """Buffers flow, alert, and metric rollup records and flushes in micro-batches."""

    def __init__(
        self,
        db: MonitoringDatabase,
        batch_size: int = 200,
        flush_interval_s: float = 0.5,
        maxsize: int = 20_000,
    ) -> None:
        self.db = db
        self.batch_size = batch_size
        self.flush_interval_s = flush_interval_s
        self._queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=maxsize)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.dropped_count = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="rmoe-db-writer", daemon=True)
        self._thread.start()

    def enqueue_flow(self, flow_record: dict[str, Any]) -> bool:
        return self._enqueue("flow", flow_record)

    def enqueue_alert(self, alert_record: dict[str, Any]) -> bool:
        return self._enqueue("alert", alert_record)

    def enqueue_rollup(self, rollup_record: dict[str, Any]) -> bool:
        return self._enqueue("rollup", rollup_record)

    def _enqueue(self, kind: str, payload: dict[str, Any]) -> bool:
        try:
            self._queue.put_nowait((kind, payload))
            return True
        except queue.Full:
            self.dropped_count += 1
            return False

    def flush_now(self) -> None:
        """Drain all currently queued records synchronously."""
        flows: list[dict[str, Any]] = []
        alerts: list[dict[str, Any]] = []
        rollups: list[dict[str, Any]] = []
        while True:
            try:
                kind, payload = self._queue.get_nowait()
            except queue.Empty:
                break
            if kind == "flow":
                flows.append(payload)
            elif kind == "alert":
                alerts.append(payload)
            elif kind == "rollup":
                rollups.append(payload)
        if flows or alerts or rollups:
            self.db.write_batch(flows=flows, alerts=alerts, rollups=rollups)

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        self.flush_now()

    def _run(self) -> None:
        flows: list[dict[str, Any]] = []
        alerts: list[dict[str, Any]] = []
        rollups: list[dict[str, Any]] = []
        last_flush = time.monotonic()

        while not self._stop_event.is_set() or not self._queue.empty():
            timeout = max(0.02, self.flush_interval_s - (time.monotonic() - last_flush))
            try:
                kind, payload = self._queue.get(timeout=timeout)
                if kind == "flow":
                    flows.append(payload)
                elif kind == "alert":
                    alerts.append(payload)
                elif kind == "rollup":
                    rollups.append(payload)
            except queue.Empty:
                pass

            elapsed = time.monotonic() - last_flush
            total_buffered = len(flows) + len(alerts) + len(rollups)
            if total_buffered >= self.batch_size or (total_buffered > 0 and elapsed >= self.flush_interval_s):
                self.db.write_batch(flows=flows, alerts=alerts, rollups=rollups)
                flows.clear()
                alerts.clear()
                rollups.clear()
                last_flush = time.monotonic()
