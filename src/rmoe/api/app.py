"""FastAPI REST & WebSocket server for the continuous R-MoE IDS monitoring dashboard."""

from __future__ import annotations

import asyncio
import queue
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anyio
import yaml
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from rmoe.api.schemas import (
    AlertStatusUpdateRequest,
    DriftRecoveryRequest,
    FlowIngestBatchRequest,
    HealthCheckRunRequest,
    ReplayStartRequest,
)
from rmoe.models.registry import load_model_bundle
from rmoe.runtime.alerts import AlertPolicy
from rmoe.runtime.drift_monitor import DriftThresholds, OnlineDriftMonitor
from rmoe.runtime.health_check import run_manual_health_check
from rmoe.runtime.inference_worker import InferenceWorker
from rmoe.runtime.ingestion import (
    FlowEnvelope,
    LiveCaptureAdapter,
    ReplayFlowIngestor,
    envelope_from_row,
)
from rmoe.storage.batch_writer import AsyncBatchWriter
from rmoe.storage.database import MonitoringDatabase


class IDSRuntimeContainer:
    """Holds all live runtime singletons for clean lifecycle & testability."""

    def __init__(self, runtime_cfg: dict[str, Any]) -> None:
        rt = runtime_cfg.get("runtime", {})
        ing = runtime_cfg.get("ingestion", {})
        st = runtime_cfg.get("storage", {})
        hc = runtime_cfg.get("health_check", {})
        dr = runtime_cfg.get("drift", {})

        self.model_dir = Path(rt["model_dir"])
        self.eval_path = Path(rt["eval_dataset_path"])
        self.db_path = Path(rt["db_path"])
        self.backup_dir = Path(rt.get("backup_dir", "artifacts/backups"))
        self.alert_policy_path = Path(rt.get("alert_policy_path", "configs/alert_policy.yaml"))
        self.default_replay_source = Path(ing.get("default_replay_source", "data/raw/ciciot2023"))
        self.default_replay_rate = float(ing.get("default_replay_rate_fps", 100.0))
        self.default_hc_sample_size = int(hc.get("default_sample_size", 300))
        self.flow_retention_days = int(st.get("flow_retention_days", 7))
        self.max_flow_rows = int(st.get("max_flow_rows", 5_000_000))

        self.model, self.manifest, self.reference_stats = load_model_bundle(self.model_dir)
        self.db = MonitoringDatabase(self.db_path)
        self.db.register_model_version(
            version=self.manifest.version,
            dataset_source=self.manifest.dataset_source,
            artifact_path=str(self.model_dir),
            sha256=self.manifest.artifact_sha256,
            trained_at=self.manifest.trained_at,
            baseline_metrics=self.manifest.baseline_metrics,
            is_active=True,
        )

        self.flow_queue: queue.Queue[FlowEnvelope] = queue.Queue(
            maxsize=int(ing.get("queue_maxsize", 10_000))
        )
        self.batch_writer = AsyncBatchWriter(
            db=self.db,
            batch_size=int(st.get("batch_size", 200)),
            flush_interval_s=float(st.get("flush_interval_seconds", 0.5)),
        )
        self.alert_policy = (
            AlertPolicy.from_yaml(self.alert_policy_path)
            if self.alert_policy_path.exists()
            else AlertPolicy()
        )
        self.drift_monitor = OnlineDriftMonitor(
            reference_stats=self.reference_stats,
            model_version=self.manifest.version,
            db=self.db,
            thresholds=DriftThresholds(
                window_size=int(dr.get("window_size", 1000)),
                psi_warning=float(dr.get("psi_warning_threshold", 0.15)),
                psi_critical=float(dr.get("psi_critical_threshold", 0.25)),
                ks_pvalue_threshold=float(dr.get("ks_pvalue_threshold", 0.01)),
                prediction_jsd_threshold=float(dr.get("prediction_jsd_threshold", 0.10)),
                concept_f1_drop_threshold=float(dr.get("concept_f1_drop_threshold", 0.05)),
            ),
        )

        self.ws_clients: set[WebSocket] = set()
        self.pending_ws_events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1000)

        self.worker = InferenceWorker(
            model=self.model,
            manifest=self.manifest,
            reference_stats=self.reference_stats,
            input_queue=self.flow_queue,
            batch_writer=self.batch_writer,
            alert_policy=self.alert_policy,
            drift_monitor=self.drift_monitor,
            rollup_bucket_seconds=int(st.get("rollup_bucket_seconds", 60)),
            on_event=self._queue_ws_event,
        )
        self.replay = ReplayFlowIngestor(
            source_path=self.default_replay_source,
            target_queue=self.flow_queue,
            rate_fps=self.default_replay_rate,
        )
        self.live_capture = LiveCaptureAdapter()
        self._broadcaster_task: asyncio.Task[None] | None = None

    def _queue_ws_event(self, payload: dict[str, Any]) -> None:
        try:
            self.pending_ws_events.put_nowait(payload)
        except queue.Full:
            pass

    def start(self) -> None:
        self.batch_writer.start()
        self.worker.start()

    def stop(self) -> None:
        self.replay.stop()
        self.worker.stop()
        self.batch_writer.stop()
        self.db.close()


def create_app(
    runtime_config_path: Path | str = Path("configs/runtime.yaml"),
    runtime_overrides: dict[str, Any] | None = None,
) -> FastAPI:
    """Build the FastAPI IDS application with lifespan-managed background services."""
    cfg_raw: dict[str, Any] = {}
    cfg_path = Path(runtime_config_path)
    if cfg_path.exists():
        cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if runtime_overrides:
        for section, vals in runtime_overrides.items():
            cfg_raw.setdefault(section, {}).update(vals)

    container: IDSRuntimeContainer | None = None

    async def _broadcast_loop(rt_container: IDSRuntimeContainer) -> None:
        while True:
            await asyncio.sleep(1.0)
            if not rt_container.ws_clients:
                while not rt_container.pending_ws_events.empty():
                    try:
                        rt_container.pending_ws_events.get_nowait()
                    except queue.Empty:
                        break
                continue

            events: list[dict[str, Any]] = []
            while len(events) < 25:
                try:
                    events.append(rt_container.pending_ws_events.get_nowait())
                except queue.Empty:
                    break

            snapshot = {
                "type": "telemetry",
                "worker": rt_container.worker.status_snapshot(),
                "overview": rt_container.db.query_overview_stats(limit_rollups=30),
                "events": events,
            }
            stale: list[WebSocket] = []
            for ws in list(rt_container.ws_clients):
                try:
                    await ws.send_json(snapshot)
                except Exception:
                    stale.append(ws)
            for ws in stale:
                rt_container.ws_clients.discard(ws)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal container
        container = IDSRuntimeContainer(cfg_raw)
        container.start()
        container._broadcaster_task = asyncio.create_task(_broadcast_loop(container))
        try:
            yield
        finally:
            if container._broadcaster_task is not None:
                container._broadcaster_task.cancel()
            container.stop()

    app = FastAPI(
        title="R-MoE Live Intrusion Detection & Monitoring API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _rt() -> IDSRuntimeContainer:
        assert container is not None
        return container

    @app.get("/api/v1/health")
    def get_liveness() -> dict[str, Any]:
        rt = _rt()
        return {
            "status": "ok",
            "model_version": rt.manifest.version,
            "worker": rt.worker.status_snapshot(),
        }

    @app.get("/api/v1/overview")
    def get_overview() -> dict[str, Any]:
        rt = _rt()
        live_avail, live_msg = rt.live_capture.is_available()
        manifest_dict = asdict(rt.manifest)
        manifest_dict["feature_names"] = list(rt.manifest.feature_names)
        return {
            "worker": rt.worker.status_snapshot(),
            "overview": rt.db.query_overview_stats(limit_rollups=60),
            "model": manifest_dict,
            "replay": {
                "is_running": rt.replay.is_running,
                "source_path": str(rt.replay.source_path),
                "rate_fps": rt.replay.rate_fps,
                "emitted_count": rt.replay.emitted_count,
                "current_file": rt.replay.current_file,
                "last_error": rt.replay.last_error,
            },
            "live_capture": {
                "available": live_avail,
                "message": live_msg,
            },
        }

    @app.post("/api/v1/flows/ingest")
    def ingest_flows(req: FlowIngestBatchRequest) -> dict[str, Any]:
        rt = _rt()
        accepted = 0
        rejected = 0
        for item in req.flows:
            row = dict(item.features)
            if item.src_ip is not None:
                row["Src IP"] = item.src_ip
            if item.dst_ip is not None:
                row["Dst IP"] = item.dst_ip
            if item.src_port is not None:
                row["Src Port"] = item.src_port
            if item.dst_port is not None:
                row["Destination Port"] = item.dst_port
            if item.protocol is not None:
                row["Protocol"] = item.protocol
            if item.duration is not None:
                row["Flow Duration"] = item.duration
            if item.fwd_packets is not None:
                row["Total Fwd Packets"] = item.fwd_packets
            if item.bwd_packets is not None:
                row["Total Backward Packets"] = item.bwd_packets
            if item.fwd_bytes is not None:
                row["Total Length of Fwd Packets"] = item.fwd_bytes
            if item.bwd_bytes is not None:
                row["Total Length of Bwd Packets"] = item.bwd_bytes
            row["Flow ID"] = item.flow_id or str(uuid.uuid4())
            env = envelope_from_row(row, source_type=item.source_type)
            try:
                rt.flow_queue.put_nowait(env)
                accepted += 1
            except queue.Full:
                rejected += 1
        return {"accepted": accepted, "rejected": rejected, "queue_depth": rt.flow_queue.qsize()}

    @app.get("/api/v1/flows")
    def list_flows(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        predicted_label: str | None = None,
        source_type: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        rt = _rt()
        rt.batch_writer.flush_now()
        items = rt.db.query_flows(
            limit=limit,
            offset=offset,
            predicted_label=predicted_label,
            source_type=source_type,
            search=search,
        )
        return {"flows": items, "count": len(items)}

    @app.get("/api/v1/flows/{flow_id}")
    def get_flow(flow_id: str) -> dict[str, Any]:
        rt = _rt()
        rt.batch_writer.flush_now()
        flow = rt.db.get_flow_detail(flow_id)
        if flow is None:
            raise HTTPException(status_code=404, detail=f"Flow {flow_id} not found.")
        return flow

    @app.get("/api/v1/alerts")
    def list_alerts(
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        severity: str | None = None,
        status: str | None = None,
        predicted_label: str | None = None,
        search: str | None = None,
    ) -> dict[str, Any]:
        rt = _rt()
        rt.batch_writer.flush_now()
        items = rt.db.query_alerts(
            limit=limit,
            offset=offset,
            severity=severity,
            status=status,
            predicted_label=predicted_label,
            search=search,
        )
        return {"alerts": items, "count": len(items)}

    @app.get("/api/v1/alerts/{alert_id}")
    def get_alert(alert_id: str) -> dict[str, Any]:
        rt = _rt()
        rt.batch_writer.flush_now()
        alert = rt.db.get_alert_detail(alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
        return alert

    @app.patch("/api/v1/alerts/{alert_id}")
    def update_alert(alert_id: str, req: AlertStatusUpdateRequest) -> dict[str, Any]:
        rt = _rt()
        rt.batch_writer.flush_now()
        updated = rt.db.update_alert_status(
            alert_id=alert_id,
            new_status=req.status,
            actor=req.actor,
            note=req.note,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
        return updated

    @app.post("/api/v1/replay/start")
    def start_replay(req: ReplayStartRequest) -> dict[str, Any]:
        rt = _rt()
        if req.source_path:
            src = Path(req.source_path)
            if not src.exists():
                raise HTTPException(status_code=404, detail=f"Replay path not found: {src}")
            if rt.replay.is_running:
                rt.replay.stop()
            rt.replay = ReplayFlowIngestor(
                source_path=src,
                target_queue=rt.flow_queue,
                rate_fps=req.rate_fps,
            )
        rt.replay.start(rate_fps=req.rate_fps)
        return {
            "is_running": rt.replay.is_running,
            "source_path": str(rt.replay.source_path),
            "rate_fps": rt.replay.rate_fps,
        }

    @app.post("/api/v1/replay/stop")
    def stop_replay() -> dict[str, Any]:
        rt = _rt()
        rt.replay.stop()
        return {"is_running": rt.replay.is_running, "emitted_count": rt.replay.emitted_count}

    @app.post("/api/v1/health-checks/run")
    async def trigger_health_check(req: HealthCheckRunRequest) -> dict[str, Any]:
        rt = _rt()
        if not rt.eval_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Frozen evaluation dataset missing at {rt.eval_path}.",
            )
        # Run in worker thread on an isolated clone so live inference is uninterrupted
        report = await anyio.to_thread.run_sync(
            lambda: run_manual_health_check(
                model_snapshot=rt.model,
                eval_dataset_path=rt.eval_path,
                db=rt.db,
                model_version=rt.manifest.version,
                sample_size=req.sample_size,
                seed=req.seed,
                feature_names=rt.manifest.feature_names,
            )
        )
        concept_event = rt.drift_monitor.evaluate_concept_drift(
            health_report=report,
            baseline_metrics=rt.manifest.baseline_metrics,
        )
        return {"report": report, "concept_drift_event": concept_event}

    @app.get("/api/v1/health-checks")
    def list_health_checks(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        rt = _rt()
        return {"reports": rt.db.list_health_checks(limit=limit)}

    @app.get("/api/v1/drift/events")
    def list_drift_events(
        limit: int = Query(default=50, ge=1, le=200),
        drift_type: str | None = None,
    ) -> dict[str, Any]:
        rt = _rt()
        return {
            "status": rt.drift_monitor.latest_status,
            "events": rt.db.list_drift_events(limit=limit, drift_type=drift_type),
        }

    @app.post("/api/v1/drift/{event_id}/recover")
    def recover_drift_event(event_id: str, req: DriftRecoveryRequest) -> dict[str, Any]:
        rt = _rt()
        action_to_status = {
            "acknowledge": "acknowledged",
            "stage_retraining": "retraining_staged",
            "approve_promote": "approved_for_promotion",
            "resolve": "resolved",
        }
        if req.action == "approve_promote" and not req.approval_token:
            raise HTTPException(
                status_code=400,
                detail="Controlled recovery requires an explicit operator approval_token before promoting a model.",
            )
        updated = rt.db.update_drift_recovery_status(
            event_id=event_id,
            recovery_status=action_to_status[req.action],
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Drift event {event_id} not found.")
        return updated

    @app.post("/api/v1/storage/prune")
    def prune_storage() -> dict[str, Any]:
        rt = _rt()
        deleted = rt.db.prune_old_flows(
            retention_days=rt.flow_retention_days,
            max_rows=rt.max_flow_rows,
        )
        return {"deleted_flows": deleted}

    @app.post("/api/v1/storage/backup")
    def backup_storage() -> dict[str, Any]:
        rt = _rt()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = rt.backup_dir / f"ids_monitoring_{stamp}.db"
        rt.db.backup_to(dest)
        return {"backup_path": str(dest)}

    @app.websocket("/ws/live")
    async def websocket_live(websocket: WebSocket) -> None:
        await websocket.accept()
        rt = _rt()
        rt.ws_clients.add(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            rt.ws_clients.discard(websocket)

    dist_dir = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="dashboard")

    return app
