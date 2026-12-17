"""Pydantic request/response schemas for the FastAPI IDS monitoring backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class FlowIngestItem(BaseModel):
    """Single network flow record submitted via HTTP ingestion."""

    flow_id: str | None = None
    source_type: Literal["live", "replayed"] = "live"
    src_ip: str | None = None
    dst_ip: str | None = None
    src_port: int | None = None
    dst_port: int | None = None
    protocol: str | None = None
    duration: float | None = None
    fwd_packets: int | None = None
    bwd_packets: int | None = None
    fwd_bytes: float | None = None
    bwd_bytes: float | None = None
    features: dict[str, Any]


class FlowIngestBatchRequest(BaseModel):
    flows: list[FlowIngestItem] = Field(min_length=1, max_length=2000)


class AlertStatusUpdateRequest(BaseModel):
    status: Literal["open", "investigating", "resolved", "false_positive"]
    actor: str = "analyst"
    note: str = ""


class ReplayStartRequest(BaseModel):
    source_path: str | None = None
    rate_fps: float = Field(default=100.0, ge=1.0, le=2000.0)


class HealthCheckRunRequest(BaseModel):
    sample_size: int = Field(default=300, ge=10, le=5000)
    seed: int | None = None


class DriftRecoveryRequest(BaseModel):
    action: Literal["acknowledge", "stage_retraining", "approve_promote", "resolve"]
    operator: str = "admin"
    approval_token: str | None = None
    note: str = ""
