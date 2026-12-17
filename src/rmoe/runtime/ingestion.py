"""Flow ingestion contracts, 77-feature validation, replay streamer, and live adapter."""

from __future__ import annotations

import math
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from rmoe.data.labels import (
    CANONICAL_CICFLOWMETER_FEATURES,
    CICIOT2023_TO_CANONICAL_FEATURES,
)

SourceType = Literal["live", "replayed"]


class FeatureValidationError(ValueError):
    """Raised when an incoming flow lacks required features or contains Inf/NaN."""


@dataclass(frozen=True)
class FlowEnvelope:
    """Normalized network-flow payload entering the background inference queue."""

    flow_id: str
    timestamp: str
    source_type: SourceType
    raw_features: dict[str, Any]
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


def validate_and_prepare_features(
    raw_features: dict[str, Any],
    expected_features: tuple[str, ...] = CANONICAL_CICFLOWMETER_FEATURES,
) -> dict[str, float]:
    """Validate and coerce an incoming flow dict to the exact 77 canonical features."""
    normalized_in: dict[str, Any] = {}
    for key, val in raw_features.items():
        clean_key = str(key).strip()
        canonical_key = CICIOT2023_TO_CANONICAL_FEATURES.get(clean_key, clean_key)
        normalized_in[canonical_key] = val

    missing = [f for f in expected_features if f not in normalized_in]
    if missing:
        raise FeatureValidationError(
            f"Missing {len(missing)} required flow feature(s), e.g. {missing[:5]}."
        )

    cleaned: dict[str, float] = {}
    for fname in expected_features:
        raw_val = normalized_in[fname]
        try:
            fval = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise FeatureValidationError(
                f"Non-numeric value for feature '{fname}': {raw_val!r}"
            ) from exc
        if not math.isfinite(fval):
            raise FeatureValidationError(
                f"Non-finite value ({fval}) for feature '{fname}'."
            )
        cleaned[fname] = fval

    return cleaned


def _safe_int(val: Any) -> int | None:
    try:
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return None
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any) -> float | None:
    try:
        if val is None:
            return None
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def _protocol_name(proto_val: Any) -> str:
    code = _safe_int(proto_val)
    if code == 6:
        return "TCP"
    if code == 17:
        return "UDP"
    if code == 1:
        return "ICMP"
    if proto_val is not None and str(proto_val).strip():
        return str(proto_val).strip()
    return "FLOW"


def envelope_from_row(row: dict[str, Any], source_type: SourceType = "replayed") -> FlowEnvelope:
    """Build a :class:`FlowEnvelope` from a CSV/JSON flow dictionary."""
    clean_row = {str(k).strip(): v for k, v in row.items()}
    renamed = {CICIOT2023_TO_CANONICAL_FEATURES.get(k, k): v for k, v in clean_row.items()}

    dst_port = _safe_int(renamed.get("Destination Port"))
    src_port = _safe_int(clean_row.get("Src Port"))
    duration = _safe_float(renamed.get("Flow Duration"))
    fwd_pkts = _safe_int(renamed.get("Total Fwd Packets"))
    bwd_pkts = _safe_int(renamed.get("Total Backward Packets"))
    fwd_bytes = _safe_float(renamed.get("Total Length of Fwd Packets"))
    bwd_bytes = _safe_float(renamed.get("Total Length of Bwd Packets"))

    return FlowEnvelope(
        flow_id=str(clean_row.get("Flow ID") or uuid.uuid4()),
        timestamp=datetime.now(timezone.utc).isoformat(),
        source_type=source_type,
        src_ip=str(clean_row["Src IP"]) if clean_row.get("Src IP") is not None else None,
        dst_ip=str(clean_row["Dst IP"]) if clean_row.get("Dst IP") is not None else None,
        src_port=src_port,
        dst_port=dst_port,
        protocol=_protocol_name(clean_row.get("Protocol")),
        duration=duration,
        fwd_packets=fwd_pkts,
        bwd_packets=bwd_pkts,
        fwd_bytes=fwd_bytes,
        bwd_bytes=bwd_bytes,
        raw_features=renamed,
    )


class ReplayFlowIngestor:
    """Replays approved flow CSV shards continuously into the inference queue.

    Clearly tags every emitted record with ``source_type='replayed'`` and never
    touches ``data/eval/``.
    """

    def __init__(
        self,
        source_path: Path | str,
        target_queue: queue.Queue[FlowEnvelope],
        rate_fps: float = 100.0,
        chunk_size: int = 2000,
    ) -> None:
        self.source_path = Path(source_path)
        self.target_queue = target_queue
        self.rate_fps = max(1.0, rate_fps)
        self.chunk_size = chunk_size
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.emitted_count = 0
        self.current_file: str | None = None
        self.last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, rate_fps: float | None = None) -> None:
        if self.is_running:
            return
        if rate_fps is not None:
            self.rate_fps = max(1.0, rate_fps)
        self._stop_event.clear()
        self.last_error = None
        self._thread = threading.Thread(target=self._run, name="rmoe-replay-ingestor", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def _discover_files(self) -> list[Path]:
        if self.source_path.is_file():
            return [self.source_path]
        files = sorted(self.source_path.rglob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No replay CSV files found under {self.source_path}")
        return files

    def _run(self) -> None:
        try:
            files = self._discover_files()
        except Exception as exc:
            self.last_error = str(exc)
            return

        interval_s = 1.0 / self.rate_fps
        file_idx = 0
        while not self._stop_event.is_set():
            fpath = files[file_idx % len(files)]
            self.current_file = fpath.name
            file_idx += 1
            try:
                for chunk in pd.read_csv(fpath, chunksize=self.chunk_size, low_memory=False):
                    if self._stop_event.is_set():
                        break
                    chunk.columns = chunk.columns.str.strip()
                    # Shuffle chunk rows so replay mixes benign & attack flows realistically
                    chunk = chunk.sample(frac=1.0)
                    for row in chunk.to_dict(orient="records"):
                        if self._stop_event.is_set():
                            break
                        env = envelope_from_row(row, source_type="replayed")
                        while not self._stop_event.is_set():
                            try:
                                self.target_queue.put(env, timeout=0.2)
                                self.emitted_count += 1
                                break
                            except queue.Full:
                                continue
                        time.sleep(interval_s)
            except Exception as exc:
                self.last_error = f"{fpath.name}: {exc}"
                time.sleep(1.0)


@dataclass
class LiveCaptureAdapter:
    """Extensible interface for live NIC packet-to-flow capture (Npcap/tshark/scapy)."""

    interface: str = "eth0"

    def is_available(self) -> tuple[bool, str]:
        """Check whether packet capture binaries/drivers are available on the host."""
        import shutil

        if shutil.which("tshark") or shutil.which("dumpcap"):
            return True, "tshark/dumpcap available."
        return (
            False,
            "Live packet capture requires Npcap + tshark/dumpcap on PATH. Use HTTP Flow Ingest or Approved Replay for demo operation.",
        )
