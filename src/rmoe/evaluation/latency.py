"""High-resolution per-sample latency instrumentation for router and model steps."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LatencyTracker:
    """Tracks nanosecond timings for routing, prediction, and online updates."""

    router_ns: list[int] = field(default_factory=list)
    predict_total_ns: list[int] = field(default_factory=list)
    learn_ns: list[int] = field(default_factory=list)

    def record(self, router_ns: int | None, predict_total_ns: int, learn_ns: int) -> None:
        if router_ns is not None:
            self.router_ns.append(router_ns)
        self.predict_total_ns.append(predict_total_ns)
        self.learn_ns.append(learn_ns)

    @staticmethod
    def _summarize_us(samples_ns: list[int]) -> dict[str, float]:
        if not samples_ns:
            return {"mean_us": 0.0, "p50_us": 0.0, "p95_us": 0.0, "p99_us": 0.0}
        arr_us = np.asarray(samples_ns, dtype=np.float64) / 1_000.0
        return {
            "mean_us": float(np.mean(arr_us)),
            "p50_us": float(np.percentile(arr_us, 50)),
            "p95_us": float(np.percentile(arr_us, 95)),
            "p99_us": float(np.percentile(arr_us, 99)),
        }

    def summary(self) -> dict[str, dict[str, float]]:
        """Return latency percentiles in microseconds for router, predict, and learn."""
        return {
            "router": self._summarize_us(self.router_ns),
            "predict_total": self._summarize_us(self.predict_total_ns),
            "learn": self._summarize_us(self.learn_ns),
        }
