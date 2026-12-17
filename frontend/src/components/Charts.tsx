import React from "react";
import type { TimelineBucket } from "../types";

export const CLASS_ORDER = ["BENIGN", "DoS", "PortScan", "DDoS", "BruteForce", "Bot"];

export function TrafficLatencyChart({
  timeline,
  mode,
}: {
  timeline: TimelineBucket[];
  mode: "traffic" | "latency";
}) {
  if (!timeline.length) {
    return (
      <div className="empty-chart">
        Waiting for flow telemetry buckets... Start Approved Replay or ingest flows.
      </div>
    );
  }

  const width = 640;
  const height = 210;
  const pad = 28;
  const innerW = width - pad * 2;
  const innerH = height - pad * 2;

  const seriesA =
    mode === "traffic"
      ? timeline.map((b) => b.benign_count)
      : timeline.map((b) => b.p50_latency_us);
  const seriesB =
    mode === "traffic"
      ? timeline.map((b) => b.suspicious_count)
      : timeline.map((b) => b.p95_latency_us);

  const maxVal = Math.max(1, ...seriesA, ...seriesB);
  const xStep = timeline.length > 1 ? innerW / (timeline.length - 1) : innerW;

  const toPoints = (vals: number[]) =>
    vals
      .map((v, i) => {
        const x = pad + i * xStep;
        const y = pad + innerH - (v / maxVal) * innerH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg">
      <line x1={pad} y1={pad + innerH} x2={width - pad} y2={pad + innerH} stroke="#334155" />
      <line x1={pad} y1={pad} x2={pad} y2={pad + innerH} stroke="#334155" />
      <text x={pad + 4} y={pad + 10} fill="#94a3b8" fontSize="11">
        Max: {maxVal.toFixed(mode === "traffic" ? 0 : 1)}{mode === "latency" ? " µs" : " flows"}
      </text>
      <polyline
        fill="none"
        stroke={mode === "traffic" ? "#22c55e" : "#38bdf8"}
        strokeWidth="2.5"
        points={toPoints(seriesA)}
      />
      <polyline
        fill="none"
        stroke={mode === "traffic" ? "#ef4444" : "#f59e0b"}
        strokeWidth="2.5"
        points={toPoints(seriesB)}
      />
      <g transform={`translate(${width - 210}, 14)`} fontSize="11" fill="#cbd5e1">
        <rect x="0" y="0" width="10" height="10" fill={mode === "traffic" ? "#22c55e" : "#38bdf8"} />
        <text x="15" y="9">{mode === "traffic" ? "Benign" : "P50 Latency"}</text>
        <rect x="95" y="0" width="10" height="10" fill={mode === "traffic" ? "#ef4444" : "#f59e0b"} />
        <text x="110" y="9">{mode === "traffic" ? "Suspicious" : "P95 Latency"}</text>
      </g>
    </svg>
  );
}

export function DistributionBars({
  data,
  emptyLabel,
}: {
  data: Record<string, number>;
  emptyLabel: string;
}) {
  const entries = Object.entries(data).sort((a, b) => b[1] - a[1]);
  if (!entries.length) {
    return <div className="empty-chart">{emptyLabel}</div>;
  }
  const total = Math.max(
    1,
    entries.reduce((acc, [, v]) => acc + v, 0)
  );
  return (
    <div className="bar-list">
      {entries.map(([label, count]) => {
        const pct = (100 * count) / total;
        const isBenign = label === "BENIGN";
        return (
          <div key={label} className="bar-row">
            <div className="bar-meta">
              <span>{label}</span>
              <span>
                {count.toLocaleString()} ({pct.toFixed(1)}%)
              </span>
            </div>
            <div className="bar-track">
              <div
                className={`bar-fill ${isBenign ? "bar-benign" : "bar-attack"}`}
                style={{ width: `${Math.max(2, pct)}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ConfusionMatrixGrid({ matrix }: { matrix: number[][] }) {
  if (!matrix.length) return null;
  const maxCell = Math.max(1, ...matrix.flat());
  return (
    <div className="cm-wrapper">
      <table className="cm-table">
        <thead>
          <tr>
            <th>True \ Pred</th>
            {CLASS_ORDER.map((c) => (
              <th key={c}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rIdx) => (
            <tr key={CLASS_ORDER[rIdx] ?? rIdx}>
              <th>{CLASS_ORDER[rIdx] ?? rIdx}</th>
              {row.map((val, cIdx) => {
                const alpha = 0.1 + 0.75 * (val / maxCell);
                const bg =
                  rIdx === cIdx
                    ? `rgba(34, 197, 94, ${alpha.toFixed(2)})`
                    : val > 0
                    ? `rgba(239, 68, 68, ${alpha.toFixed(2)})`
                    : "rgba(30, 41, 59, 0.5)";
                return (
                  <td key={cIdx} style={{ backgroundColor: bg }}>
                    {val}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
