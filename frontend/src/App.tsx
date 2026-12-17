import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Database,
  HeartPulse,
  Network,
  Play,
  RefreshCw,
  ShieldAlert,
  Square,
  TrendingUp,
} from "lucide-react";
import { idsApi } from "./api";
import {
  ConfusionMatrixGrid,
  DistributionBars,
  TrafficLatencyChart,
} from "./components/Charts";
import type {
  AlertItem,
  DriftEvent,
  FlowRecord,
  HealthCheckReport,
  OverviewResponse,
} from "./types";

type TabId = "overview" | "model" | "alerts" | "health" | "drift";

export function App() {
  const [tab, setTab] = useState<TabId>("overview");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [flows, setFlows] = useState<FlowRecord[]>([]);
  const [alerts, setAlerts] = useState<AlertItem[]>([]);
  const [selectedAlert, setSelectedAlert] = useState<AlertItem | null>(null);
  const [healthReports, setHealthReports] = useState<HealthCheckReport[]>([]);
  const [driftEvents, setDriftEvents] = useState<DriftEvent[]>([]);
  const [wsConnected, setWsConnected] = useState(false);

  // Filters & controls
  const [replayRate, setReplayRate] = useState(120);
  const [alertSeverityFilter, setAlertSeverityFilter] = useState("");
  const [alertStatusFilter, setAlertStatusFilter] = useState("");
  const [alertSearch, setAlertSearch] = useState("");
  const [alertNote, setAlertNote] = useState("");
  const [hcSampleSize, setHcSampleSize] = useState(300);
  const [hcRunning, setHcRunning] = useState(false);
  const [approvalToken, setApprovalToken] = useState("");
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [ov, fl, al, hc, dr] = await Promise.all([
        idsApi.getOverview(),
        idsApi.listFlows({ limit: 40 }),
        idsApi.listAlerts({
          limit: 80,
          severity: alertSeverityFilter || undefined,
          status: alertStatusFilter || undefined,
          search: alertSearch || undefined,
        }),
        idsApi.listHealthChecks(),
        idsApi.listDriftEvents(),
      ]);
      setOverview(ov);
      setFlows(fl.flows);
      setAlerts(al.alerts);
      setHealthReports(hc.reports);
      setDriftEvents(dr.events);
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Failed to load API");
    }
  }, [alertSeverityFilter, alertStatusFilter, alertSearch]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/live`);
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "telemetry") {
          setOverview((prev) =>
            prev
              ? { ...prev, worker: msg.worker, overview: msg.overview }
              : prev
          );
          if (Array.isArray(msg.events) && msg.events.length > 0) {
            void refreshAll();
          }
        }
      } catch {
        // Ignore malformed websocket frame
      }
    };
    const timer = window.setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send("ping");
      }
      void refreshAll();
    }, 4000);
    return () => {
      window.clearInterval(timer);
      ws.close();
    };
  }, [refreshAll]);

  const handleToggleReplay = async () => {
    if (!overview) return;
    if (overview.replay.is_running) {
      await idsApi.stopReplay();
      setStatusMessage("Approved flow replay stopped.");
    } else {
      await idsApi.startReplay(replayRate);
      setStatusMessage(`Started approved flow replay at ${replayRate} flows/s.`);
    }
    await refreshAll();
  };

  const handleRunHealthCheck = async () => {
    setHcRunning(true);
    setStatusMessage(null);
    try {
      const res = await idsApi.runHealthCheck(hcSampleSize);
      setStatusMessage(
        `Health check ${res.report.check_id} completed (Score: ${res.report.health_score}/100).`
      );
      await refreshAll();
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Health check failed");
    } finally {
      setHcRunning(false);
    }
  };

  const handleOpenAlert = async (alertId: string) => {
    const detail = await idsApi.getAlertDetail(alertId);
    setSelectedAlert(detail);
    setAlertNote("");
  };

  const handleUpdateAlert = async (newStatus: string) => {
    if (!selectedAlert) return;
    const updated = await idsApi.updateAlertStatus(
      selectedAlert.alert_id,
      newStatus,
      alertNote
    );
    setSelectedAlert(updated);
    setAlertNote("");
    await refreshAll();
  };

  const handleDriftAction = async (
    eventId: string,
    action: "acknowledge" | "stage_retraining" | "approve_promote" | "resolve"
  ) => {
    try {
      await idsApi.recoverDriftEvent(
        eventId,
        action,
        action === "approve_promote" ? approvalToken : undefined
      );
      setStatusMessage(`Updated drift event ${eventId} -> ${action}.`);
      await refreshAll();
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Recovery action failed");
    }
  };

  const ov = overview?.overview;
  const worker = overview?.worker;
  const latestHc = healthReports[0] ?? null;

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <ShieldAlert size={24} className="brand-icon" />
          <div>
            <div className="brand-title">R-MoE Live IDS</div>
            <div className="brand-sub">{worker?.model_version ?? "Loading..."}</div>
          </div>
        </div>

        <nav className="nav">
          <button className={tab === "overview" ? "active" : ""} onClick={() => setTab("overview")}>
            <Network size={16} /> Network Overview
          </button>
          <button className={tab === "model" ? "active" : ""} onClick={() => setTab("model")}>
            <Cpu size={16} /> Model Telemetry
          </button>
          <button className={tab === "alerts" ? "active" : ""} onClick={() => setTab("alerts")}>
            <AlertTriangle size={16} /> Alerts ({ov?.open_alerts ?? 0})
          </button>
          <button className={tab === "health" ? "active" : ""} onClick={() => setTab("health")}>
            <HeartPulse size={16} /> Health Check
          </button>
          <button className={tab === "drift" ? "active" : ""} onClick={() => setTab("drift")}>
            <TrendingUp size={16} /> Drift &amp; Recovery
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="pill-row">
            <span className={`dot ${wsConnected ? "dot-green" : "dot-amber"}`} />
            <span>{wsConnected ? "Live Stream Connected" : "Polling Mode"}</span>
          </div>
          <div className="replay-box">
            <label>Replay Rate (flows/s)</label>
            <input
              type="number"
              min={1}
              max={2000}
              value={replayRate}
              onChange={(e) => setReplayRate(Number(e.target.value) || 50)}
            />
            <button className="btn-primary" onClick={handleToggleReplay}>
              {overview?.replay.is_running ? <Square size={14} /> : <Play size={14} />}
              {overview?.replay.is_running ? "Stop Replay" : "Start Approved Replay"}
            </button>
          </div>
          <button
            className="btn-secondary"
            onClick={async () => {
              const res = await idsApi.backupDatabase();
              setStatusMessage(`SQLite backup written to ${res.backup_path}`);
            }}
          >
            <Database size={14} /> Backup Monitoring DB
          </button>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div>
            <h1>
              {tab === "overview" && "Network Monitoring Overview"}
              {tab === "model" && "Model Inference & Resource Telemetry"}
              {tab === "alerts" && "Suspicious Flow Alerts & Investigation"}
              {tab === "health" && "Manual Model Health Check"}
              {tab === "drift" && "3-Way Drift Monitoring & Controlled Recovery"}
            </h1>
            <p className="muted">
              Predictions indicate suspicious/predicted activity (never confirmed attacks).{" "}
              {overview?.live_capture.message}
            </p>
          </div>
          <button className="btn-secondary" onClick={() => void refreshAll()}>
            <RefreshCw size={14} /> Refresh
          </button>
        </header>

        {statusMessage && <div className="banner">{statusMessage}</div>}

        {tab === "overview" && ov && (
          <div className="page-grid">
            <section className="kpi-row">
              <div className="card kpi">
                <span>Total Flows Processed</span>
                <strong>{ov.total_flows.toLocaleString()}</strong>
              </div>
              <div className="card kpi">
                <span>Benign Flows</span>
                <strong className="text-green">{ov.benign_flows.toLocaleString()}</strong>
              </div>
              <div className="card kpi">
                <span>Suspicious Flows</span>
                <strong className="text-red">{ov.suspicious_flows.toLocaleString()}</strong>
              </div>
              <div className="card kpi">
                <span>Open Alerts</span>
                <strong className="text-amber">{ov.open_alerts.toLocaleString()}</strong>
              </div>
            </section>

            <section className="two-col">
              <div className="card">
                <h3>Traffic Volume Over Time</h3>
                <TrafficLatencyChart timeline={ov.timeline} mode="traffic" />
              </div>
              <div className="card">
                <h3>Predicted Attack Category Distribution</h3>
                <DistributionBars
                  data={ov.class_distribution}
                  emptyLabel="No classified flows recorded yet."
                />
              </div>
            </section>

            <section className="two-col">
              <div className="card">
                <h3>Protocol Breakdown</h3>
                <DistributionBars
                  data={ov.protocol_distribution}
                  emptyLabel="No protocol data yet."
                />
              </div>
              <div className="card">
                <h3>Alert Severity Summary</h3>
                <DistributionBars
                  data={ov.alert_by_severity}
                  emptyLabel="No suspicious alerts generated yet."
                />
              </div>
            </section>

            <section className="card">
              <h3>Recent Network Flows</h3>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Source</th>
                      <th>Src → Dst</th>
                      <th>Proto</th>
                      <th>Predicted Class</th>
                      <th>Confidence</th>
                      <th>Route</th>
                      <th>Latency</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {flows.map((f) => (
                      <tr key={f.flow_id}>
                        <td>
                          <span className={`badge badge-${f.source_type}`}>
                            {f.source_type.toUpperCase()}
                          </span>
                        </td>
                        <td>
                          {f.src_ip ?? "—"}:{f.src_port ?? "—"} → {f.dst_ip ?? "—"}:
                          {f.dst_port ?? "—"}
                        </td>
                        <td>{f.protocol ?? "—"}</td>
                        <td>
                          <span
                            className={
                              f.predicted_class === 0 ? "text-green" : "text-red"
                            }
                          >
                            {f.predicted_label ?? "ERROR"}
                          </span>
                        </td>
                        <td>
                          {f.confidence !== null
                            ? `${(f.confidence * 100).toFixed(1)}%`
                            : "—"}
                        </td>
                        <td>{f.routing_mode ?? "—"}</td>
                        <td>{f.latency_us.toFixed(1)} µs</td>
                        <td>{f.status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}

        {tab === "model" && worker && ov && (
          <div className="page-grid">
            <section className="kpi-row">
              <div className="card kpi">
                <span>Operational Status</span>
                <strong className="text-green">
                  <Activity size={18} /> {worker.status.toUpperCase()}
                </strong>
              </div>
              <div className="card kpi">
                <span>Throughput</span>
                <strong>{worker.throughput_fps.toFixed(1)} flows/s</strong>
              </div>
              <div className="card kpi">
                <span>Avg / P50 / P95 / P99 Latency</span>
                <strong className="small-strong">
                  {ov.latency_us.avg.toFixed(0)} / {ov.latency_us.p50.toFixed(0)} /{" "}
                  {ov.latency_us.p95.toFixed(0)} / {ov.latency_us.p99.toFixed(0)} µs
                </strong>
              </div>
              <div className="card kpi">
                <span>Errors / Dropped Writes</span>
                <strong className={ov.error_count > 0 ? "text-red" : ""}>
                  {ov.error_count} / {worker.dropped_db_writes}
                </strong>
              </div>
            </section>

            <section className="two-col">
              <div className="card">
                <h3>Inference Latency Over Time (P50 vs P95)</h3>
                <TrafficLatencyChart timeline={ov.timeline} mode="latency" />
              </div>
              <div className="card">
                <h3>Deployed Model &amp; Resource Utilization</h3>
                <ul className="spec-list">
                  <li>
                    <span>Model Version</span>
                    <strong>{overview?.model.version}</strong>
                  </li>
                  <li>
                    <span>Training Corpus</span>
                    <strong>
                      {overview?.model.dataset_source} (
                      {overview?.model.trained_samples.toLocaleString()} rows)
                    </strong>
                  </li>
                  <li>
                    <span>Average Prediction Confidence</span>
                    <strong>{(ov.avg_confidence * 100).toFixed(1)}%</strong>
                  </li>
                  <li>
                    <span>Queue Depth</span>
                    <strong>{worker.queue_depth}</strong>
                  </li>
                  <li>
                    <span>Process CPU / Memory</span>
                    <strong>
                      {worker.cpu_percent.toFixed(1)}% / {worker.memory_mb.toFixed(1)} MB
                    </strong>
                  </li>
                </ul>
              </div>
            </section>
          </div>
        )}

        {tab === "alerts" && (
          <div className="page-grid">
            <section className="card filter-bar">
              <input
                placeholder="Search IP, flow ID, or alert ID..."
                value={alertSearch}
                onChange={(e) => setAlertSearch(e.target.value)}
              />
              <select
                value={alertSeverityFilter}
                onChange={(e) => setAlertSeverityFilter(e.target.value)}
              >
                <option value="">All Severities</option>
                <option value="Critical">Critical</option>
                <option value="High">High</option>
                <option value="Medium">Medium</option>
                <option value="Low">Low</option>
              </select>
              <select
                value={alertStatusFilter}
                onChange={(e) => setAlertStatusFilter(e.target.value)}
              >
                <option value="">All Statuses</option>
                <option value="open">Open</option>
                <option value="investigating">Investigating</option>
                <option value="resolved">Resolved</option>
                <option value="false_positive">False Positive</option>
              </select>
            </section>

            <div className="two-col alerts-layout">
              <section className="card">
                <h3>Security Alerts ({alerts.length})</h3>
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Severity</th>
                        <th>Predicted Class</th>
                        <th>Score</th>
                        <th>Src → Dst</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {alerts.map((a) => (
                        <tr
                          key={a.alert_id}
                          className={`clickable ${
                            selectedAlert?.alert_id === a.alert_id ? "selected-row" : ""
                          }`}
                          onClick={() => void handleOpenAlert(a.alert_id)}
                        >
                          <td>
                            <span className={`sev sev-${a.severity.toLowerCase()}`}>
                              {a.severity}
                            </span>
                          </td>
                          <td>Suspicious: {a.predicted_label}</td>
                          <td>{(a.confidence * 100).toFixed(1)}%</td>
                          <td>
                            {a.src_ip ?? "—"} → {a.dst_ip ?? "—"}:{a.dst_port ?? "—"}
                          </td>
                          <td>{a.status}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="card">
                <h3>Alert Investigation Inspector</h3>
                {!selectedAlert ? (
                  <div className="empty-chart">
                    Select an alert to inspect router weights, anomalous features, and audit history.
                  </div>
                ) : (
                  <div className="inspector">
                    <p className="notice">{selectedAlert.evidence.classification_note}</p>
                    <p>
                      <strong>Flow ID:</strong> {selectedAlert.flow_id} |{" "}
                      <strong>Source:</strong> {selectedAlert.source_type} |{" "}
                      <strong>Route:</strong> {selectedAlert.evidence.routing_mode}
                    </p>
                    <h4>Top Anomalous Features (vs. Reference Mean)</h4>
                    <ul className="spec-list">
                      {selectedAlert.evidence.top_anomalous_features.map((feat) => (
                        <li key={feat.feature}>
                          <span>{feat.feature}</span>
                          <strong>
                            {feat.observed} (ref {feat.reference_mean}, z={feat.z_score})
                          </strong>
                        </li>
                      ))}
                    </ul>
                    <h4>Update Investigation Status</h4>
                    <textarea
                      rows={2}
                      placeholder="Analyst investigation note..."
                      value={alertNote}
                      onChange={(e) => setAlertNote(e.target.value)}
                    />
                    <div className="btn-group">
                      <button onClick={() => void handleUpdateAlert("investigating")}>
                        Mark Investigating
                      </button>
                      <button onClick={() => void handleUpdateAlert("resolved")}>
                        Resolve
                      </button>
                      <button onClick={() => void handleUpdateAlert("false_positive")}>
                        False Positive
                      </button>
                    </div>
                    <h4>Audit History</h4>
                    <ul className="history-list">
                      {(selectedAlert.history ?? []).map((h, i) => (
                        <li key={i}>
                          <span>{h.changed_at.slice(0, 19)}</span> —{" "}
                          <strong>{h.to_status}</strong> ({h.actor}): {h.note}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </section>
            </div>
          </div>
        )}

        {tab === "health" && (
          <div className="page-grid">
            <section className="card hc-toolbar">
              <div>
                <h3>Manual Model Health Check (Non-Blocking Snapshot)</h3>
                <p className="muted">
                  Randomly samples frozen holdout ground-truth data using an isolated clone.
                  HealthScore = 100 × (0.50·MacroF1 + 0.30·Accuracy + 0.20·(1−FPR)).
                </p>
              </div>
              <div className="hc-actions">
                <input
                  type="number"
                  min={20}
                  max={3000}
                  value={hcSampleSize}
                  onChange={(e) => setHcSampleSize(Number(e.target.value) || 300)}
                />
                <button
                  className="btn-primary"
                  disabled={hcRunning}
                  onClick={() => void handleRunHealthCheck()}
                >
                  <HeartPulse size={16} />
                  {hcRunning ? "Evaluating..." : "Run Health Check"}
                </button>
              </div>
            </section>

            {latestHc && (
              <>
                <section className="kpi-row">
                  <div className="card kpi">
                    <span>Health Score</span>
                    <strong className="text-green">{latestHc.health_score} / 100</strong>
                  </div>
                  <div className="card kpi">
                    <span>Accuracy / Macro F1</span>
                    <strong>
                      {(latestHc.accuracy * 100).toFixed(2)}% /{" "}
                      {(latestHc.macro_f1 * 100).toFixed(2)}%
                    </strong>
                  </div>
                  <div className="card kpi">
                    <span>FPR / FNR</span>
                    <strong>
                      {(latestHc.fpr * 100).toFixed(2)}% / {(latestHc.fnr * 100).toFixed(2)}%
                    </strong>
                  </div>
                  <div className="card kpi">
                    <span>Samples (Correct / Wrong)</span>
                    <strong>
                      {latestHc.sample_size} ({latestHc.correct_count} / {latestHc.incorrect_count})
                    </strong>
                  </div>
                </section>

                <section className="two-col">
                  <div className="card">
                    <h3>Confusion Matrix</h3>
                    <ConfusionMatrixGrid matrix={latestHc.confusion_matrix} />
                  </div>
                  <div className="card">
                    <h3>Per-Class Performance ({latestHc.model_version})</h3>
                    <table>
                      <thead>
                        <tr>
                          <th>Class</th>
                          <th>Precision</th>
                          <th>Recall</th>
                          <th>F1</th>
                          <th>Support</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(latestHc.per_class).map(([cls, m]) => (
                          <tr key={cls}>
                            <td>{cls}</td>
                            <td>{(m.precision * 100).toFixed(1)}%</td>
                            <td>{(m.recall * 100).toFixed(1)}%</td>
                            <td>{(m.f1 * 100).toFixed(1)}%</td>
                            <td>{m.support}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {latestHc.comparison_with_previous && (
                      <p className="muted" style={{ marginTop: 12 }}>
                        Delta vs {latestHc.comparison_with_previous.previous_check_id}: Acc{" "}
                        {(latestHc.comparison_with_previous.accuracy_delta * 100).toFixed(2)}%, F1{" "}
                        {(latestHc.comparison_with_previous.macro_f1_delta * 100).toFixed(2)}%
                      </p>
                    )}
                  </div>
                </section>
              </>
            )}
          </div>
        )}

        {tab === "drift" && worker && (
          <div className="page-grid">
            <section className="kpi-row">
              <div className="card kpi">
                <span>Feature Drift (Max PSI)</span>
                <strong>
                  {worker.drift_status.feature_drift.score.toFixed(3)} (
                  {worker.drift_status.feature_drift.status})
                </strong>
              </div>
              <div className="card kpi">
                <span>Prediction Drift (JSD)</span>
                <strong>
                  {worker.drift_status.prediction_drift.score.toFixed(3)} (
                  {worker.drift_status.prediction_drift.status})
                </strong>
              </div>
              <div className="card kpi">
                <span>Concept Drift (F1 Drop)</span>
                <strong>
                  {worker.drift_status.concept_drift.score.toFixed(3)} (
                  {worker.drift_status.concept_drift.status})
                </strong>
              </div>
            </section>

            <section className="card">
              <h3>Controlled Recovery Approval Gate</h3>
              <p className="muted">
                Production weights are never replaced automatically. Enter an operator approval token
                after candidate validation to authorize model promotion.
              </p>
              <input
                placeholder="Operator approval token (required for approve_promote)..."
                value={approvalToken}
                onChange={(e) => setApprovalToken(e.target.value)}
              />
            </section>

            <section className="card">
              <h3>Historical Drift Events ({driftEvents.length})</h3>
              <table>
                <thead>
                  <tr>
                    <th>Detected</th>
                    <th>Type</th>
                    <th>Score</th>
                    <th>Severity</th>
                    <th>Affected Features</th>
                    <th>Recovery Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {driftEvents.map((ev) => (
                    <tr key={ev.event_id}>
                      <td>{ev.detected_at.slice(0, 19)}</td>
                      <td>{ev.drift_type}</td>
                      <td>{ev.drift_score.toFixed(4)}</td>
                      <td>{ev.severity}</td>
                      <td>{ev.affected_features.slice(0, 4).join(", ") || "—"}</td>
                      <td>{ev.recovery_status}</td>
                      <td className="btn-group">
                        <button onClick={() => void handleDriftAction(ev.event_id, "acknowledge")}>
                          Ack
                        </button>
                        <button
                          onClick={() => void handleDriftAction(ev.event_id, "stage_retraining")}
                        >
                          Stage Retrain
                        </button>
                        <button
                          onClick={() => void handleDriftAction(ev.event_id, "approve_promote")}
                        >
                          Approve Promote
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
