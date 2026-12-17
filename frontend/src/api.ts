import type {
  AlertItem,
  DriftEvent,
  FlowRecord,
  HealthCheckReport,
  OverviewResponse,
} from "./types";

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const idsApi = {
  getOverview: () => apiFetch<OverviewResponse>("/api/v1/overview"),
  listFlows: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return apiFetch<{ flows: FlowRecord[]; count: number }>(`/api/v1/flows?${qs}`);
  },
  listAlerts: (params: Record<string, string | number | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") qs.set(k, String(v));
    });
    return apiFetch<{ alerts: AlertItem[]; count: number }>(`/api/v1/alerts?${qs}`);
  },
  getAlertDetail: (alertId: string) =>
    apiFetch<AlertItem>(`/api/v1/alerts/${encodeURIComponent(alertId)}`),
  updateAlertStatus: (
    alertId: string,
    status: string,
    note: string,
    actor = "analyst"
  ) =>
    apiFetch<AlertItem>(`/api/v1/alerts/${encodeURIComponent(alertId)}`, {
      method: "PATCH",
      body: JSON.stringify({ status, note, actor }),
    }),
  startReplay: (rate_fps: number, source_path?: string) =>
    apiFetch<{ is_running: boolean; source_path: string; rate_fps: number }>(
      "/api/v1/replay/start",
      {
        method: "POST",
        body: JSON.stringify({ rate_fps, source_path: source_path || null }),
      }
    ),
  stopReplay: () =>
    apiFetch<{ is_running: boolean; emitted_count: number }>("/api/v1/replay/stop", {
      method: "POST",
    }),
  runHealthCheck: (sample_size = 300) =>
    apiFetch<{ report: HealthCheckReport; concept_drift_event: DriftEvent | null }>(
      "/api/v1/health-checks/run",
      {
        method: "POST",
        body: JSON.stringify({ sample_size }),
      }
    ),
  listHealthChecks: () =>
    apiFetch<{ reports: HealthCheckReport[] }>("/api/v1/health-checks"),
  listDriftEvents: (drift_type?: string) =>
    apiFetch<{
      status: OverviewResponse["worker"]["drift_status"];
      events: DriftEvent[];
    }>(
      `/api/v1/drift/events${drift_type ? `?drift_type=${encodeURIComponent(drift_type)}` : ""}`
    ),
  recoverDriftEvent: (
    eventId: string,
    action: "acknowledge" | "stage_retraining" | "approve_promote" | "resolve",
    approval_token?: string,
    note = ""
  ) =>
    apiFetch<DriftEvent>(`/api/v1/drift/${encodeURIComponent(eventId)}/recover`, {
      method: "POST",
      body: JSON.stringify({ action, approval_token, note }),
    }),
  backupDatabase: () =>
    apiFetch<{ backup_path: string }>("/api/v1/storage/backup", { method: "POST" }),
};
