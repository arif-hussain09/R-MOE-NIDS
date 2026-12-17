export interface WorkerStatus {
  status: string;
  model_version: string;
  uptime_seconds: number;
  queue_depth: number;
  total_processed: number;
  total_errors: number;
  total_alerts: number;
  throughput_fps: number;
  dropped_db_writes: number;
  cpu_percent: number;
  memory_mb: number;
  drift_status: {
    feature_drift: {
      score: number;
      status: string;
      affected_features: Array<{
        feature: string;
        psi: number;
        ks_stat: number;
        ks_pvalue: number;
        window_mean: number;
        reference_mean: number;
      }>;
    };
    prediction_drift: {
      score: number;
      status: string;
      class_shifts: Record<string, { reference_pct: number; observed_pct: number }>;
    };
    concept_drift: {
      score: number;
      status: string;
    };
  };
}

export interface TimelineBucket {
  bucket_ts: string;
  total_flows: number;
  benign_count: number;
  suspicious_count: number;
  avg_latency_us: number;
  p50_latency_us: number;
  p95_latency_us: number;
  p99_latency_us: number;
  error_count: number;
}

export interface OverviewResponse {
  worker: WorkerStatus;
  overview: {
    total_flows: number;
    benign_flows: number;
    suspicious_flows: number;
    error_count: number;
    avg_confidence: number;
    class_distribution: Record<string, number>;
    protocol_distribution: Record<string, number>;
    alert_by_severity: Record<string, number>;
    open_alerts: number;
    latency_us: {
      avg: number;
      p50: number;
      p95: number;
      p99: number;
    };
    timeline: TimelineBucket[];
  };
  model: {
    version: string;
    dataset_source: string;
    trained_samples: number;
    eval_holdout_samples: number;
    trained_at: string;
    baseline_metrics: Record<string, number>;
  };
  replay: {
    is_running: boolean;
    source_path: string;
    rate_fps: number;
    emitted_count: number;
    current_file: string | null;
    last_error: string | null;
  };
  live_capture: {
    available: boolean;
    message: string;
  };
}

export interface FlowRecord {
  flow_id: string;
  timestamp: string;
  source_type: "live" | "replayed";
  src_ip: string | null;
  dst_ip: string | null;
  src_port: number | null;
  dst_port: number | null;
  protocol: string | null;
  duration: number | null;
  fwd_packets: number | null;
  bwd_packets: number | null;
  fwd_bytes: number | null;
  bwd_bytes: number | null;
  predicted_class: number | null;
  predicted_label: string | null;
  confidence: number | null;
  routing_mode: string | null;
  latency_us: number;
  status: string;
  error_message: string | null;
  model_version: string;
}

export interface AlertItem {
  alert_id: string;
  flow_id: string;
  timestamp: string;
  predicted_class: number;
  predicted_label: string;
  severity: "Critical" | "High" | "Medium" | "Low";
  confidence: number;
  status: "open" | "investigating" | "resolved" | "false_positive";
  src_ip: string | null;
  dst_ip: string | null;
  src_port: number | null;
  dst_port: number | null;
  protocol: string | null;
  source_type: string;
  evidence: {
    classification_note: string;
    routing_mode: string;
    router_probabilities: Record<string, number>;
    class_probabilities: Record<string, number>;
    top_anomalous_features: Array<{
      feature: string;
      observed: number;
      reference_mean: number;
      z_score: number;
    }>;
  };
  history?: Array<{
    changed_at: string;
    actor: string;
    from_status: string | null;
    to_status: string;
    note: string;
  }>;
}

export interface HealthCheckReport {
  check_id: string;
  run_at: string;
  model_version: string;
  sample_size: number;
  correct_count: number;
  incorrect_count: number;
  sample_ids: string[];
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  fpr: number;
  fnr: number;
  per_class: Record<
    string,
    { precision: number; recall: number; f1: number; support: number }
  >;
  confusion_matrix: number[][];
  avg_latency_us: number;
  health_score: number;
  comparison_with_previous?: {
    previous_check_id: string;
    previous_run_at: string;
    accuracy_delta: number;
    macro_f1_delta: number;
    health_score_delta: number;
  } | null;
}

export interface DriftEvent {
  event_id: string;
  detected_at: string;
  drift_type: "feature" | "prediction" | "concept";
  drift_score: number;
  severity: string;
  affected_features: string[];
  details: Record<string, unknown>;
  recovery_status: string;
  model_version: string;
}
