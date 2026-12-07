/** Typed API client. All requests are same-origin (Vite proxies /api and /health). */

export interface HealthResponse {
  status: string
  model_ready: boolean
  active_run_id: string | null
  champion: string | null
  version: string
  disclaimer: string
}

export interface ValidationReport {
  is_valid: boolean
  errors: string[]
  warnings: string[]
  column_mapping: Record<string, string>
  unmapped_columns: string[]
  excluded_columns: string[]
  row_count: number
  target_present: boolean
  target_default_rate: number | null
  target_value_counts: Record<string, number>
}

export interface ColumnProfile {
  name: string
  dtype: string
  missing_count: number
  missing_fraction: number
  unique_count: number
}

export interface DataProfile {
  row_count: number
  column_count: number
  columns: ColumnProfile[]
  duplicate_rows: number
  numeric_summaries: Record<string, {
    mean: number; std: number; min: number; p25: number; median: number
    p75: number; max: number; skew: number; outlier_count_iqr: number
  }>
  target_distribution: {
    positive_count: number; negative_count: number
    default_rate: number; imbalance_ratio_neg_to_pos: number | null
  } | null
  correlations_with_target: Record<string, number>
  warnings: string[]
}

export interface DatasetRecord {
  dataset_id: string
  name: string
  source?: string
  created_at?: string
  n_rows: number
  n_cols: number
  is_synthetic: boolean
  target_default_rate?: number | null
  validation?: ValidationReport
  profile?: DataProfile
  synthetic_label?: string | null
  column_mapping?: Record<string, string>
  /** Whether the canonical training file is present (set by the backend). */
  available_for_training?: boolean
  availability_reason?: string
  availability_message?: string
}

export interface Metrics {
  threshold: number
  roc_auc: number | null
  pr_auc: number | null
  precision: number
  recall: number
  f1: number
  specificity: number
  false_positive_rate: number
  brier_score: number
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number }
  support: { positive: number; negative: number }
  classification_report: Record<string, unknown>
}

export interface ModelInfo {
  name: string
  label: string
  params: Record<string, unknown>
  imbalance_handling: string
  optuna_best_cv_pr_auc: number | null
  validation_metrics: Metrics
  train_metrics?: Metrics
  test_metrics?: Metrics
  generalization_gap_pr_auc: number
  is_champion: boolean
}

export interface ModelsResponse {
  available: boolean
  message?: string
  run_id?: string
  champion?: string
  champion_label?: string
  selection_rationale?: string
  created_at?: string
  models: ModelInfo[]
  calibration?: Record<string, unknown>
  split?: Record<string, { rows: number; default_rate: number; positive_count: number; negative_count: number }>
  shap?: { method?: string; top_feature?: string; n_samples_explained?: number; error?: string; beeswarm_plot?: string }
  optuna?: Record<string, { best_params: Record<string, unknown>; best_value: number; n_trials: number; history: Array<{ trial: number; value: number | null }> }>
  plots?: Record<string, string>
  duration_seconds?: number
  /** Provenance of the data this run was trained on. */
  dataset_origin?: 'synthetic' | 'historical_public' | 'user_upload' | 'unknown'
  dataset_name?: string
  is_synthetic?: boolean | null
}

export interface CurvesPayload {
  roc: { fpr: number[]; tpr: number[]; thresholds: number[] }
  pr: { precision: number[]; recall: number[]; thresholds: number[] }
  calibration_bins: { bins: Array<{ bin: number; count: number; mean_predicted: number; observed_rate: number }> }
  probability_distribution: { bin_edges: number[]; positive_counts: number[]; negative_counts: number[] }
  threshold_analysis: {
    cost_fp: number; cost_fn: number; note: string
    points: Array<{ threshold: number; precision: number; recall: number; fp: number; fn: number; tp: number; tn: number; cost: number }>
    best_threshold_by_cost: { threshold: number; precision: number; recall: number; fp: number; fn: number; cost: number }
  }
}

export interface RunRecord {
  run_id: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  log: Array<{ ts: string; message: string }>
  manifest: Record<string, unknown> | null
  error: string | null
  created_at: string
  updated_at: string
}

export interface PredictionResult {
  prediction_id: string
  probability: number
  risk_band: string
  threshold: number
  above_threshold: boolean
  run_id: string
  human_review_notice: string
}

export interface LocalExplanation {
  method: string
  probability: number
  base_value: number | null
  top_contributions: Array<{ feature: string; value: number; shap: number; direction?: string }>
  all_contributions: Array<{ feature: string; value: number; shap: number; direction?: string }>
  prediction_id?: string
  probability_at_prediction?: number
  champion_label?: string
  note?: string
  human_review_notice?: string
  is_calibrated_model?: boolean
  explanation_target?: string
}

class ApiError extends Error {
  status: number
  detail: unknown
  constructor(message: string, status: number, detail: unknown) {
    super(message)
    this.status = status
    this.detail = detail
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(path, options)
  const text = await res.text()
  let body: unknown = null
  try { body = text ? JSON.parse(text) : null } catch { body = text }
  if (!res.ok) {
    const detail = (body as { detail?: unknown })?.detail ?? body
    const message =
      typeof detail === 'string' ? detail
        : (detail as { message?: string })?.message
          ?? `Request failed (${res.status})`
    throw new ApiError(message, res.status, detail)
  }
  return body as T
}

export const api = {
  health: () => request<HealthResponse>('/health'),

  // Datasets
  listDatasets: () => request<DatasetRecord[]>('/api/datasets'),
  createDemoDataset: (rows = 3000, seed = 42) =>
    request<DatasetRecord>(`/api/datasets/demo?n_rows=${rows}&seed=${seed}`, { method: 'POST' }),
  uploadDataset: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return request<DatasetRecord>('/api/datasets/upload', { method: 'POST', body: fd })
  },
  getDataset: (id: string) => request<DatasetRecord>(`/api/datasets/${id}`),
  getProfile: (id: string) => request<DatasetRecord & { profile: DataProfile; column_mapping: Record<string, string> }>(`/api/datasets/${id}/profile`),
  preview: (id: string, limit = 10) =>
    request<{ columns: string[]; rows: (string | number)[][] }>(`/api/datasets/${id}/preview?limit=${limit}`),

  // Training
  startTraining: (opts: {
    dataset_id: string; models: string[]; n_trials: number; seed: number
    test_size: number; val_size: number; calibrate: boolean
  }) => request<{ run_id: string; status: string }>('/api/training/run', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(opts),
  }),
  getRun: (id: string) => request<RunRecord>(`/api/training/${id}`),
  listRuns: () => request<Array<{ run_id: string; status: string; created_at: string }>>('/api/training'),

  // Models
  models: () => request<ModelsResponse>('/api/models'),
  metrics: (runId = 'latest') => request<Record<string, unknown> & { curves: CurvesPayload }>(`/api/models/${runId}/metrics`),
  shapGlobal: (runId = 'latest') => request<{
    method: string; n_samples_explained: number; features: string[]
    mean_abs_shap: number[]; top_feature: string; caveat: string; champion_label: string
  }>(`/api/models/${runId}/shap/global`),

  // Predictions
  predict: (features: Record<string, number | null>, threshold = 0.5) =>
    request<PredictionResult>('/api/predictions', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features, threshold }),
    }),
  explain: (predictionId: string) =>
    request<LocalExplanation>(`/api/predictions/${predictionId}/explanation`),
  sampleRecords: (limit = 8) =>
    request<{ records: Array<{ record_ref: string; features: Record<string, number | null> }> }>(
      `/api/predictions/samples/test-records?limit=${limit}`),

  plotUrl: (plotPath: string) => `/api/models/plots/${plotPath}`,
}

export { ApiError }
