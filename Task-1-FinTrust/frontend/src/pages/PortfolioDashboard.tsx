/** FinTrust portfolio analytics dashboard.
 *
 * Data flow: every number and series on this page comes from
 * `GET /api/analytics/{dataset}` (aggregates) or
 * `GET /api/analytics/{dataset}/borrowers` (paged derived records), plus the
 * existing `/api/models` and `/api/models/{run}/shap/global` endpoints. Nothing
 * is hardcoded or simulated; unavailable metrics render as explicit
 * "not available" states with the backend's own reason string.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  api, AnalyticsPayload, ApiError, DatasetRecord, ModelsResponse,
} from '../api'
import {
  DelinquencyChart, ModelMetricsChart, ModelRadar, OutcomeDonut,
  PortfolioCompositionChart, PredictedVsActualChart, ProbabilityDistributionChart,
  RiskSegmentChart, SegmentBarsChart, ShapImportanceChart,
} from '../components/analyticsCharts'
import { BorrowerTable } from '../components/BorrowerTable'
import { DashboardFilters, EMPTY_FILTERS, FilterRail } from '../components/FilterRail'
import { KpiCard } from '../components/KpiCard'
import { EmptyState, ErrorBlock, Loading, Notice, PageHead, int, num, pct } from '../components/ui'

type SegmentKey = 'utilization' | 'dti' | 'balance' | 'delinquency'

const SEGMENT_TABS: Array<{ key: SegmentKey; label: string; metric: string }> = [
  { key: 'utilization', label: 'Utilization', metric: 'avg_utilization' },
  { key: 'dti', label: 'Debt-to-income', metric: 'avg_dti' },
  { key: 'balance', label: 'Balance', metric: 'avg_outstanding_balance' },
  { key: 'delinquency', label: 'Delinquency', metric: 'delinq' },
]

export default function PortfolioDashboard() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([])
  const [runs, setRuns] = useState<Array<{ run_id: string; status: string; created_at: string }>>([])
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [shap, setShap] = useState<{ features: string[]; mean_abs_shap: number[] } | null>(null)

  const [filters, setFilters] = useState<DashboardFilters>({
    datasetId: '', runId: '', ...EMPTY_FILTERS,
  })
  const [analytics, setAnalytics] = useState<AnalyticsPayload | null>(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<{ message: string; detail?: string; code?: string; status?: number } | null>(null)
  const [segment, setSegment] = useState<SegmentKey>('utilization')
  const [showExportNote, setShowExportNote] = useState<string | null>(null)

  const requestId = useRef(0)

  /* ---------------- initial load: options ---------------- */
  useEffect(() => {
    let alive = true
    Promise.all([api.listDatasets(), api.listRuns(), api.models()])
      .then(([ds, rs, ms]) => {
        if (!alive) return
        setDatasets(ds)
        setRuns(rs)
        setModels(ms)
        // Prefer the dataset the active run was trained on: scoring a dataset
        // with a model fitted elsewhere is legitimate but not the default view.
        const activeManifestDataset = ms.dataset_name
        const preferred =
          ds.find((d) => d.name === activeManifestDataset && d.available_for_training !== false) ??
          ds.find((d) => d.is_synthetic === ms.is_synthetic && d.available_for_training !== false) ??
          ds.find((d) => d.available_for_training !== false) ??
          ds[0]
        if (preferred) {
          setFilters((f) => (f.datasetId ? f : { ...f, datasetId: preferred.dataset_id }))
        } else {
          setLoading(false)
        }
      })
      .catch((e) => {
        if (!alive) return
        setError({ message: e instanceof Error ? e.message : String(e) })
        setLoading(false)
      })
    return () => { alive = false }
  }, [])

  /* ---------------- analytics refetch ---------------- */
  const loadAnalytics = useCallback(async () => {
    if (!filters.datasetId) return
    const id = ++requestId.current
    setBusy(true)
    setError(null)
    try {
      const payload = await api.analytics(filters.datasetId, filters.runId || undefined)
      if (id !== requestId.current) return  // a newer request superseded this one
      setAnalytics(payload)
    } catch (e) {
      if (id !== requestId.current) return
      const err = e as ApiError
      const d = (typeof err.detail === 'object' && err.detail ? err.detail : {}) as {
        error?: string; instructions?: string
      }
      setAnalytics(null)
      setError({
        message: err.message,
        status: err.status,
        // A structured error code is authoritative; message-text matching is not.
        code: d.error,
        detail: d.instructions,
      })
    } finally {
      if (id === requestId.current) { setBusy(false); setLoading(false) }
    }
  }, [filters.datasetId, filters.runId])

  useEffect(() => { loadAnalytics() }, [loadAnalytics])

  /* ---------------- SHAP for the active run ---------------- */
  useEffect(() => {
    let alive = true
    const runId = filters.runId || models?.run_id
    if (!runId) return
    api.shapGlobal(runId)
      .then((s) => { if (alive) setShap({ features: s.features, mean_abs_shap: s.mean_abs_shap }) })
      .catch(() => { if (alive) setShap(null) })
    return () => { alive = false }
  }, [filters.runId, models?.run_id])

  const onChange = (patch: Partial<DashboardFilters>) => setFilters((f) => ({ ...f, ...patch }))
  const onReset = () => { loadAnalytics() }
  const onClearAll = () => setFilters((f) => ({ ...f, ...EMPTY_FILTERS }))

  const dirty =
    filters.bands.length > 0 || filters.outcome !== 'all' || filters.search.trim() !== '' ||
    !!filters.runId

  /* ---------------- model comparison rows ---------------- */
  const comparison = useMemo(() => {
    if (!models?.available) return []
    return models.models.map((m) => ({
      label: m.label,
      roc: m.test_metrics?.roc_auc ?? null,
      pr: m.test_metrics?.pr_auc ?? null,
      precision: m.test_metrics?.precision ?? 0,
      recall: m.test_metrics?.recall ?? 0,
      f1: m.test_metrics?.f1 ?? 0,
      champion: m.is_champion,
    }))
  }, [models])

  /* ---------------- CSV export ---------------- */
  const exportCsv = (rows: Array<Record<string, unknown>>, scope: 'page' | 'filtered') => {
    if (!rows.length) return
    const cols = Object.keys(rows[0])
    const esc = (v: unknown) => {
      const s = v === null || v === undefined ? '' : String(v)
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
    }
    const csv = [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n')
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')
    a.href = url
    a.download = `fintrust-borrowers-${filters.datasetId}-${scope}-${stamp}.csv`
    document.body.appendChild(a)
    a.click()
    a.remove()
    URL.revokeObjectURL(url)
    setShowExportNote(
      `Exported ${rows.length.toLocaleString()} ${scope === 'page' ? 'page' : 'filtered'} records. ` +
      'The file contains derived fields and pseudonymous references only.',
    )
    window.setTimeout(() => setShowExportNote(null), 6000)
  }

  /* ---------------- render guards ---------------- */
  if (loading) return <Loading label="Loading portfolio analytics…" />

  if (error && !analytics) {
    const unavailable =
      error.code === 'dataset_unavailable' ||
      error.code === 'bundle_unavailable' ||
      error.status === 409
    return (
      <>
        <PageHead title="Portfolio Analytics" sub="Dataset-level credit-risk analysis" />
        {unavailable ? (
          <div className="card">
            <EmptyState
              title={
                error.code === 'bundle_unavailable'
                  ? 'This run cannot rescore records'
                  : 'This dataset cannot be analysed'
              }
              body={`${error.message}${error.detail ? ` ${error.detail}` : ''}`}
              action={<Link className="btn btn-secondary" to="/dataset">Open Dataset Studio</Link>}
            />
          </div>
        ) : (
          <ErrorBlock message={error.message} onRetry={loadAnalytics} />
        )}
      </>
    )
  }

  if (!datasets.length) {
    return (
      <>
        <PageHead title="Portfolio Analytics" sub="Dataset-level credit-risk analysis" />
        <div className="card">
          <EmptyState
            title="No datasets yet"
            body="Create the synthetic demonstration dataset or upload a labelled CSV to populate the analytics dashboard."
            action={<Link className="btn btn-primary" to="/dataset">Go to Dataset Studio</Link>}
          />
        </div>
      </>
    )
  }

  const segments = analytics?.financial_segments ?? {}
  const segmentsFor = segments[segment] ?? []
  const segmentAvailable = analytics
    ? analytics.availability[
        (SEGMENT_TABS.find((s) => s.key === segment)?.metric ?? 'avg_utilization') as
          keyof AnalyticsPayload['availability']
      ] !== false
    : false

  return (
    <>
      <PageHead
        title="Portfolio Analytics"
        sub={
          analytics
            ? <>
                {analytics.n_rows.toLocaleString()} records · {analytics.n_columns} columns ·
                scored by <strong>{analytics.champion_label}</strong> ({analytics.run_id})
                {busy && <span className="muted"> · updating…</span>}
              </>
            : 'Dataset-level credit-risk analysis'
        }
        actions={<>
          <button className="btn btn-secondary" type="button" onClick={loadAnalytics} disabled={busy}>
            {busy ? 'Refreshing…' : 'Refresh'}
          </button>
          <Link className="btn btn-ghost" to="/dataset">Dataset Studio</Link>
        </>}
      />

      {analytics?.is_synthetic && (
        <Notice tone="warn">
          <strong>Synthetic demonstration data.</strong> "{analytics.dataset_name}" is
          generated from a known formula, so its metrics measure pipeline behaviour
          rather than real borrower risk.
        </Notice>
      )}
      {analytics && !analytics.is_synthetic && (
        <Notice tone="info">
          <strong>Observed dataset.</strong> {analytics.dataset_name}
          {analytics.dataset_origin === 'historical_public'
            ? ' — credit-card repayment (Taiwan, 2005). Not loan-origination or bureau data.'
            : ' — uploaded customer data.'}
        </Notice>
      )}
      {analytics && analytics.run_trained_on_this_dataset === false && (
        <Notice tone="neutral">
          <strong>Cross-dataset scoring.</strong> The selected run
          <span className="mono"> {analytics.run_id}</span> was trained on
          "{analytics.run_training_dataset ?? 'another dataset'}", not on the dataset
          currently displayed. Probabilities here are that model applied out-of-sample to
          different data, so treat them as illustrative rather than a measure of this
          dataset's own risk.
        </Notice>
      )}

      {showExportNote && <div className="notice notice-neutral small">{showExportNote}</div>}

      <div className="dash-layout">
        <FilterRail
          datasets={datasets}
          runs={runs}
          filters={filters}
          analytics={analytics}
          onChange={onChange}
          onReset={onReset}
          onClearAll={onClearAll}
          dirty={dirty}
        />

        <div className="dash-main">
          {/* -------- KPI row -------- */}
          <section className="kpi-row" aria-label="Key performance indicators">
            {analytics
              ? analytics.kpis.map((kpi) => <KpiCard key={kpi.key} kpi={kpi} />)
              : Array.from({ length: 6 }).map((_, i) => (
                  <div key={i} className="kpi-card kpi-skeleton" />
                ))}
          </section>

          {busy && !analytics && <Loading label="Scoring dataset…" />}

          {analytics && (
            <>
              {/* -------- row 1: portfolio + outcome -------- */}
              <div className="grid grid-3-1 mb-4">
                <section className="card chart-card">
                  <div className="chart-head">
                    <div>
                      <h2>Portfolio composition by risk band</h2>
                      <p className="card-sub">Borrowers per band with mean modelled default probability</p>
                    </div>
                  </div>
                  <div className="chart-body">
                    <PortfolioCompositionChart segments={analytics.risk_segments} />
                  </div>
                  <p className="chart-caption">
                    Bands are cut on the model's own thresholds: &lt;15%, 15–30%, 30–50%, ≥50%.
                  </p>
                </section>

                <section className="card chart-card">
                  <div className="chart-head">
                    <div>
                      <h2>Actual outcome</h2>
                      <p className="card-sub">Observed default vs repaid</p>
                    </div>
                  </div>
                  <div className="chart-body chart-body-tall">
                    {analytics.default_split ? (
                      <OutcomeDonut split={analytics.default_split} />
                    ) : (
                      <div className="chart-empty">No target column in this dataset.</div>
                    )}
                  </div>
                </section>
              </div>

              {/* -------- row 2: risk bands + distribution -------- */}
              <div className="grid grid-2 mb-4">
                <section className="card chart-card">
                  <div className="chart-head">
                    <div>
                      <h2>Actual default rate by risk band</h2>
                      <p className="card-sub">Whether the model's ranking separates real outcomes</p>
                    </div>
                  </div>
                  <div className="chart-body">
                    <RiskSegmentChart segments={analytics.risk_segments} />
                  </div>
                  <p className="chart-caption">
                    A good ranker should rise monotonically from Low to High.
                  </p>
                </section>

                <section className="card chart-card">
                  <div className="chart-head">
                    <div>
                      <h2>Predicted probability distribution</h2>
                      <p className="card-sub">Model PD across all records, split by outcome</p>
                    </div>
                  </div>
                  <div className="chart-body">
                    <ProbabilityDistributionChart
                      bins={analytics.probability_distribution}
                      hasTarget={analytics.has_target}
                    />
                  </div>
                  <p className="chart-caption">{analytics.probability_display_note}</p>
                </section>
              </div>

              {/* -------- row 3: financial segment -------- */}
              <section className="card chart-card mb-4">
                <div className="chart-head">
                  <div>
                    <h2>Default rate by financial segment</h2>
                    <p className="card-sub">
                      Quartile segmentation of each available financial metric
                    </p>
                  </div>
                  <div className="chart-tabs">
                    {SEGMENT_TABS.map((tab) => {
                      const available = analytics.availability[
                        tab.metric as keyof AnalyticsPayload['availability']
                      ] !== false
                      return (
                        <button
                          key={tab.key} type="button"
                          className={`chart-tab ${segment === tab.key ? 'active' : ''}`}
                          onClick={() => setSegment(tab.key)}
                          disabled={!available}
                          title={available ? undefined : 'Not available in this dataset'}
                        >
                          {tab.label}
                        </button>
                      )
                    })}
                  </div>
                </div>
                <div className="chart-body">
                  {segmentAvailable && segmentsFor.length > 0 ? (
                    <SegmentBarsChart
                      segments={segmentsFor}
                      color={segment === 'delinquency' ? '#7c3aed' : '#0e7c86'}
                    />
                  ) : (
                    <div className="chart-empty">
                      <strong>Not available for this dataset.</strong>
                      <div style={{ marginTop: 6 }}>
                        {analytics.availability.reasons?.[
                          (SEGMENT_TABS.find((s) => s.key === segment)?.metric ?? '') as string
                        ] ?? 'This dataset does not contain the required column.'}
                      </div>
                    </div>
                  )}
                </div>
                <p className="chart-caption">
                  {segment === 'delinquency'
                    ? 'Delinquency = worst repayment status across the recorded periods (UCI: 0 = no delay, 1 = 1 month late, …).'
                    : 'Quartiles are computed over all records in the selected dataset.'}
                </p>
              </section>

              {/* -------- row 4: behaviour -------- */}
              <div className="grid grid-2 mb-4">
                <section className="card chart-card">
                  <div className="chart-head">
                    <div>
                      <h2>Delinquency and default</h2>
                      <p className="card-sub">Observed default rate by repayment history</p>
                    </div>
                  </div>
                  <div className="chart-body">
                    {analytics.delinquency &&
                     analytics.delinquency.default_rate_ever_late !== null &&
                     analytics.delinquency.default_rate_never_late !== null ? (
                      <DelinquencyChart delinquency={analytics.delinquency} />
                    ) : (
                      <div className="chart-empty">Delinquency history not recorded in this dataset.</div>
                    )}
                  </div>
                  {analytics.delinquency && (
                    <ul className="stat-strip">
                      <li>
                        <span className="stat-label">Ever late</span>
                        <span className="stat-value">{pct(analytics.delinquency.share_ever_late, 1)}</span>
                      </li>
                      <li>
                        <span className="stat-label">30+ days</span>
                        <span className="stat-value">{pct(analytics.delinquency.share_30_plus, 1)}</span>
                      </li>
                      <li>
                        <span className="stat-label">90+ days</span>
                        <span className="stat-value">{pct(analytics.delinquency.share_90_plus, 1)}</span>
                      </li>
                      <li>
                        <span className="stat-label">Mean worst status</span>
                        <span className="stat-value">{num(analytics.delinquency.mean_worst_status, 2)}</span>
                      </li>
                    </ul>
                  )}
                </section>

                <section className="card chart-card">
                  <div className="chart-head">
                    <div>
                      <h2>Predicted vs observed default rate</h2>
                      <p className="card-sub">Across probability deciles — calibration in the tail</p>
                    </div>
                  </div>
                  <div className="chart-body">
                    {analytics.has_target ? (
                      <PredictedVsActualChart bins={analytics.probability_distribution} />
                    ) : (
                      <div className="chart-empty">Requires a target column.</div>
                    )}
                  </div>
                  <p className="chart-caption">
                    If the model is well calibrated the two lines track each other.
                  </p>
                </section>
              </div>

              {/* -------- row 5: model + shap -------- */}
              <div className="grid grid-3-2 mb-4">
                <section className="card chart-card">
                  <div className="chart-head">
                    <div>
                      <h2>Model performance</h2>
                      <p className="card-sub">
                        Test-set metrics from run <span className="mono">{models?.run_id ?? '—'}</span>
                      </p>
                    </div>
                    <Link className="btn btn-ghost btn-sm" to="/comparison">Full comparison →</Link>
                  </div>
                  <div className="chart-body">
                    {comparison.length ? (
                      <ModelMetricsChart models={comparison} />
                    ) : (
                      <div className="chart-empty">No evaluation report available.</div>
                    )}
                  </div>
                  <table className="mini-table">
                    <thead>
                      <tr>
                        <th>Model</th><th className="num">ROC</th><th className="num">PR</th>
                        <th className="num">Prec.</th><th className="num">Rec.</th><th className="num">F1</th>
                      </tr>
                    </thead>
                    <tbody>
                      {comparison.map((m) => (
                        <tr key={m.label} className={m.champion ? 'row-champion' : ''}>
                          <td>
                            {m.label}
                            {m.champion && <span className="badge badge-teal" style={{ marginLeft: 6 }}>Champion</span>}
                          </td>
                          <td className="num">{num(m.roc, 3)}</td>
                          <td className="num">{num(m.pr, 3)}</td>
                          <td className="num">{pct(m.precision, 1)}</td>
                          <td className="num">{pct(m.recall, 1)}</td>
                          <td className="num">{pct(m.f1, 1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="chart-caption">
                    Non-champion rows come from the saved evaluation report — only the
                    champion artifact is persisted for rescoring.
                  </p>
                </section>

                <section className="card chart-card">
                  <div className="chart-head">
                    <div>
                      <h2>SHAP feature importance</h2>
                      <p className="card-sub">Mean |SHAP| from the run's stored explanations</p>
                    </div>
                  </div>
                  <div className="chart-body">
                    {shap && shap.features.length ? (
                      <ShapImportanceChart features={shap.features} values={shap.mean_abs_shap} />
                    ) : (
                      <div className="chart-empty">SHAP summary not stored for this run.</div>
                    )}
                  </div>
                  <p className="chart-caption" style={{ padding: '0 18px' }}>
                    Mean absolute SHAP contribution across the explained sample — a measure
                    of influence on this model's output, not evidence of causation.
                  </p>
                  <div className="flex gap-2 wrap" style={{ padding: '4px 18px 14px' }}>
                    <Link className="btn btn-ghost btn-sm" to="/explainability">Local explanations →</Link>
                  </div>
                </section>
              </div>

              {/* -------- row 6: model radar -------- */}
              {comparison.length > 1 && (
                <div className="grid grid-2 mb-4">
                  <section className="card chart-card">
                    <div className="chart-head">
                      <div>
                        <h2>Metric profile by model</h2>
                        <p className="card-sub">Shape comparison across all five metrics</p>
                      </div>
                    </div>
                    <div className="chart-body">
                      <ModelRadar models={comparison} />
                    </div>
                  </section>

                  <section className="card chart-card">
                    <div className="chart-head">
                      <div>
                        <h2>Repayment behaviour</h2>
                        <p className="card-sub">How much of the latest statement borrowers repaid</p>
                      </div>
                    </div>
                    <div className="chart-body chart-body-center">
                      {analytics.repayment ? (
                        <div className="stat-grid">
                          <div className="stat-block">
                            <div className="stat-block-value">{pct(analytics.repayment.median_coverage, 1)}</div>
                            <div className="stat-block-label">Median coverage of latest statement</div>
                          </div>
                          <div className="stat-block">
                            <div className="stat-block-value">{pct(analytics.repayment.share_full_or_over, 1)}</div>
                            <div className="stat-block-label">Repaid 100% or more</div>
                          </div>
                          <div className="stat-block">
                            <div className="stat-block-value">{pct(analytics.repayment.share_under_half, 1)}</div>
                            <div className="stat-block-label">Repaid under half</div>
                          </div>
                          <div className="stat-block">
                            <div className="stat-block-value">{int(analytics.repayment.measurable_rows)}</div>
                            <div className="stat-block-label">Records with a measurable statement</div>
                          </div>
                        </div>
                      ) : (
                        <div className="chart-empty">No bill/payment columns in this dataset.</div>
                      )}
                    </div>
                  </section>
                </div>
              )}

              {/* -------- borrower table -------- */}
              <BorrowerTable
                datasetId={analytics.dataset_id}
                runId={filters.runId}
                bands={filters.bands}
                outcome={filters.outcome}
                search={filters.search}
                initialSort={filters.sort}
                initialDirection={filters.direction}
                onExport={(rows) => exportCsv(rows as unknown as Array<Record<string, unknown>>, rows.length <= 100 ? 'page' : 'filtered')}
              />

              {/* -------- provenance -------- */}
              <section className="card provenance-card">
                <div className="card-head"><h2>How these figures are produced</h2></div>
                <div className="card-body">
                  <ul className="provenance-list">
                    <li>
                      Every KPI and chart is computed server-side from the dataset's
                      canonical training frame, scored by run
                      <span className="mono"> {analytics.run_id}</span>'s champion
                      ({analytics.champion_label}).
                    </li>
                    <li>{analytics.scored_by.note}</li>
                    <li>
                      Metric definitions match the model: bands at 15/30/50%, utilisation as
                      {analytics.availability.utilization_basis
                        ? ` ${analytics.availability.utilization_basis}`
                        : ' revolving balance ÷ limit'}.
                    </li>
                    <li className="muted">{analytics.human_review_notice}</li>
                  </ul>
                </div>
              </section>
            </>
          )}
        </div>
      </div>
    </>
  )
}
