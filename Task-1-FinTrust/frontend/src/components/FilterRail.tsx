/** Left-hand filter rail for the portfolio dashboard.
 *
 * Every control here is bound to a value the backend actually filters on. The
 * dataset/run selects refetch the analytics payload; the remaining controls feed
 * the borrower table (which is the only surface with per-record granularity).
 * Nothing is decorative: a control whose source metric is unavailable for the
 * current dataset is rendered disabled with the reason, not hidden silently.
 */
import { useMemo } from 'react'
import { AnalyticsPayload, DatasetRecord } from '../api'
import { BAND_COLOR } from './analyticsCharts'

export interface DashboardFilters {
  datasetId: string
  runId: string
  bands: string[]
  outcome: 'all' | 'default' | 'repaid'
  search: string
  sort: string
  direction: 'asc' | 'desc'
}

export const EMPTY_FILTERS: Omit<DashboardFilters, 'datasetId' | 'runId'> = {
  bands: [],
  outcome: 'all',
  search: '',
  sort: 'probability',
  direction: 'desc',
}

const BANDS = ['Low', 'Moderate', 'Elevated', 'High'] as const

export function FilterRail({
  datasets, runs, filters, analytics, onChange, onReset, onClearAll, dirty,
}: {
  datasets: DatasetRecord[]
  runs: Array<{ run_id: string; status: string; created_at: string }>
  filters: DashboardFilters
  analytics: AnalyticsPayload | null
  onChange: (patch: Partial<DashboardFilters>) => void
  onReset: () => void
  onClearAll: () => void
  dirty: boolean
}) {
  const availability = analytics?.availability
  const dtiAvailable = availability?.avg_dti ?? false
  const utilAvailable = availability?.avg_utilization ?? false

  const bandCounts = useMemo(() => {
    const map: Record<string, number> = {}
    analytics?.risk_segments.forEach((s) => { map[s.segment] = s.count })
    return map
  }, [analytics])

  const selectedDataset = datasets.find((d) => d.dataset_id === filters.datasetId)
  const untrainable = selectedDataset?.available_for_training === false

  return (
    <aside className="filter-rail" aria-label="Dashboard filters">
      <div className="rail-head">
        <h2>Filters</h2>
        {dirty && <span className="badge badge-teal">Active</span>}
      </div>

      {/* ---------------- dataset ---------------- */}
      <section className="rail-group">
        <label className="rail-label" htmlFor="f-dataset">Dataset</label>
        <select
          id="f-dataset"
          className="select select-sm"
          value={filters.datasetId}
          onChange={(e) => onChange({ datasetId: e.target.value })}
        >
          {datasets.map((d) => (
            <option key={d.dataset_id} value={d.dataset_id}>
              {d.name} · {d.n_rows.toLocaleString()} rows
              {d.available_for_training === false ? ' (no file)' : ''}
            </option>
          ))}
        </select>
        {untrainable && (
          <p className="rail-hint warn">
            Source file absent — analytics cannot be computed for this dataset.
          </p>
        )}
        {selectedDataset && (
          <div className="rail-meta">
            <span>{selectedDataset.n_cols} columns</span>
            <span>·</span>
            <span>{selectedDataset.is_synthetic ? 'Synthetic' : 'Observed'}</span>
          </div>
        )}
      </section>

      {/* ---------------- model run ---------------- */}
      <section className="rail-group">
        <label className="rail-label" htmlFor="f-run">Model run</label>
        <select
          id="f-run"
          className="select select-sm"
          value={filters.runId}
          onChange={(e) => onChange({ runId: e.target.value })}
        >
          <option value="">Active run (default)</option>
          {runs.map((r) => (
            <option key={r.run_id} value={r.run_id}>
              {r.run_id} · {r.created_at.slice(0, 10)}
            </option>
          ))}
        </select>
        {analytics && (
          <p className="rail-hint">
            Scoring with <strong>{analytics.champion_label}</strong>
            {analytics.scored_by.calibration ? ` · ${analytics.scored_by.calibration}` : ''}
          </p>
        )}
      </section>

      {/* ---------------- outcome ---------------- */}
      <section className="rail-group">
        <span className="rail-label">Actual outcome</span>
        <div className="segmented" role="group" aria-label="Actual outcome filter">
          {(['all', 'default', 'repaid'] as const).map((o) => (
            <button
              key={o}
              type="button"
              className={`segment ${filters.outcome === o ? 'active' : ''}`}
              onClick={() => onChange({ outcome: o })}
              disabled={!analytics?.has_target}
            >
              {o === 'all' ? 'All' : o === 'default' ? 'Defaulted' : 'Repaid'}
            </button>
          ))}
        </div>
        {analytics && !analytics.has_target && (
          <p className="rail-hint">No target column — outcome filter disabled.</p>
        )}
      </section>

      {/* ---------------- risk band ---------------- */}
      <section className="rail-group">
        <span className="rail-label">Predicted risk band</span>
        <div className="check-list">
          {BANDS.map((b) => {
            const checked = filters.bands.includes(b)
            return (
              <label key={b} className={`check-row ${checked ? 'checked' : ''}`}>
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={(e) => onChange({
                    bands: e.target.checked
                      ? [...filters.bands, b]
                      : filters.bands.filter((x) => x !== b),
                  })}
                />
                <span className="legend-dot" style={{ background: BAND_COLOR[b] }} />
                <span className="check-name">{b}</span>
                <span className="check-count">{bandCounts[b]?.toLocaleString() ?? '—'}</span>
              </label>
            )
          })}
        </div>
        <p className="rail-hint">Bands follow the model's documented PD thresholds.</p>
      </section>

      {/* ---------------- metric availability ---------------- */}
      <section className="rail-group">
        <span className="rail-label">Financial metrics</span>
        <ul className="avail-list">
          <li className={utilAvailable ? 'ok' : 'off'}>
            <span className="avail-dot" />
            Credit utilization
            {!utilAvailable && <em>not in dataset</em>}
          </li>
          <li className={dtiAvailable ? 'ok' : 'off'}>
            <span className="avail-dot" />
            Debt-to-income
            {!dtiAvailable && <em>needs income column</em>}
          </li>
          <li className={availability?.avg_outstanding_balance ? 'ok' : 'off'}>
            <span className="avail-dot" />
            Outstanding balance
            {!availability?.avg_outstanding_balance && <em>not in dataset</em>}
          </li>
          <li className={availability?.delinq ? 'ok' : 'off'}>
            <span className="avail-dot" />
            Delinquency history
            {!availability?.delinq && <em>not in dataset</em>}
          </li>
        </ul>
      </section>

      {/* ---------------- search ---------------- */}
      <section className="rail-group">
        <label className="rail-label" htmlFor="f-search">Search borrower ref</label>
        <input
          id="f-search"
          className="input input-sm"
          placeholder="FT-000123"
          value={filters.search}
          onChange={(e) => onChange({ search: e.target.value })}
        />
      </section>

      {/* ---------------- actions ---------------- */}
      <div className="rail-actions">
        <button type="button" className="btn btn-primary btn-sm" onClick={onReset}>
          Apply filters
        </button>
        <button type="button" className="btn btn-secondary btn-sm" onClick={onClearAll} disabled={!dirty}>
          Clear all
        </button>
      </div>
      <p className="rail-foot">
        Filters apply to the borrower table; dataset and run changes rescore every chart.
      </p>
    </aside>
  )
}
