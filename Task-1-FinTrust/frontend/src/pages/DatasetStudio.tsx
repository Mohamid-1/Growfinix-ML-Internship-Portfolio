import { useCallback, useEffect, useRef, useState } from 'react'
import { api, DatasetRecord } from '../api'
import {
  ErrorBlock, Kpi, Loading, Notice, PageHead, Spinner, SyntheticBanner, int, pct,
} from '../components/ui'

export default function DatasetStudio() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([])
  const [selected, setSelected] = useState<DatasetRecord | null>(null)
  const [preview, setPreview] = useState<{ columns: string[]; rows: (string | number)[][] } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [tab, setTab] = useState<'profile' | 'mapping' | 'quality' | 'preview'>('profile')
  const [uploadError, setUploadError] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const loadList = useCallback(async () => {
    setLoading(true)
    try {
      const list = await api.listDatasets()
      setDatasets(list)
      if (list.length && !selected) {
        const full = await api.getDataset(list[0].dataset_id)
        setSelected(full)
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }, [selected])

  useEffect(() => { loadList() }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const selectDataset = async (id: string) => {
    setPreview(null)
    try {
      setSelected(await api.getDataset(id))
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const loadPreview = async () => {
    if (!selected) return
    try {
      setPreview(await api.preview(selected.dataset_id, 8))
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const createDemo = async () => {
    setBusy(true); setError(null)
    try {
      const ds = await api.createDemoDataset(3000, 42)
      await loadList()
      await selectDataset(ds.dataset_id)
    } catch (e) {
      setError((e as Error).message)
    } finally { setBusy(false) }
  }

  const onUpload = async (file: File) => {
    setBusy(true); setError(null); setUploadError(null)
    try {
      const ds = await api.uploadDataset(file)
      await loadList()
      await selectDataset(ds.dataset_id)
    } catch (e) {
      const err = e as Error & { detail?: { report?: { errors?: string[]; warnings?: string[] } } }
      const det = err.detail?.report
      setUploadError(
        det?.errors?.length
          ? det.errors.join(' ')
          : err.message,
      )
    } finally {
      setBusy(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  if (loading) return <Loading label="Loading datasets…" />

  const profile = selected?.profile
  const validation = selected?.validation
  const mapping = selected?.column_mapping ?? {}

  return (
    <>
      <PageHead
        title="Dataset Studio"
        sub="Load a dataset, map columns to canonical credit fields, and review data quality before training. Supervised training requires a binary default target (1 = default)."
      />

      {error && <div className="mb-4"><ErrorBlock message={error} onRetry={loadList} /></div>}

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Synthetic demonstration data</h2></div>
          <div className="card-body">
            <p className="small muted mb-3">
              Deterministic generator (seeded) producing credit-card-style records:
              credit limit, 7-period delinquency status, bill and payment amounts,
              income, debt obligations and a binary default label. Every record is
              synthetic — no real borrower data is used.
            </p>
            <button className="btn btn-primary" onClick={createDemo} disabled={busy}>
              {busy ? <><Spinner /> Generating…</> : 'Generate 3,000 synthetic records'}
            </button>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Upload a licensed CSV</h2></div>
          <div className="card-body">
            <p className="small muted mb-3">
              Maximum 25 MB. The schema is validated and mapped automatically:
              target, income, debt, credit limit, balance, delinquency history and
              bill/payment amounts. Sensitive demographic columns are excluded from
              modelling.
            </p>
            <input
              ref={fileRef}
              type="file"
              accept=".csv"
              style={{ display: 'none' }}
              onChange={(e) => { const f = e.target.files?.[0]; if (f) onUpload(f) }}
            />
            <button className="btn btn-secondary" onClick={() => fileRef.current?.click()} disabled={busy}>
              {busy ? <><Spinner dark /> Uploading…</> : 'Choose CSV file'}
            </button>
            {uploadError && (
              <div className="notice notice-danger mt-3">
                <div>
                  <strong>Upload rejected.</strong>
                  <div className="mt-2 small">{uploadError}</div>
                  <div className="tiny mt-2">
                    Required: a binary target column named e.g. <span className="inline-code">default</span>,{' '}
                    <span className="inline-code">target</span> or{' '}
                    <span className="inline-code">default.payment.next.month</span>.
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {datasets.length === 0 ? (
        <div className="card">
          <div className="card-body empty-state">
            <h3>No datasets yet</h3>
            <p>Generate the synthetic demo dataset or upload a CSV to begin.</p>
          </div>
        </div>
      ) : (
        <div className="card mb-4">
          <div className="card-head">
            <h2>Datasets</h2>
            <span className="badge badge-slate">{datasets.length} registered</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Dataset</th><th>Source</th><th className="num">Rows</th>
                  <th className="num">Columns</th><th className="num">Default rate</th>
                  <th>Type</th><th></th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((d) => (
                  <tr key={d.dataset_id} className={selected?.dataset_id === d.dataset_id ? 'row-highlight' : ''}>
                    <td style={{ fontWeight: 550 }}>{d.name}</td>
                    <td className="small muted">{d.source}</td>
                    <td className="num">{int(d.n_rows)}</td>
                    <td className="num">{d.n_cols}</td>
                    <td className="num">{pct(d.target_default_rate)}</td>
                    <td>
                      {d.is_synthetic
                        ? <span className="badge badge-amber">Synthetic</span>
                        : <span className="badge badge-slate">Uploaded</span>}
                      {d.available_for_training === false && (
                        <span className="badge badge-red" style={{ marginLeft: 6 }}
                              title={d.availability_message || 'Canonical training file missing'}>
                          Not trainable
                        </span>
                      )}
                    </td>
                    <td className="text-right">
                      <button className="btn btn-ghost btn-sm" onClick={() => { selectDataset(d.dataset_id); window.scrollTo({ top: 400, behavior: 'smooth' }) }}>
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {selected && (
        <>
          {selected.available_for_training === false && (
        <Notice tone="warn">
          <strong>This dataset cannot be retrained.</strong>{' '}
          {selected.availability_message ||
            'Its canonical training file is missing from this workspace.'}{' '}
          The model artifacts and evaluation results already trained on it remain
          available for scoring and comparison.
        </Notice>
      )}

      {selected.is_synthetic && (
            <div className="mb-4">
              <SyntheticBanner />
            </div>
          )}

          <div className="grid grid-4 mb-4">
            <Kpi label="Rows" value={int(profile?.row_count)} sub={`${profile?.column_count ?? 0} columns`} />
            <Kpi
              label="Defaults"
              value={int(profile?.target_distribution?.positive_count)}
              sub={`Default rate ${pct(profile?.target_distribution?.default_rate)}`}
            />
            <Kpi
              label="Imbalance ratio"
              value={profile?.target_distribution?.imbalance_ratio_neg_to_pos
                ? `${profile.target_distribution.imbalance_ratio_neg_to_pos.toFixed(1)} : 1`
                : '—'}
              sub="Non-default : default"
            />
            <Kpi
              label="Duplicate rows"
              value={int(profile?.duplicate_rows)}
              sub={profile?.duplicate_rows ? 'Flagged, not altered' : 'None detected'}
            />
          </div>

          {validation && (validation.errors.length > 0 || validation.warnings.length > 0) && (
            <div className="grid gap-3 mb-4">
              {validation.errors.map((e, i) => (
                <Notice key={`e${i}`} tone="danger"><strong>Validation error:</strong> {e}</Notice>
              ))}
              {validation.warnings.map((w, i) => (
                <Notice key={`w${i}`} tone="warn">{w}</Notice>
              ))}
            </div>
          )}

          <div className="card">
            <div className="card-head">
              <h2>Data profile</h2>
              <span className="badge badge-teal">Privacy-safe aggregates only</span>
            </div>
            <div className="card-body" style={{ paddingTop: 8 }}>
              <div className="tabs">
                {(['profile', 'mapping', 'quality', 'preview'] as const).map((t) => (
                  <button key={t} className={`tab ${tab === t ? 'active' : ''}`} onClick={() => { setTab(t); if (t === 'preview' && !preview) loadPreview() }}>
                    {t === 'profile' ? 'Numeric summary' : t === 'mapping' ? 'Column mapping' : t === 'quality' ? 'Quality & warnings' : 'Sample rows'}
                  </button>
                ))}
              </div>

              {tab === 'profile' && (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Column</th><th className="num">Missing</th><th className="num">Unique</th>
                        <th className="num">Mean</th><th className="num">Median</th>
                        <th className="num">P25</th><th className="num">P75</th>
                        <th className="num">Outliers (IQR)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(profile?.columns ?? []).map((c) => {
                        const s = profile?.numeric_summaries[c.name]
                        return (
                          <tr key={c.name}>
                            <td className="mono" style={{ fontSize: 12 }}>{c.name}</td>
                            <td className="num">{pct(c.missing_fraction)}</td>
                            <td className="num">{int(c.unique_count)}</td>
                            <td className="num">{s ? int(s.mean) : '—'}</td>
                            <td className="num">{s ? int(s.median) : '—'}</td>
                            <td className="num">{s ? int(s.p25) : '—'}</td>
                            <td className="num">{s ? int(s.p75) : '—'}</td>
                            <td className="num">{s ? int(s.outlier_count_iqr) : '—'}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {tab === 'mapping' && (
                <>
                  <p className="small muted mb-3">
                    Uploaded column names are mapped to canonical fields consumed by the
                    feature engine. Unmapped and sensitive columns are shown separately.
                  </p>
                  <div className="table-wrap">
                    <table>
                      <thead><tr><th>Source column</th><th>Canonical field</th></tr></thead>
                      <tbody>
                        {Object.entries(mapping).map(([src, canon]) => (
                          <tr key={src}>
                            <td className="mono" style={{ fontSize: 12 }}>{src}</td>
                            <td><span className="badge badge-teal">{canon}</span></td>
                          </tr>
                        ))}
                        {(validation?.excluded_columns ?? []).map((c) => (
                          <tr key={c}>
                            <td className="mono" style={{ fontSize: 12 }}>{c}</td>
                            <td><span className="badge badge-red">excluded (sensitive)</span></td>
                          </tr>
                        ))}
                        {(validation?.unmapped_columns ?? []).map((c) => (
                          <tr key={c}>
                            <td className="mono" style={{ fontSize: 12 }}>{c}</td>
                            <td><span className="badge badge-slate">not used</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {tab === 'quality' && (
                <>
                  <h3 className="mb-2">Largest correlations with target</h3>
                  {profile && Object.keys(profile.correlations_with_target).length > 0 ? (
                    <div className="table-wrap mb-4">
                      <table>
                        <thead><tr><th>Feature</th><th className="num">Pearson r with target</th></tr></thead>
                        <tbody>
                          {Object.entries(profile.correlations_with_target)
                            .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
                            .slice(0, 12)
                            .map(([k, v]) => (
                              <tr key={k}>
                                <td className="mono" style={{ fontSize: 12 }}>{k}</td>
                                <td className="num">{v.toFixed(3)}</td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  ) : <p className="muted small mb-4">No correlations available.</p>}
                  <h3 className="mb-2">Profile warnings</h3>
                  {profile?.warnings.length
                    ? profile.warnings.map((w, i) => (
                      <div key={i} className="notice notice-warn mb-2">{w}</div>
                    ))
                    : <p className="muted small">No profile warnings.</p>}
                </>
              )}

              {tab === 'preview' && (
                <>
                  {!preview ? <Loading label="Loading sample…" /> : (
                    <>
                      <div className="notice notice-info mb-3">
                        First {preview.rows.length} rows of the source file. Sample rows are
                        for schema inspection only.
                      </div>
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>{preview.columns.map((c) => <th key={c}>{c}</th>)}</tr>
                          </thead>
                          <tbody>
                            {preview.rows.map((r, i) => (
                              <tr key={i}>{r.map((v, j) => <td key={j} className="num" style={{ fontSize: 12 }}>{String(v)}</td>)}</tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </>
                  )}
                </>
              )}
            </div>
          </div>
        </>
      )}
    </>
  )
}
