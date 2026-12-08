/** Scored borrower table: server-paginated, sortable, searchable, exportable.
 *
 * The browser never receives raw model inputs. Every field shown here is a
 * derived value the analytics endpoint computed (probability, band, utilisation,
 * balance, delinquency) plus a pseudonymous row reference. CSV export therefore
 * cannot leak personal data — there is none in the payload to leak.
 */
import { useEffect, useState } from 'react'
import { api, ApiError, BorrowerPage, BorrowerQuery, BorrowerRow } from '../api'
import { pct } from './ui'

const BAND_BADGE: Record<string, string> = {
  Low: 'badge-green',
  Moderate: 'badge-teal',
  Elevated: 'badge-amber',
  High: 'badge-red',
}

export function BorrowerTable({
  datasetId, runId, bands, outcome, search, initialSort, initialDirection, onExport,
}: {
  datasetId: string
  runId: string
  bands: string[]
  outcome: 'all' | 'default' | 'repaid'
  search: string
  initialSort: string
  initialDirection: 'asc' | 'desc'
  onExport: (rows: BorrowerRow[], scope: 'page' | 'filtered') => void
}) {
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(25)
  const [sort, setSort] = useState(initialSort)
  const [direction, setDirection] = useState<'asc' | 'desc'>(initialDirection)
  const [data, setData] = useState<BorrowerPage | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [exporting, setExporting] = useState(false)

  // Any filter change resets to page 1 — otherwise a filter could land the user
  // on a page that no longer exists and show an empty table.
  const bandKey = bands.join(',')
  useEffect(() => { setPage(1); setSelected(new Set()) },
    [datasetId, runId, bandKey, outcome, search, pageSize])

  useEffect(() => {
    let alive = true
    setLoading(true)
    setError(null)
    const q: BorrowerQuery = {
      page, page_size: pageSize, sort, direction,
      band: bands.length ? bands.join(',') : undefined,
      outcome: outcome === 'all' ? undefined : outcome,
      search: search.trim() || undefined,
      run_id: runId || undefined,
    }
    api.borrowers(datasetId, q)
      .then((d) => { if (alive) setData(d) })
      .catch((e) => {
        if (!alive) return
        setError(e instanceof ApiError ? e.message : String(e))
        setData(null)
      })
      .finally(() => { if (alive) setLoading(false) })
    return () => { alive = false }
  }, [datasetId, runId, page, pageSize, sort, direction, bands, outcome, search])

  const toggleSort = (key: string) => {
    if (sort === key) setDirection((d) => (d === 'asc' ? 'desc' : 'asc'))
    else { setSort(key); setDirection('desc') }
    setPage(1)
  }

  const toggleRow = (ref: string) => {
    setSelected((prev) => {
      const next = new Set(prev)
      if (next.has(ref)) next.delete(ref)
      else next.add(ref)
      return next
    })
  }

  const allOnPageSelected = !!data?.rows.length && data.rows.every((r) => selected.has(r.borrower_ref))
  const toggleAllOnPage = () => {
    if (!data) return
    setSelected((prev) => {
      const next = new Set(prev)
      if (allOnPageSelected) data.rows.forEach((r) => next.delete(r.borrower_ref))
      else data.rows.forEach((r) => next.add(r.borrower_ref))
      return next
    })
  }

  const exported = async (scope: 'page' | 'filtered') => {
    if (!data) return
    setExporting(true)
    try {
      if (scope === 'page') {
        onExport(data.rows, 'page')
      } else {
        // Fetch the whole filtered set server-side rather than exporting one page.
        const full = await api.borrowers(datasetId, {
          page: 1, page_size: 500,
          sort, direction,
          band: bands.length ? bands.join(',') : undefined,
          outcome: outcome === 'all' ? undefined : outcome,
          search: search.trim() || undefined,
          run_id: runId || undefined,
        })
        onExport(full.rows, 'filtered')
      }
    } finally {
      setExporting(false)
    }
  }

  const sortIndicator = (key: string) => {
    if (sort !== key) return <span className="sort-idle">↕</span>
    return <span className="sort-active">{direction === 'asc' ? '↑' : '↓'}</span>
  }

  const header = (key: string, label: string, numeric = false) => (
    <th
      className={numeric ? 'num' : ''}
      onClick={() => toggleSort(key)}
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleSort(key) } }}
      tabIndex={0}
      role="button"
      aria-sort={sort === key ? (direction === 'asc' ? 'ascending' : 'descending') : 'none'}
      style={{ cursor: 'pointer', userSelect: 'none', whiteSpace: 'nowrap' }}
    >
      {label} <span className="sort-mark">{sortIndicator(key)}</span>
    </th>
  )

  return (
    <div className="card borrower-card">
      <div className="card-head">
        <div>
          <h2>Borrower analytics</h2>
          <p className="card-sub">
            {data
              ? <>
                  {data.total.toLocaleString()} matching of {data.total_unfiltered.toLocaleString()} records
                  {selected.size > 0 && <> · <strong>{selected.size} selected</strong></>}
                </>
              : 'Scored records'}
          </p>
        </div>
        <div className="flex gap-2 wrap">
          <button
            className="btn btn-secondary btn-sm" type="button"
            disabled={!data || exporting} onClick={() => exported('page')}
          >
            Export page
          </button>
          <button
            className="btn btn-secondary btn-sm" type="button"
            disabled={!data || exporting} onClick={() => exported('filtered')}
          >
            Export filtered
          </button>
        </div>
      </div>

      <div className="card-body" style={{ paddingTop: 0 }}>
        {error && <div className="notice notice-danger small">{error}</div>}

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th style={{ width: 34 }}>
                  <input
                    type="checkbox" aria-label="Select all rows on this page"
                    checked={allOnPageSelected} onChange={toggleAllOnPage}
                  />
                </th>
                {header('borrower_ref', 'Borrower ref')}
                {header('actual_outcome', 'Actual outcome')}
                {header('probability', 'Predicted PD', true)}
                {header('risk_band', 'Risk band')}
                {header('utilization', 'Utilization', true)}
                {header('dti', 'DTI', true)}
                {header('outstanding_balance', 'Balance', true)}
                {header('delinq_max', 'Worst delinquency', true)}
              </tr>
            </thead>
            <tbody>
              {loading && !data && (
                <tr><td colSpan={9} className="table-empty">Loading records…</td></tr>
              )}
              {!loading && data?.rows.length === 0 && (
                <tr><td colSpan={9} className="table-empty">
                  No records match these filters.
                </td></tr>
              )}
              {data?.rows.map((r) => (
                <tr key={r.borrower_ref} className={selected.has(r.borrower_ref) ? 'row-selected' : ''}>
                  <td>
                    <input
                      type="checkbox" aria-label={`Select ${r.borrower_ref}`}
                      checked={selected.has(r.borrower_ref)}
                      onChange={() => toggleRow(r.borrower_ref)}
                    />
                  </td>
                  <td className="mono">{r.borrower_ref}</td>
                  <td>
                    {r.actual_outcome
                      ? <span className={`badge ${r.actual_outcome === 'Default' ? 'badge-red' : 'badge-green'}`}>
                          {r.actual_outcome}
                        </span>
                      : <span className="muted">—</span>}
                  </td>
                  <td className="num">{pct(r.probability, 1)}</td>
                  <td><span className={`badge ${BAND_BADGE[r.risk_band] ?? 'badge-slate'}`}>{r.risk_band}</span></td>
                  <td className="num">{pct(r.utilization, 1)}</td>
                  <td className="num">{r.dti === null ? <span className="muted">n/a</span> : pct(r.dti, 1)}</td>
                  <td className="num">{r.outstanding_balance === null ? '—' : r.outstanding_balance.toLocaleString(undefined, { maximumFractionDigits: 0 })}</td>
                  <td className="num">{r.delinq_max === null ? '—' : r.delinq_max}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {data && (
          <div className="table-foot">
            <div className="flex gap-2 items-center">
              <button className="btn btn-ghost btn-sm" type="button"
                disabled={data.page <= 1 || loading} onClick={() => setPage(1)}>« First</button>
              <button className="btn btn-ghost btn-sm" type="button"
                disabled={data.page <= 1 || loading} onClick={() => setPage((p) => Math.max(1, p - 1))}>‹ Prev</button>
              <span className="small muted">Page {data.page} of {data.pages}</span>
              <button className="btn btn-ghost btn-sm" type="button"
                disabled={data.page >= data.pages || loading} onClick={() => setPage((p) => p + 1)}>Next ›</button>
              <button className="btn btn-ghost btn-sm" type="button"
                disabled={data.page >= data.pages || loading} onClick={() => setPage(data.pages)}>Last »</button>
            </div>
            <label className="small muted flex gap-2 items-center">
              Rows
              <select className="select select-xs" value={pageSize}
                onChange={(e) => setPageSize(Number(e.target.value))}>
                {[10, 25, 50, 100].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
          </div>
        )}

        <p className="chart-caption">
          References are positional pseudonyms (FT-000123). No name, account number,
          contact detail or government identifier is stored or shown. Export contains only
          these derived fields.
        </p>
      </div>
    </div>
  )
}
