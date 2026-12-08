/** KPI card for the portfolio dashboard.
 *
 * A metric the backend reports as unavailable renders as an explicit
 * "not available" tile with the reason — never as a zero, which would read as a
 * real measurement.
 */
import { ReactNode } from 'react'
import { AnalyticsKpi } from '../api'

const ICONS: Record<string, ReactNode> = {
  total_records: <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM23 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75" />,
  default_rate: <><path d="M3 3v18h18" /><path d="M19 9l-5 5-3-3-4 4" /></>,
  non_default_rate: <><path d="M3 3v18h18" /><path d="M19 15l-5-5-3 3-4-4" /></>,
  avg_dti: <><circle cx="12" cy="12" r="9" /><path d="M9 15V9M12 15V7M15 15v-4" /></>,
  avg_utilization: <><path d="M12 2a10 10 0 1 0 10 10" /><path d="M12 12l4-4" /><path d="M22 6V2h-4" /></>,
  avg_outstanding_balance: <><rect x="2" y="6" width="20" height="13" rx="2" /><path d="M2 11h20" /><path d="M6 15h4" /></>,
}

const ACCENT: Record<string, string> = {
  total_records: 'kpi-accent-teal',
  default_rate: 'kpi-accent-red',
  non_default_rate: 'kpi-accent-green',
  avg_dti: 'kpi-accent-violet',
  avg_utilization: 'kpi-accent-amber',
  avg_outstanding_balance: 'kpi-accent-navy',
}

function formatValue(kpi: AnalyticsKpi): string {
  if (kpi.value === null || kpi.value === undefined) return '—'
  switch (kpi.format) {
    case 'pct':
      return `${(kpi.value * 100).toFixed(1)}%`
    case 'currency':
      return kpi.value.toLocaleString(undefined, { maximumFractionDigits: 0 })
    default:
      return kpi.value.toLocaleString()
  }
}

export function KpiCard({ kpi }: { kpi: AnalyticsKpi }) {
  const accent = ACCENT[kpi.key] ?? 'kpi-accent-teal'
  const unavailable = !kpi.available || kpi.value === null
  return (
    <article className={`kpi-card ${accent} ${unavailable ? 'kpi-unavailable' : ''}`}>
      <div className="kpi-card-top">
        <span className="kpi-icon" aria-hidden>
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
            strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            {ICONS[kpi.key] ?? ICONS.total_records}
          </svg>
        </span>
        <span className="kpi-card-label">{kpi.label}</span>
      </div>
      <div className="kpi-card-value">
        {unavailable ? <span className="kpi-na">Not available</span> : formatValue(kpi)}
      </div>
      <div className="kpi-card-sub">{kpi.sub}</div>
      <span className="kpi-spark" aria-hidden />
    </article>
  )
}
