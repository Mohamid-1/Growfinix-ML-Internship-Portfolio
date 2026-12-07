/** Shared UI primitives: states, notices, formatting helpers. */
import { ReactNode } from 'react'

export function Spinner({ dark }: { dark?: boolean }) {
  return <span className={`spinner ${dark ? 'spinner-dark' : ''}`} aria-hidden />
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="loading-block">
      <Spinner dark /> {label}
    </div>
  )
}

export function ErrorBlock({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="notice notice-danger">
      <WarningIcon />
      <div>
        <strong>Something went wrong.</strong>
        <div className="mt-2 small">{message}</div>
        {onRetry && (
          <button className="btn btn-secondary btn-sm mt-3" onClick={onRetry}>
            Retry
          </button>
        )}
      </div>
    </div>
  )
}

export function EmptyState({
  title, body, action, icon,
}: { title: string; body: string; action?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="empty-state">
      {icon ?? <ChartIcon />}
      <h3>{title}</h3>
      <p>{body}</p>
      {action}
    </div>
  )
}

export function Notice({
  tone = 'info', children,
}: { tone?: 'info' | 'warn' | 'danger' | 'neutral'; children: ReactNode }) {
  const Icon = tone === 'warn' || tone === 'danger' ? WarningIcon : tone === 'info' ? InfoIcon : ShieldIcon
  return (
    <div className={`notice notice-${tone}`}>
      <Icon />
      <div>{children}</div>
    </div>
  )
}

export function SyntheticBanner({ text = 'SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA' }: { text?: string }) {
  return (
    <div className="synthetic-banner" role="status">
      <WarningIcon />
      {text}
    </div>
  )
}

export function HumanReviewNotice() {
  return (
    <Notice tone="warn">
      <strong>Human review required.</strong> FinTrust is an educational decision-support
      prototype. Model estimates must not be used to approve, reject or deny credit
      without review by a qualified human and applicable regulatory assessment.
    </Notice>
  )
}

export function Kpi({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="card kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  )
}

export function PageHead({ title, sub, actions }: { title: string; sub?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="page-head">
      <div>
        <h1>{title}</h1>
        {sub && <div className="page-sub">{sub}</div>}
      </div>
      {actions && <div className="flex gap-2 wrap">{actions}</div>}
    </div>
  )
}

/* ---------- formatting ---------- */

export function pct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${(v * 100).toFixed(digits)}%`
}

export function num(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return v.toFixed(digits)
}

export function int(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return v.toLocaleString()
}

export function riskTone(band: string): string {
  switch (band) {
    case 'Low': return 'badge-green'
    case 'Moderate': return 'badge-teal'
    case 'Elevated': return 'badge-amber'
    default: return 'badge-red'
  }
}

/* ---------- icons (inline SVG, no external assets) ---------- */

export function InfoIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="10" /><path d="M12 16v-4M12 8h.01" />
    </svg>
  )
}

export function WarningIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
      <path d="M12 9v4M12 17h.01" />
    </svg>
  )
}

export function ShieldIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
    </svg>
  )
}

export function ChartIcon() {
  return (
    <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
      <path d="M3 3v18h18" /><path d="M7 15l4-6 4 3 5-7" />
    </svg>
  )
}
