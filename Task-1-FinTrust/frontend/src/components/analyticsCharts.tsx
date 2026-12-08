/** Charts for the portfolio analytics dashboard.
 *
 * Every series is fed from `/api/analytics/*`; nothing here computes or invents
 * a statistic. Where a metric is unavailable the caller renders an explicit
 * "not available" state rather than this module drawing an empty axis.
 */
import {
  Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, Pie, PieChart,
  PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { ProbabilityBin, SegmentRow } from '../api'

const NAVY = '#0f2740'
const TEAL = '#0e7c86'
const CORAL = '#c2410c'
const SLATE = '#64748b'
const GRID = '#e3e8ef'
const AMBER = '#b45309'
const MINT = '#15803d'

export const SERIES = [TEAL, CORAL, NAVY, '#7c3aed', MINT]

/** Risk-band colours, shared by every chart that bands a population. */
export const BAND_COLOR: Record<string, string> = {
  Low: MINT,
  Moderate: TEAL,
  Elevated: AMBER,
  High: CORAL,
}

const axis = {
  stroke: SLATE,
  tick: { fill: SLATE, fontSize: 11 },
  tickLine: false,
  axisLine: { stroke: GRID },
} as const

const tooltipStyle = {
  contentStyle: {
    background: '#fff',
    border: `1px solid ${GRID}`,
    borderRadius: 8,
    fontSize: 12,
    boxShadow: '0 6px 20px rgba(15,39,64,.10)',
  },
  labelStyle: { color: NAVY, fontWeight: 600, marginBottom: 2 },
} as const

const pctAxis = (v: number) => `${Math.round(v * 100)}%`

/* ------------------------------------------------------------------ Chart A */
/** Portfolio composition: borrowers per band, with modelled default probability. */
export function PortfolioCompositionChart({ segments }: { segments: SegmentRow[] }) {
  const data = segments.map((s) => ({
    band: s.segment,
    borrowers: s.count,
    avgPD: s.avg_probability ?? 0,
  }))
  return (
    <ResponsiveContainer width="100%" height="100%">
      <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="band" {...axis} />
        <YAxis yAxisId="left" {...axis} tickFormatter={(v: number) => v.toLocaleString()} />
        <YAxis yAxisId="right" orientation="right" domain={[0, 1]} {...axis} tickFormatter={pctAxis} />
        <Tooltip
          {...tooltipStyle}
          formatter={(value: number, name: string) =>
            name === 'Borrowers' ? [value.toLocaleString(), name] : [`${(value * 100).toFixed(1)}%`, name]}
        />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Bar yAxisId="left" dataKey="borrowers" name="Borrowers" radius={[4, 4, 0, 0]} isAnimationActive={false}>
          {data.map((d) => <Cell key={d.band} fill={BAND_COLOR[d.band] ?? SLATE} />)}
        </Bar>
        <Line
          yAxisId="right" type="monotone" dataKey="avgPD" name="Mean predicted PD"
          stroke={NAVY} strokeWidth={2} dot={{ r: 3, fill: NAVY }} isAnimationActive={false}
        />
      </ComposedChart>
    </ResponsiveContainer>
  )
}

/* ------------------------------------------------------------------ Chart B */
/** Actual default rate by risk band, with borrower counts as context. */
export function RiskSegmentChart({ segments }: { segments: SegmentRow[] }) {
  const data = segments.map((s) => ({
    band: s.segment,
    actual: s.actual_default_rate,
    borrowers: s.count,
  }))
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="band" {...axis} />
        <YAxis domain={[0, 1]} {...axis} tickFormatter={pctAxis} />
        <Tooltip
          {...tooltipStyle}
          formatter={(value: number) => [`${(value * 100).toFixed(1)}%`, 'Actual default rate']}
          labelFormatter={(label: string, payload) => {
            const n = payload?.[0]?.payload?.borrowers
            return n !== undefined ? `${label} · ${Number(n).toLocaleString()} borrowers` : label
          }}
        />
        <Bar dataKey="actual" radius={[4, 4, 0, 0]} isAnimationActive={false} name="Actual default rate">
          {data.map((d) => <Cell key={d.band} fill={BAND_COLOR[d.band] ?? SLATE} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/* ------------------------------------------------------------------ Chart C */
/** Actual default / repaid split as a donut. */
export function OutcomeDonut({ split }: { split: Array<{ name: string; value: number; share: number | null }> }) {
  const total = split.reduce((acc, s) => acc + s.value, 0)
  return (
    <div className="donut-wrap">
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Pie
            data={split} dataKey="value" nameKey="name" innerRadius="62%" outerRadius="88%"
            paddingAngle={2} isAnimationActive={false} stroke="#fff" strokeWidth={2}
          >
            <Cell fill={CORAL} />
            <Cell fill={TEAL} />
          </Pie>
          <Tooltip
            {...tooltipStyle}
            formatter={(value: number, name: string) => [
              `${value.toLocaleString()} (${((value / total) * 100).toFixed(1)}%)`, name,
            ]}
          />
        </PieChart>
      </ResponsiveContainer>
      <div className="donut-center" aria-hidden>
        <div className="donut-center-value">{total.toLocaleString()}</div>
        <div className="donut-center-label">records</div>
      </div>
      <ul className="donut-legend">
        {split.map((s, i) => (
          <li key={s.name}>
            <span className="legend-dot" style={{ background: i === 0 ? CORAL : TEAL }} />
            <span className="legend-name">{s.name}</span>
            <span className="legend-value">
              {s.value.toLocaleString()}
              <span className="muted"> · {((s.value / total) * 100).toFixed(1)}%</span>
            </span>
          </li>
        ))}
      </ul>
    </div>
  )
}

/* ------------------------------------------------------------------ Chart D */
/** Default rate across a quartile/ordinal segmentation of one metric. */
export function SegmentBarsChart({
  segments, color = TEAL, valueLabel = 'Actual default rate',
}: { segments: SegmentRow[]; color?: string; valueLabel?: string }) {
  const data = segments.map((s) => ({
    segment: s.segment.replace(' (lowest)', '').replace(' (highest)', ''),
    actual: s.actual_default_rate,
    borrowers: s.count,
    range: s.range,
  }))
  const max = Math.max(...data.map((d) => d.actual ?? 0), 0.01)
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="segment" {...axis} interval={0} tick={{ fill: SLATE, fontSize: 10 }} />
        <YAxis domain={[0, Math.ceil(max * 110) / 100]} {...axis} tickFormatter={pctAxis} />
        <Tooltip
          {...tooltipStyle}
          formatter={(value: number) => [`${(value * 100).toFixed(1)}%`, valueLabel]}
          labelFormatter={(label: string, payload) => {
            const p = payload?.[0]?.payload
            if (!p) return label
            const n = Number(p.borrowers).toLocaleString()
            const r = p.range as [number, number] | null
            const rng = r ? ` · range ${r[0].toLocaleString()}–${r[1].toLocaleString()}` : ''
            return `${label} · ${n} borrowers${rng}`
          }}
        />
        <Bar dataKey="actual" fill={color} radius={[4, 4, 0, 0]} isAnimationActive={false} name={valueLabel} />
      </BarChart>
    </ResponsiveContainer>
  )
}

/* ------------------------------------------------------------------ Chart E */
/** Model comparison across the five requested metrics, from saved evaluation. */
export function ModelMetricsChart({
  models,
}: {
  models: Array<{ label: string; roc: number | null; pr: number | null; precision: number; recall: number; f1: number }>
}) {
  const metrics: Array<{ key: keyof (typeof models)[0]; label: string }> = [
    { key: 'roc', label: 'ROC-AUC' },
    { key: 'pr', label: 'PR-AUC' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'f1', label: 'F1' },
  ]
  const data = metrics.map((m) => {
    const row: Record<string, string | number> = { metric: m.label }
    models.forEach((model) => {
      const v = model[m.key]
      row[model.label] = typeof v === 'number' ? Number(v.toFixed(4)) : 0
    })
    return row
  })
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }} barGap={2}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="metric" {...axis} />
        <YAxis domain={[0, 1]} {...axis} tickFormatter={pctAxis} />
        <Tooltip {...tooltipStyle} formatter={(v: number) => (v ? v.toFixed(4) : '—')} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {models.map((m, i) => (
          <Bar key={m.label} dataKey={m.label} fill={SERIES[i % SERIES.length]} radius={[3, 3, 0, 0]} isAnimationActive={false} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Compact multi-model radar so the metric shape is readable at a glance. */
export function ModelRadar({
  models,
}: {
  models: Array<{ label: string; roc: number | null; pr: number | null; precision: number; recall: number; f1: number }>
}) {
  const metrics: Array<{ key: keyof (typeof models)[0]; label: string }> = [
    { key: 'roc', label: 'ROC-AUC' }, { key: 'pr', label: 'PR-AUC' },
    { key: 'precision', label: 'Precision' }, { key: 'recall', label: 'Recall' }, { key: 'f1', label: 'F1' },
  ]
  const data = metrics.map((m) => {
    const row: Record<string, string | number> = { metric: m.label }
    models.forEach((model) => {
      const v = model[m.key]
      row[model.label] = typeof v === 'number' ? Number(v.toFixed(3)) : 0
    })
    return row
  })
  return (
    <ResponsiveContainer width="100%" height="100%">
      <RadarChart data={data} outerRadius="72%">
        <PolarGrid stroke={GRID} />
        <PolarAngleAxis dataKey="metric" tick={{ fill: SLATE, fontSize: 10.5 }} />
        {/* Tick labels on the radius axis collide with the polygons; the grid rings
            plus the tooltip carry the scale. */}
        <PolarRadiusAxis domain={[0, 1]} tick={false} axisLine={false} />
        <Tooltip {...tooltipStyle} formatter={(v: number) => v.toFixed(3)} />
        {models.map((m, i) => (
          <Radar
            key={m.label} name={m.label} dataKey={m.label} stroke={SERIES[i % SERIES.length]}
            strokeWidth={2} fill="none" dot={{ r: 2, fill: SERIES[i % SERIES.length] }}
            isAnimationActive={false}
          />
        ))}
        <Legend wrapperStyle={{ fontSize: 11 }} />
      </RadarChart>
    </ResponsiveContainer>
  )
}

/* ------------------------------------------------------------------ Chart F */
/** Distribution of model probabilities, optionally split by actual outcome. */
export function ProbabilityDistributionChart({
  bins, hasTarget,
}: { bins: ProbabilityBin[]; hasTarget: boolean }) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={bins} margin={{ top: 8, right: 12, bottom: 4, left: 0 }} barGap={0}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="label" {...axis} tick={{ fill: SLATE, fontSize: 9 }} interval={1} />
        <YAxis {...axis} tickFormatter={(v: number) => v.toLocaleString()} />
        <Tooltip
          {...tooltipStyle}
          labelFormatter={(l: string) => `Predicted PD ${l}`}
          formatter={(value: number, name: string) => [value.toLocaleString(), name]}
        />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {hasTarget && <Bar dataKey="actual_repaid" stackId="o" name="Repaid" fill="#c7d4e2" isAnimationActive={false} />}
        {hasTarget && <Bar dataKey="actual_defaults" stackId="o" name="Defaulted" fill={CORAL} isAnimationActive={false} radius={[3, 3, 0, 0]} />}
        {!hasTarget && <Bar dataKey="count" name="Borrowers" fill={TEAL} isAnimationActive={false} radius={[3, 3, 0, 0]} />}
      </BarChart>
    </ResponsiveContainer>
  )
}

/* ------------------------------------------------------------------ Chart G */
/** Global SHAP importance — values come from the run manifest, never recomputed. */
export function ShapImportanceChart({
  features, values, max = 12,
}: { features: string[]; values: number[]; max?: number }) {
  const data = features.slice(0, max)
    .map((f, i) => ({ feature: f.replace(/_/g, ' '), raw: f, value: values[i] }))
    .reverse()
  const peak = Math.max(...data.map((d) => d.value), 1e-9)
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 34, bottom: 4, left: 4 }}>
        <CartesianGrid stroke={GRID} horizontal={false} />
        <XAxis type="number" {...axis} tickFormatter={(v: number) => v.toFixed(3)} />
        <YAxis type="category" dataKey="feature" width={132} {...axis} tick={{ fill: NAVY, fontSize: 10.5 }} />
        <Tooltip
          {...tooltipStyle}
          formatter={(v: number) => [v.toFixed(4), 'Mean |SHAP|']}
        />
        <Bar dataKey="value" radius={[0, 3, 3, 0]} isAnimationActive={false} name="Mean |SHAP|">
          {data.map((d) => (
            <Cell key={d.raw} fill={d.value >= peak * 0.6 ? CORAL : TEAL} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/* ------------------------------------------------------------------ Chart H */
/** Default rate for never-late vs ever-late borrowers. */
export function DelinquencyChart({ delinquency }: {
  delinquency: {
    share_ever_late: number | null
    share_30_plus: number | null
    share_90_plus: number | null
    mean_worst_status: number | null
    default_rate_never_late: number | null
    default_rate_ever_late: number | null
  }
}) {
  const data = [
    { group: 'Never late', rate: delinquency.default_rate_never_late ?? 0 },
    { group: 'Ever late', rate: delinquency.default_rate_ever_late ?? 0 },
  ]
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="group" {...axis} />
        <YAxis domain={[0, 1]} {...axis} tickFormatter={pctAxis} />
        <Tooltip {...tooltipStyle} formatter={(v: number) => [`${(v * 100).toFixed(1)}%`, 'Actual default rate']} />
        <Bar dataKey="rate" radius={[4, 4, 0, 0]} isAnimationActive={false} name="Actual default rate">
          <Cell fill={TEAL} />
          <Cell fill={CORAL} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/* ---------------------------------------------------------- helper: preview */
/** Predicted-vs-actual calibration-like view across probability deciles. */
export function PredictedVsActualChart({ bins }: { bins: ProbabilityBin[] }) {
  // Drop empty deciles. A bin with no records has no mean probability, and
  // plotting it as 0 drew a line that appeared to fall as observed risk rose.
  const data = bins
    .filter((b) => b.count > 0 && b.mean_probability !== null)
    .map((b, i) => ({
      idx: i,
      bin: b.label,
      predicted: b.mean_probability as number,
      actual: b.actual_defaults !== undefined && b.count
        ? (b.actual_defaults as number) / b.count
        : null,
      count: b.count,
    }))
  return (
    <ResponsiveContainer width="100%" height="100%">
      <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis dataKey="idx" type="number" domain={[0, Math.max(data.length - 1, 1)]}
          {...axis} tick={{ fill: SLATE, fontSize: 9 }}
          tickFormatter={(i: number) => data[i]?.bin ?? ''} />
        <YAxis domain={[0, 1]} {...axis} tickFormatter={pctAxis} />
        <Tooltip
          {...tooltipStyle}
          labelFormatter={(i: number) => `Predicted PD ${data[i]?.bin ?? ''}`}
          formatter={(v: number, n: string) => [`${(v * 100).toFixed(1)}%`, n]}
        />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Line type="monotone" dataKey="predicted" name="Mean predicted PD" stroke={TEAL} strokeWidth={2} dot={{ r: 2.5 }} isAnimationActive={false} />
        <Line type="monotone" dataKey="actual" name="Observed default rate" stroke={CORAL} strokeWidth={2} dot={{ r: 2.5 }} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  )
}
