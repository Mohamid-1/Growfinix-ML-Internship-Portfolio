/** Chart components built on recharts, styled to the FinTrust palette. */
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, LineChart,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'

const NAVY = '#0f2740'
const TEAL = '#0e7c86'
const CORAL = '#c2410c'
const SLATE = '#64748b'
const GRID = '#e3e8ef'
const PALETTE = ['#0e7c86', '#c2410c', '#0f2740', '#7c3aed', '#15803d']

const axis = {
  stroke: SLATE,
  tick: { fill: SLATE, fontSize: 11 },
  tickLine: false,
  axisLine: { stroke: GRID },
} as const

const tooltipStyle = {
  contentStyle: {
    background: '#fff', border: `1px solid ${GRID}`, borderRadius: 8,
    fontSize: 12, boxShadow: '0 4px 12px rgba(15,39,64,.08)',
  },
  labelStyle: { color: NAVY, fontWeight: 600 },
} as const

export function RocChart({ models }: { models: Record<string, { fpr: number[]; tpr: number[] }> }) {
  const names = Object.keys(models)
  const data = models[names[0]]?.fpr.map((_, i) => {
    const row: Record<string, number | null> = {}
    names.forEach((n) => {
      const m = models[n]
      row[`${n}`] = m.tpr[i] ?? null
      row[`${n}_x`] = m.fpr[i] ?? null
    })
    return row
  }) ?? []
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis type="number" dataKey={`${names[0]}_x`} domain={[0, 1]} {...axis} name="FPR"
          tickFormatter={(v: number) => v.toFixed(1)} />
        <YAxis type="number" domain={[0, 1]} {...axis} name="TPR" tickFormatter={(v: number) => v.toFixed(1)} />
        <Tooltip {...tooltipStyle} />
        <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={SLATE} strokeDasharray="4 4" />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {names.map((n, i) => (
          <Line key={n} dataKey={n} stroke={PALETTE[i % PALETTE.length]} strokeWidth={2}
            dot={false} name={n} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}

export function PrChart({ models }: { models: Record<string, { precision: number[]; recall: number[] }> }) {
  const names = Object.keys(models)
  const data = models[names[0]]?.recall.map((_, i) => {
    const row: Record<string, number | null> = {}
    names.forEach((n) => {
      const m = models[n]
      row[`${n}`] = m.precision[i] ?? null
      row[`${n}_x`] = m.recall[i] ?? null
    })
    return row
  }) ?? []
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis type="number" dataKey={`${names[0]}_x`} domain={[0, 1]} {...axis} name="Recall"
          tickFormatter={(v: number) => v.toFixed(1)} />
        <YAxis type="number" domain={[0, 1]} {...axis} name="Precision" tickFormatter={(v: number) => v.toFixed(1)} />
        <Tooltip {...tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {names.map((n, i) => (
          <Line key={n} dataKey={n} stroke={PALETTE[i % PALETTE.length]} strokeWidth={2}
            dot={false} name={n} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}

export function CalibrationChart({ bins }: { bins: Array<{ mean_predicted: number; observed_rate: number; count: number }> }) {
  const data = [
    { x: 0, y: 0 },
    ...bins.map((b) => ({ x: b.mean_predicted, y: b.observed_rate, count: b.count })),
    { x: 1, y: 1 },
  ]
  return (
    <ResponsiveContainer width="100%" height="100%">
      <ComposedChart data={data} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis type="number" dataKey="x" domain={[0, 1]} {...axis} />
        <YAxis type="number" domain={[0, 1]} {...axis} />
        <Tooltip {...tooltipStyle} />
        <Line dataKey="y" stroke={TEAL} strokeWidth={2} dot={{ r: 3, fill: TEAL }} name="Model" isAnimationActive={false} />
        <Line data={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} dataKey="y" stroke={SLATE} strokeDasharray="4 4" dot={false} name="Perfect calibration" isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  )
}

export function ThresholdChart({ points }: { points: Array<{ threshold: number; precision: number; recall: number }> }) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={points} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis dataKey="threshold" {...axis} tickFormatter={(v) => v.toFixed(2)} />
        <YAxis domain={[0, 1]} {...axis} />
        <Tooltip {...tooltipStyle} labelFormatter={(v) => `Threshold ${Number(v).toFixed(2)}`} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Line dataKey="precision" stroke={TEAL} strokeWidth={2} dot={false} name="Precision" isAnimationActive={false} />
        <Line dataKey="recall" stroke={CORAL} strokeWidth={2} dot={false} name="Recall" isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}

export function CostChart({ points }: { points: Array<{ threshold: number; cost: number }> }) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={points} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis dataKey="threshold" {...axis} tickFormatter={(v) => v.toFixed(2)} />
        <YAxis {...axis} />
        <Tooltip {...tooltipStyle} labelFormatter={(v) => `Threshold ${Number(v).toFixed(2)}`} />
        <Area dataKey="cost" stroke={CORAL} fill="#fbe9e0" strokeWidth={2} name="Illustrative cost" isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  )
}

export function ProbDistChart({ dist }: { dist: { bin_edges: number[]; positive_counts: number[]; negative_counts: number[] } }) {
  const data = dist.positive_counts.map((p, i) => ({
    bin: `${(dist.bin_edges[i] * 100).toFixed(0)}–${(dist.bin_edges[i + 1] * 100).toFixed(0)}%`,
    'Actual default': p,
    'Actual repaid': dist.negative_counts[i],
  }))
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 10, right: 16, bottom: 10, left: 0 }} barGap={0}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="bin" {...axis} interval={1} />
        <YAxis {...axis} />
        <Tooltip {...tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        <Bar dataKey="Actual repaid" fill="#c7d4e2" isAnimationActive={false} />
        <Bar dataKey="Actual default" fill={TEAL} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  )
}

export function ComparisonChart({ models }: {
  models: Array<{ label: string; pr: number; roc: number; recall: number; precision: number }>
}) {
  const data = [
    { metric: 'PR-AUC', ...Object.fromEntries(models.map((m) => [m.label, m.pr])) },
    { metric: 'ROC-AUC', ...Object.fromEntries(models.map((m) => [m.label, m.roc])) },
    { metric: 'Recall', ...Object.fromEntries(models.map((m) => [m.label, m.recall])) },
    { metric: 'Precision', ...Object.fromEntries(models.map((m) => [m.label, m.precision])) },
  ]
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="metric" {...axis} />
        <YAxis domain={[0, 1]} {...axis} />
        <Tooltip {...tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: 11 }} />
        {models.map((m, i) => (
          <Bar key={m.label} dataKey={m.label} fill={PALETTE[i % PALETTE.length]} isAnimationActive={false} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  )
}

export function OptunaHistory({ history }: { history: Array<{ trial: number; value: number | null }> }) {
  const data = history.filter((h) => h.value !== null).map((h) => ({ trial: h.trial + 1, value: h.value }))
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
        <CartesianGrid stroke={GRID} />
        <XAxis dataKey="trial" {...axis} />
        <YAxis {...axis} domain={['auto', 'auto']} />
        <Tooltip {...tooltipStyle} />
        <Line dataKey="value" stroke={TEAL} strokeWidth={2} dot={{ r: 3 }} name="CV PR-AUC" isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}

export function ShapBarChart({ features, values }: { features: string[]; values: number[] }) {
  const data = features.slice(0, 15).map((f, i) => ({ feature: f, value: values[i] })).reverse()
  return (
    <ResponsiveContainer width="100%" height={Math.max(280, data.length * 24)}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 30, bottom: 4, left: 10 }}>
        <CartesianGrid stroke={GRID} horizontal={false} />
        <XAxis type="number" {...axis} />
        <YAxis type="category" dataKey="feature" width={170} {...axis} tick={{ fill: NAVY, fontSize: 11 }} />
        <Tooltip {...tooltipStyle} />
        <Bar dataKey="value" fill={TEAL} isAnimationActive={false} name="Mean |SHAP|" />
      </BarChart>
    </ResponsiveContainer>
  )
}

export function ShapWaterfall({ contributions }: {
  contributions: Array<{ feature: string; value: number; shap: number }>
}) {
  const data = contributions.slice(0, 12).map((c) => ({
    feature: c.feature,
    shap: c.shap,
    impact: c.shap >= 0 ? 'Increases risk' : 'Decreases risk',
  }))
  return (
    <ResponsiveContainer width="100%" height={Math.max(300, data.length * 30)}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 30, bottom: 4, left: 10 }}>
        <CartesianGrid stroke={GRID} horizontal={false} />
        <XAxis type="number" {...axis} />
        <YAxis type="category" dataKey="feature" width={170} {...axis} tick={{ fill: NAVY, fontSize: 11 }} />
        <Tooltip {...tooltipStyle} />
        <ReferenceLine x={0} stroke={SLATE} />
        <Bar dataKey="shap" isAnimationActive={false} name="SHAP contribution">
          {data.map((d, i) => (
            <Cell key={i} fill={d.shap >= 0 ? CORAL : TEAL} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}
