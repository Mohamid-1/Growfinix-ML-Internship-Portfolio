import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { ShapBarChart } from '../components/charts'
import {
  EmptyState, ErrorBlock, Loading, Notice, PageHead, num,
} from '../components/ui'

interface GlobalShap {
  method: string
  n_samples_explained: number
  features: string[]
  mean_abs_shap: number[]
  top_feature: string
  caveat: string
  champion_label: string
}

export default function Explainability() {
  const [shap, setShap] = useState<GlobalShap | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [plots, setPlots] = useState<Record<string, string>>({})

  const load = useCallback(() => {
    setLoading(true); setError(null)
    Promise.all([
      api.shapGlobal(),
      api.models().then((m) => m.plots ?? {}).catch(() => ({})),
    ])
      .then(([g, p]) => { setShap(g); setPlots(p) })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  useEffect(load, [load])

  if (loading) return <Loading label="Computing global SHAP summary…" />
  if (error) {
    return (
      <>
        <PageHead title="Explainability" sub="SHAP global and local explanations for the champion model." />
        {error.includes('409') || error.includes('No trained') || error.includes('Train') ? (
          <div className="card">
            <EmptyState
              title="No trained model available"
              body="SHAP explanations require a fitted model. Run a training job first."
              action={<Link className="btn btn-primary" to="/training">Go to Model Training</Link>}
            />
          </div>
        ) : <ErrorBlock message={error} onRetry={load} />}
      </>
    )
  }

  if (!shap) return null

  const table = shap.features.map((f, i) => ({ feature: f, value: shap.mean_abs_shap[i] }))
  const total = table.reduce((s, r) => s + r.value, 0)

  return (
    <>
      <PageHead
        title="Explainability"
        sub={`Global SHAP analysis of the ${shap.champion_label} champion. Contributions are computed on the exact preprocessing and model used at inference time.`}
        actions={<Link className="btn btn-secondary" to="/risk">Score &amp; explain a record →</Link>}
      />

      <div className="grid gap-3 mb-4">
        <Notice tone="warn">
          <strong>Association, not causation.</strong> SHAP values attribute this model's output
          to features on this data. They do not prove that changing a factor changes a real
          borrower's outcome, and they do not guarantee fairness. See Responsible AI for the
          proxy-variable discussion.
        </Notice>
      </div>

      <div className="card mb-4">
        <div className="card-head">
          <h2>Global feature importance</h2>
          <span className="badge badge-teal">{shap.method} · {shap.n_samples_explained} records</span>
        </div>
        <div className="card-body">
          <div style={{ width: '100%' }}>
            <ShapBarChart features={shap.features} values={shap.mean_abs_shap} />
          </div>
          <p className="chart-caption">
            Mean absolute SHAP value per feature — average magnitude of each feature's
            contribution to the model output across the sampled records.
          </p>
        </div>
      </div>

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Beeswarm summary (test sample)</h2></div>
          <div className="card-body">
            {plots.shap_beeswarm ? (
              <>
                <img
                  src={api.plotUrl(plots.shap_beeswarm)}
                  alt="SHAP beeswarm summary plot for the champion model"
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--line)' }}
                />
                <p className="chart-caption">
                  Each dot is one record. Horizontal position is the SHAP value (impact on
                  model output); colour is the feature value (blue low, red high). Overlapping
                  bands reveal how high and low values push risk in opposite directions.
                </p>
              </>
            ) : <Loading label="No beeswarm plot" />}
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Ranked feature table</h2></div>
          <div className="table-wrap" style={{ maxHeight: 480, overflowY: 'auto' }}>
            <table>
              <thead>
                <tr><th>#</th><th>Feature</th><th className="num">Mean |SHAP|</th><th className="num">Share</th></tr>
              </thead>
              <tbody>
                {table.map((r, i) => (
                  <tr key={r.feature}>
                    <td className="muted">{i + 1}</td>
                    <td className="mono" style={{ fontSize: 12, fontWeight: i === 0 ? 650 : 400 }}>{r.feature}</td>
                    <td className="num">{num(r.value, 4)}</td>
                    <td className="num">{total ? `${((r.value / total) * 100).toFixed(1)}%` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-head"><h2>How to read these explanations</h2></div>
        <div className="card-body">
          <ul className="small" style={{ color: 'var(--navy-soft)', paddingLeft: 18, lineHeight: 2 }}>
            <li><strong>Global vs local.</strong> Global plots summarise typical contributions; individual scores require the local waterfall on the Risk Assessment page.</li>
            <li><strong>Log-odds space.</strong> Tree and linear SHAP values describe additive contributions in the model's output scale — probabilities can move non-linearly.</li>
            <li><strong>Correlated features.</strong> Credit limit, income and balance are correlated; SHAP can split importance between them, so treat magnitudes as contextual.</li>
            <li><strong>Not policy.</strong> A feature appearing important does not mean it should drive lending decisions — legal, ethical and business review remain essential.</li>
            <li><strong>Data dependence.</strong> These values reflect the dataset used for training. A different population can produce different explanations.</li>
          </ul>
        </div>
      </div>
    </>
  )
}
