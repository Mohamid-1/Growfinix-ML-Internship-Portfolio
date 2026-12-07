import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, CurvesPayload, ModelsResponse, Metrics } from '../api'
import { ComparisonChart, PrChart, RocChart } from '../components/charts'
import {
  EmptyState, ErrorBlock, Loading, Notice, PageHead, num, pct,
} from '../components/ui'

export default function ModelComparison() {
  const [data, setData] = useState<ModelsResponse | null>(null)
  const [curves, setCurves] = useState<CurvesPayload | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  const load = useCallback(() => {
    setLoading(true); setError(null)
    Promise.all([api.models(), api.metrics().catch(() => null)])
      .then(([m, metricResp]) => {
        setData(m)
        if (metricResp) {
          const c = (metricResp as { curves?: CurvesPayload }).curves
          if (c) setCurves(c)
        }
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  useEffect(load, [load])

  if (loading) return <Loading label="Loading model comparison…" />
  if (error) return <ErrorBlock message={error} onRetry={load} />

  if (!data?.available) {
    return (
      <>
        <PageHead title="Model Comparison" sub="Compare trained classifiers using actual evaluation metrics." />
        <div className="card">
          <EmptyState
            title="No trained models"
            body={data?.message ?? 'Run a training job to populate this comparison.'}
            action={<Link className="btn btn-primary" to="/training">Go to Model Training</Link>}
          />
        </div>
      </>
    )
  }

  const models = data.models
  const champion = models.find((m) => m.is_champion)

  // ROC / PR curves are reconstructed from the stored per-model curve arrays for
  // the champion; other models' curves come from the manifest metrics payload.
  const rocModels: Record<string, { fpr: number[]; tpr: number[] }> = {}
  const prModels: Record<string, { precision: number[]; recall: number[] }> = {}
  if (curves) {
    // Per-model curves are stored in the run manifest under model_curves.
    const perModel = (curves as unknown as {
      model_curves?: Record<string, {
        roc: { fpr: number[]; tpr: number[] }
        pr: { precision: number[]; recall: number[] }
      }>
    }).model_curves
    if (perModel) {
      Object.entries(perModel).forEach(([label, c]) => {
        rocModels[label] = { fpr: c.roc.fpr, tpr: c.roc.tpr }
        prModels[label] = { precision: c.pr.precision, recall: c.pr.recall }
      })
    }
    if (Object.keys(rocModels).length === 0) {
      rocModels[champion?.label ?? 'Champion'] = { fpr: curves.roc.fpr, tpr: curves.roc.tpr }
      prModels[champion?.label ?? 'Champion'] = { precision: curves.pr.precision, recall: curves.pr.recall }
    }
  }

  const th = (m?: Metrics) => m ?? null

  return (
    <>
      <PageHead
        title="Model Comparison"
        sub={`Run ${data.run_id} · evaluated once on the held-out test set. Selection used validation data only.`}
        actions={<span className="badge badge-teal">Champion: {data.champion_label}</span>}
      />

      <div className="grid gap-3 mb-4">
        <Notice tone="info">
          <strong>Why PR-AUC and default recall lead.</strong> With ~20% default rates,
          accuracy hides failure on the minority class. PR-AUC (average precision)
          summarises precision/recall across thresholds; default recall shows how many
          actual defaults the model flags. Selection rule: highest validation PR-AUC,
          tie-broken within 0.005 by ROC-AUC.
        </Notice>
        {data.shap?.error && (
          <Notice tone="warn"><strong>SHAP unavailable:</strong> {data.shap.error}</Notice>
        )}
      </div>

      <div className="card mb-4">
        <div className="card-head"><h2>Metrics table</h2><span className="badge badge-slate">Test set · threshold 0.50</span></div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">PR-AUC</th>
                <th className="num">ROC-AUC</th>
                <th className="num">Precision</th>
                <th className="num">Recall</th>
                <th className="num">F1</th>
                <th className="num">Specificity</th>
                <th className="num">Brier</th>
                <th className="num">Gap (PR-AUC train−val)</th>
                <th>Imbalance handling</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const t = th(m.test_metrics)
                return (
                  <tr key={m.name} className={m.is_champion ? 'row-highlight' : ''}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{m.label}</div>
                      {m.is_champion && <span className="badge badge-teal mt-2">Champion</span>}
                    </td>
                    <td className="num">{num(t?.pr_auc, 4)}</td>
                    <td className="num">{num(t?.roc_auc, 4)}</td>
                    <td className="num">{num(t?.precision, 3)}</td>
                    <td className="num">{num(t?.recall, 3)}</td>
                    <td className="num">{num(t?.f1, 3)}</td>
                    <td className="num">{num(t?.specificity, 3)}</td>
                    <td className="num">{num(t?.brier_score, 4)}</td>
                    <td className="num">{num(m.generalization_gap_pr_auc, 3)}</td>
                    <td className="tiny mono">{m.imbalance_handling}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Test PR-AUC vs ROC-AUC</h2></div>
          <div className="card-body">
            <div className="chart-box">
              <ComparisonChart
                models={models.map((m) => ({
                  label: m.label,
                  pr: m.test_metrics?.pr_auc ?? 0,
                  roc: m.test_metrics?.roc_auc ?? 0,
                  recall: m.test_metrics?.recall ?? 0,
                  precision: m.test_metrics?.precision ?? 0,
                }))}
              />
            </div>
            <p className="chart-caption">Metrics computed from actual test-set predictions.</p>
          </div>
        </div>
        <div className="card">
          <div className="card-head"><h2>ROC curves (all models)</h2></div>
          <div className="card-body">
            <div className="chart-box">
              {Object.keys(rocModels).length ? <RocChart models={rocModels} /> : <Loading label="No curve data" />}
            </div>
            <p className="chart-caption">True positive rate vs false positive rate on the test split.</p>
          </div>
        </div>
      </div>

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Precision–recall curves (all models)</h2></div>
          <div className="card-body">
            <div className="chart-box">
              {Object.keys(prModels).length ? <PrChart models={prModels} /> : <Loading label="No curve data" />}
            </div>
            <p className="chart-caption">Precision vs recall for the default class across thresholds.</p>
          </div>
        </div>
        <div className="card">
          <div className="card-head"><h2>Selection rationale</h2></div>
          <div className="card-body">
            <p className="small" style={{ color: 'var(--navy-soft)' }}>{data.selection_rationale}</p>
            <hr className="divider" />
            <div className="small">
              <div className="flex justify-between mb-2"><span className="muted">Champion</span><span style={{ fontWeight: 600 }}>{data.champion_label}</span></div>
              <div className="flex justify-between mb-2"><span className="muted">Test PR-AUC</span><span className="mono">{num(champion?.test_metrics?.pr_auc, 4)}</span></div>
              <div className="flex justify-between mb-2"><span className="muted">Test ROC-AUC</span><span className="mono">{num(champion?.test_metrics?.roc_auc, 4)}</span></div>
              <div className="flex justify-between mb-2"><span className="muted">Default recall @0.50</span><span className="mono">{pct(champion?.test_metrics?.recall)}</span></div>
              <div className="flex justify-between mb-2"><span className="muted">Precision</span><span className="mono">{num(champion?.test_metrics?.precision, 3)}</span></div>
              <div className="flex justify-between"><span className="muted">Duration</span><span className="mono">{data.duration_seconds ?? '—'}s</span></div>
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-head"><h2>Overfitting diagnostics</h2></div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">Train PR-AUC</th>
                <th className="num">Validation PR-AUC</th>
                <th className="num">Test PR-AUC</th>
                <th className="num">Gap (train − val)</th>
                <th>Reading</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.name}>
                  <td style={{ fontWeight: 550 }}>{m.label}</td>
                  <td className="num">{num(m.train_metrics?.pr_auc, 4)}</td>
                  <td className="num">{num(m.validation_metrics.pr_auc, 4)}</td>
                  <td className="num">{num(m.test_metrics?.pr_auc, 4)}</td>
                  <td className="num">{num(m.generalization_gap_pr_auc, 3)}</td>
                  <td className="small muted">
                    {m.generalization_gap_pr_auc > 0.15
                      ? 'Noticeable gap — model complexity may be memorising training data.'
                      : 'Gap within an acceptable range for this dataset size.'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="card-body" style={{ paddingTop: 12 }}>
          <p className="chart-caption">
            A large train−validation gap can indicate over-regularisation is absent or the
            model is memorising noise. Tuned tree depth and leaf-size constraints limit this.
          </p>
        </div>
      </div>
    </>
  )
}
