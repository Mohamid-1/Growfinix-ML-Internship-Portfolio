import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, DatasetRecord, HealthResponse, ModelsResponse } from '../api'
import {
  EmptyState, ErrorBlock, Kpi, Loading, Notice, PageHead, SyntheticBanner, int, num, pct,
} from '../components/ui'

export default function Overview() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [datasets, setDatasets] = useState<DatasetRecord[]>([])
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  const load = useCallback(() => {
    setLoading(true)
    setError(null)
    Promise.all([api.health(), api.models(), api.listDatasets()])
      .then(([h, m, d]) => { setHealth(h); setModels(m); setDatasets(d) })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  useEffect(load, [load])

  if (loading) return <Loading label="Loading workspace state…" />
  if (error) return <ErrorBlock message={error} onRetry={load} />

  // The banner must describe the data behind the ACTIVE champion run, not just
  // whatever else happens to be registered. Saying "includes synthetic data"
  // while the champion was trained on real historical records is misleading.
  const activeSynthetic = models?.is_synthetic === true
  const activeOrigin = models?.dataset_origin ?? 'unknown'
  const activeDatasetName = models?.dataset_name ?? ''
  const champion = models?.models.find((m) => m.is_champion)
  const testMetrics = champion?.test_metrics

  return (
    <>
      <PageHead
        title="Credit Risk & Loan Default Prediction"
        sub="An end-to-end, reproducible machine-learning system for estimating borrower default probability, comparing models honestly, and explaining individual predictions with SHAP — built for transparent, human-reviewed lending analysis."
        actions={
          <>
            <Link className="btn btn-secondary" to="/dataset">Dataset Studio</Link>
            <Link className="btn btn-primary" to="/training">
              {models?.available ? 'Train again' : 'Start training'}
            </Link>
          </>
        }
      />

      <div className="grid gap-4" style={{ marginBottom: 20 }}>
        <Notice tone="warn">
          <strong>Educational prototype — not a credit decision system.</strong> FinTrust
          estimates default risk for portfolio demonstration and research. It is not a
          credit bureau, lender or validated underwriting model, and it must not be used
          to approve, reject or deny any person's credit without qualified human review
          and jurisdiction-specific legal assessment.
        </Notice>
        {activeSynthetic && (
          <SyntheticBanner text="The active champion model was trained on SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA" />
        )}
        {!activeSynthetic && activeOrigin === 'historical_public' && (
          <Notice tone="info">
            <strong>Active model trained on a real public dataset.</strong> The champion
            run was fitted on <strong>{activeDatasetName || 'a real public dataset'}</strong>{' '}
            (credit-card repayment, Taiwan 2005) — not loan-origination or bureau data,
            and not a sample of current borrowers. Performance does not transfer to
            loan-default prediction.
          </Notice>
        )}
      </div>

      <div className="grid grid-4 mb-4">
        <Kpi
          label="API status"
          value={<span style={{ fontSize: 19 }}>{health?.status === 'ok' ? 'Operational' : 'Unavailable'}</span>}
          sub={`Version ${health?.version ?? '—'}`}
        />
        <Kpi
          label="Datasets registered"
          value={int(datasets.length)}
          sub={datasets[0] ? `Latest: ${datasets[0].name}` : 'None yet'}
        />
        <Kpi
          label="Champion model"
          value={<span style={{ fontSize: 19 }}>{models?.champion_label ?? 'Not trained'}</span>}
          sub={models?.run_id ? `Run ${models.run_id}` : 'Run a training job to populate'}
        />
        <Kpi
          label={testMetrics ? 'Test PR-AUC' : 'PR-AUC'}
          value={testMetrics ? num(testMetrics.pr_auc, 3) : '—'}
          sub={testMetrics
            ? `ROC-AUC ${num(testMetrics.roc_auc, 3)} · recall ${pct(testMetrics.recall)}`
            : 'Metrics are computed from real test predictions'}
        />
      </div>

      {models?.available && champion ? (
        <div className="grid grid-2 mb-4">
          <div className="card">
            <div className="card-head">
              <h2>Latest training run</h2>
              <span className="badge badge-teal">Completed</span>
            </div>
            <div className="card-body">
              <table>
                <tbody>
                  <tr><td className="muted">Run ID</td><td className="mono">{models.run_id}</td></tr>
                  <tr><td className="muted">Champion</td><td>{models.champion_label}</td></tr>
                  <tr><td className="muted">Test PR-AUC</td><td className="num">{num(testMetrics?.pr_auc, 4)}</td></tr>
                  <tr><td className="muted">Test ROC-AUC</td><td className="num">{num(testMetrics?.roc_auc, 4)}</td></tr>
                  <tr><td className="muted">Default recall @ 0.50</td><td className="num">{pct(testMetrics?.recall)}</td></tr>
                  <tr><td className="muted">Brier score (test)</td><td className="num">{num(testMetrics?.brier_score, 4)}</td></tr>
                  <tr><td className="muted">SHAP explainer</td><td>{models.shap?.method ?? '—'}</td></tr>
                </tbody>
              </table>
              <div className="mt-4 flex gap-2 wrap">
                <Link className="btn btn-secondary btn-sm" to="/comparison">Model comparison</Link>
                <Link className="btn btn-secondary btn-sm" to="/explainability">Explainability</Link>
                <Link className="btn btn-secondary btn-sm" to="/threshold">Threshold analysis</Link>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-head"><h2>Selection rationale</h2></div>
            <div className="card-body">
              <p className="small" style={{ color: 'var(--navy-soft)' }}>{models.selection_rationale}</p>
              <hr className="divider" />
              <h3 className="mb-2">Data split</h3>
              {models.split ? (
                <table>
                  <thead>
                    <tr><th>Split</th><th className="num">Rows</th><th className="num">Defaults</th><th className="num">Default rate</th></tr>
                  </thead>
                  <tbody>
                    {(['train', 'validation', 'test'] as const).map((k) => (
                      <tr key={k}>
                        <td style={{ textTransform: 'capitalize' }}>{k}</td>
                        <td className="num">{int(models.split?.[k]?.rows)}</td>
                        <td className="num">{int(models.split?.[k]?.positive_count)}</td>
                        <td className="num">{pct(models.split?.[k]?.default_rate)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : <p className="muted small">Split details unavailable.</p>}
              <p className="chart-caption">
                The test set is touched exactly once, after Optuna tuning and champion selection.
              </p>
            </div>
          </div>
        </div>
      ) : (
        <div className="card mb-4">
          <EmptyState
            title="No trained model yet"
            body="Create a dataset and run a training job to populate model comparison, risk assessment and explainability views with real metrics."
            action={<Link className="btn btn-primary" to="/training">Go to Model Training</Link>}
          />
        </div>
      )}

      <div className="card">
        <div className="card-head"><h2>Next steps</h2></div>
        <div className="card-body">
          <ol className="step-list">
            <li>
              <strong>Load data</strong>
              <div className="small muted">
                Create the labelled synthetic demonstration dataset or upload a CSV with a
                binary default target. Column mapping and validation run automatically.
              </div>
              <Link className="btn btn-ghost btn-sm mt-2" to="/dataset">Dataset Studio →</Link>
            </li>
            <li>
              <strong>Train and compare</strong>
              <div className="small muted">
                Logistic Regression, Random Forest and XGBoost are tuned with Optuna
                (PR-AUC objective, training-only CV), evaluated on validation, then the
                champion is evaluated once on the held-out test set.
              </div>
              <Link className="btn btn-ghost btn-sm mt-2" to="/training">Model Training →</Link>
            </li>
            <li>
              <strong>Explain and review</strong>
              <div className="small muted">
                Inspect SHAP global and per-record explanations, explore the
                threshold/cost trade-off, and read the responsible-lending limitations.
              </div>
              <Link className="btn btn-ghost btn-sm mt-2" to="/explainability">Explainability →</Link>
            </li>
          </ol>
        </div>
      </div>
    </>
  )
}
