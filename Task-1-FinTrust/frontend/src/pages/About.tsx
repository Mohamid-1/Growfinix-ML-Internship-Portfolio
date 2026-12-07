import { useEffect, useState } from 'react'
import { api, ModelsResponse } from '../api'
import { Loading, PageHead, num } from '../components/ui'

export default function About() {
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api.models().then(setModels).catch(() => setModels(null)).finally(() => setLoading(false))
  }, [])

  return (
    <>
      <PageHead
        title="Documentation & About"
        sub="Architecture, data provenance, model card summary and the full methodology behind FinTrust."
      />

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>System architecture</h2></div>
          <div className="card-body">
            <pre style={{ fontFamily: 'var(--mono)', fontSize: 11.5, lineHeight: 1.8, background: '#f5f7fa', padding: 16, borderRadius: 8, overflowX: 'auto', color: 'var(--navy-soft)' }}>{`Browser (React + TypeScript + Recharts)
        │  same-origin fetch  /api/*
        ▼
Vite dev server ──proxy──▶ FastAPI (Uvicorn)
                              │
              ┌───────────────┼────────────────┐
              ▼               ▼                ▼
        Dataset service  Training job   Model registry
        (validate, map,  (thread pool)  (bundle + SHAP)
         profile)             │                │
              │               ▼                │
              │      sklearn Pipelines         │
              │      ├ Logistic Regression     │
              │      ├ Random Forest           │
              │      └ XGBoost                 │
              │      + Optuna (PR-AUC)         │
              │      + calibration             │
              │               │                │
              ▼               ▼                ▼
        SQLite metadata   artifacts/ (models, plots,
        (no raw PII)      reports, logs)`}</pre>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Technology stack</h2></div>
          <div className="card-body">
            <table>
              <tbody>
                <tr><td><strong>Python / ML</strong></td><td className="small">Scikit-Learn, Pandas, NumPy, XGBoost, SHAP, Optuna, Joblib</td></tr>
                <tr><td><strong>API</strong></td><td className="small">FastAPI, Pydantic v2, Uvicorn, SQLite metadata</td></tr>
                <tr><td><strong>Frontend</strong></td><td className="small">React 18, TypeScript, Vite, React Router, Recharts</td></tr>
                <tr><td><strong>Testing</strong></td><td className="small">pytest (backend, 128 tests), ESLint, tsc typecheck, Vite production build</td></tr>
                <tr><td><strong>Packaging</strong></td><td className="small">Docker, docker-compose, GitHub Actions CI</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card mb-4">
        <div className="card-head"><h2>Model card</h2></div>
        <div className="card-body">
          {loading ? <Loading /> : (
            <>
              <table>
                <tbody>
                  <tr><td className="muted" style={{ width: 200 }}>Intended use</td><td className="small">Educational research and portfolio demonstration of credit-risk modelling and explainability.</td></tr>
                  <tr><td className="muted">Out-of-scope</td><td className="small">Real lending decisions, credit pricing, regulatory reporting, employment or housing screening.</td></tr>
                  <tr><td className="muted">Models</td><td className="small">Logistic Regression (balanced weights), Random Forest (balanced subsample), XGBoost (scale_pos_weight).</td></tr>
                  <tr><td className="muted">Tuning</td><td className="small">Optuna, 3-fold stratified cross-validation on training data only; objective = average precision.</td></tr>
                  <tr><td className="muted">Champion</td><td className="small">{models?.available ? models.champion_label : 'Not yet trained'}</td></tr>
                  <tr><td className="muted">Test PR-AUC</td><td className="small">{models?.available ? num(models.models.find((m) => m.is_champion)?.test_metrics?.pr_auc, 4) : '—'}</td></tr>
                  <tr><td className="muted">Explainability</td><td className="small">{models?.shap?.method ?? 'SHAP Tree/Linear explainer'} with global and per-record contributions.</td></tr>
                  <tr><td className="muted">Limitations</td><td className="small">Small synthetic or public credit-card data; no demographic fairness audit; no production validation; performance is not evidence of real-world effectiveness.</td></tr>
                  <tr><td className="muted">Security</td><td className="small"><strong>No authentication.</strong> This API has permissive CORS and no rate limiting. It must not be exposed publicly as-is — see docs/SECURITY.md for the minimum requirements before any deployment.</td></tr>
                </tbody>
              </table>
            </>
          )}
        </div>
      </div>

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Data provenance</h2></div>
          <div className="card-body">
            <p className="small" style={{ color: 'var(--navy-soft)' }}>
              <strong>Synthetic demonstration data.</strong> Deterministic generator (seed 42)
              producing 3,000 credit-card-style records with a known generative process. All
              values are synthetic; the file is labelled accordingly everywhere it appears.
            </p>
            <p className="small mt-3" style={{ color: 'var(--navy-soft)' }}>
              <strong>UCI "Default of Credit Card Clients".</strong> Real public dataset
              (30,000 records), ingested by
              <span className="inline-code"> scripts/train_historical.py</span>. Credit-card
              delinquency data from Taiwan (2005) — not loan origination, and not current.
              Verify licence terms at the UCI repository before redistribution.
            </p>
            <p className="small mt-3" style={{ color: 'var(--navy-soft)' }}>
              <strong>Target definition.</strong> Binary: 1 = default / severe delinquency in the
              observation window, 0 = repaid as agreed.
            </p>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>API endpoints</h2></div>
          <div className="table-wrap">
            <table>
              <tbody>
                {[
                  ['GET', '/health', 'Backend and model readiness'],
                  ['POST', '/api/datasets/demo', 'Create synthetic demo dataset'],
                  ['POST', '/api/datasets/upload', 'Upload and validate CSV'],
                  ['GET', '/api/datasets/{id}/profile', 'Data quality profile'],
                  ['POST', '/api/training/run', 'Start background training'],
                  ['GET', '/api/training/{id}', 'Status, logs, manifest'],
                  ['GET', '/api/models', 'Registry & comparison'],
                  ['GET', '/api/models/{id}/metrics', 'Metrics & curve data'],
                  ['GET', '/api/models/{id}/shap/global', 'Global SHAP'],
                  ['POST', '/api/predictions', 'Score a record'],
                  ['GET', '/api/predictions/{id}/explanation', 'Local SHAP'],
                ].map(([m, p, d]) => (
                  <tr key={p}>
                    <td><span className="badge badge-slate mono">{m}</span></td>
                    <td className="mono" style={{ fontSize: 11.5 }}>{p}</td>
                    <td className="small muted">{d}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-head"><h2>Attribution</h2></div>
        <div className="card-body">
          <p className="small" style={{ color: 'var(--navy-soft)' }}>
            FinTrust — Automated Credit Risk &amp; Loan Default Prediction Engine. Built for the
            Growfinix internship, Task 1 (7 days). Educational prototype; not valid for real
            lending decisions.
          </p>
          <p className="small mt-3" style={{ color: 'var(--navy-soft)' }}>
            <strong>Made by Mohamid Kasmani</strong>
          </p>
        </div>
      </div>
    </>
  )
}
