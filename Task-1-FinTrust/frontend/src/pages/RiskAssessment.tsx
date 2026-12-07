import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, LocalExplanation, PredictionResult } from '../api'
import { ShapWaterfall } from '../components/charts'
import {
  EmptyState, ErrorBlock, HumanReviewNotice, Kpi, Loading, Notice,
  PageHead, Spinner, pct, riskTone,
} from '../components/ui'

const DELINQ_FIELDS = ['delinq_0', 'delinq_1', 'delinq_2', 'delinq_3', 'delinq_4', 'delinq_5', 'delinq_6']

interface FieldDef { key: string; label: string; group: string; help?: string }

const FIELDS: FieldDef[] = [
  { key: 'income', label: 'Income', group: 'Affordability' },
  { key: 'monthly_debt', label: 'Monthly debt obligations', group: 'Affordability' },
  { key: 'credit_limit', label: 'Credit limit', group: 'Credit' },
  { key: 'revolving_balance', label: 'Revolving balance', group: 'Credit' },
  { key: 'loan_amount', label: 'Loan amount', group: 'Loan (optional)' },
  { key: 'loan_term_months', label: 'Loan term (months)', group: 'Loan (optional)' },
  { key: 'interest_rate', label: 'Interest rate (%)', group: 'Loan (optional)' },
  ...DELINQ_FIELDS.map((k, i) => ({
    key: k, label: `Delinquency status ${i === 0 ? '(most recent)' : `−${i}`}`,
    group: 'Delinquency history',
    help: '0 = on time, higher = more severe',
  })),
  ...Array.from({ length: 6 }, (_, i) => ({
    key: `bill_amt_${i + 1}`, label: `Bill amount ${i + 1}`, group: 'Statement history',
  })),
  ...Array.from({ length: 6 }, (_, i) => ({
    key: `pay_amt_${i + 1}`, label: `Payment amount ${i + 1}`, group: 'Statement history',
  })),
]

const GROUPS = ['Affordability', 'Credit', 'Delinquency history', 'Statement history', 'Loan (optional)']

type Values = Record<string, string>

export default function RiskAssessment() {
  const [values, setValues] = useState<Values>({})
  const [threshold, setThreshold] = useState(0.5)
  const [prediction, setPrediction] = useState<PredictionResult | null>(null)
  const [explanation, setExplanation] = useState<LocalExplanation | null>(null)
  const [scoring, setScoring] = useState(false)
  const [explaining, setExplaining] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [explainError, setExplainError] = useState<string | null>(null)
  const [ready, setReady] = useState<boolean | null>(null)
  const [samples, setSamples] = useState<Array<{ record_ref: string; features: Record<string, number | null> }>>([])
  const [activeGroup, setActiveGroup] = useState(GROUPS[0])

  const checkReady = useCallback(() => {
    api.health().then((h) => setReady(h.model_ready)).catch(() => setReady(false))
    api.sampleRecords(6).then((r) => setSamples(r.records)).catch(() => setSamples([]))
  }, [])

  useEffect(checkReady, [checkReady])

  const setField = (key: string, v: string) => setValues((prev) => ({ ...prev, [key]: v }))

  const loadSample = (features: Record<string, number | null>) => {
    const next: Values = {}
    Object.entries(features).forEach(([k, v]) => { next[k] = v === null ? '' : String(v) })
    setValues(next)
    setPrediction(null); setExplanation(null); setError(null)
  }

  const score = async () => {
    setScoring(true); setError(null); setExplainError(null); setExplanation(null)
    try {
      const features: Record<string, number | null> = {}
      Object.entries(values).forEach(([k, v]) => {
        features[k] = v.trim() === '' ? null : Number(v)
      })
      const p = await api.predict(features, threshold)
      setPrediction(p)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setScoring(false)
    }
  }

  const explain = async () => {
    if (!prediction) return
    setExplaining(true); setExplainError(null)
    try {
      setExplanation(await api.explain(prediction.prediction_id))
    } catch (e) {
      setExplainError((e as Error).message)
    } finally {
      setExplaining(false)
    }
  }

  if (ready === null) return <Loading label="Checking model availability…" />

  if (!ready) {
    return (
      <>
        <PageHead title="Risk Assessment" sub="Score an individual record and explain the model estimate." />
        <div className="card">
          <EmptyState
            title="No trained model available"
            body="Risk scoring needs a fitted champion model. Run a training job first."
            action={<Link className="btn btn-primary" to="/training">Go to Model Training</Link>}
          />
        </div>
      </>
    )
  }

  const groupFields = FIELDS.filter((f) => f.group === activeGroup)
  const filledCount = Object.values(values).filter((v) => v.trim() !== '').length

  return (
    <>
      <PageHead
        title="Risk Assessment"
        sub="Enter feature values or load an anonymised record. FinTrust returns a model-estimated default probability with threshold context — a decision-support signal, never an automatic credit decision."
      />

      <div className="mb-4"><HumanReviewNotice /></div>

      <div className="grid" style={{ gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 380px)', alignItems: 'start' }}>
        <div className="card">
          <div className="card-head">
            <h2>Record features</h2>
            <span className="badge badge-slate">{filledCount} / {FIELDS.length} populated</span>
          </div>
          <div className="card-body">
            {samples.length > 0 && (
              <div className="notice notice-info mb-4">
                <div style={{ width: '100%' }}>
                  <div className="small mb-2"><strong>Load a pseudonymous record</strong> from the demo dataset instead of typing values:</div>
                  <div className="flex gap-2 wrap">
                    {samples.map((s) => (
                      <button key={s.record_ref} className="btn btn-secondary btn-sm"
                        onClick={() => loadSample(s.features)}>
                        {s.record_ref}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            <div className="tabs">
              {GROUPS.map((g) => (
                <button key={g} className={`tab ${activeGroup === g ? 'active' : ''}`}
                  onClick={() => setActiveGroup(g)}>{g}</button>
              ))}
            </div>

            <div className="form-row">
              {groupFields.map((f) => (
                <div className="field" key={f.key}>
                  <label className="field-label" htmlFor={f.key}>{f.label}</label>
                  <input
                    id={f.key} className="input" type="number" inputMode="decimal"
                    placeholder="leave blank if unknown"
                    value={values[f.key] ?? ''}
                    onChange={(e) => setField(f.key, e.target.value)}
                  />
                  {f.help && <div className="field-help">{f.help}</div>}
                </div>
              ))}
            </div>

            <div className="divider" />
            <div className="field" style={{ maxWidth: 320 }}>
              <label className="field-label" htmlFor="thr">Decision threshold context · {threshold.toFixed(2)}</label>
              <input id="thr" type="range" min={0.05} max={0.95} step={0.05}
                value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
              <div className="field-help">
                The probability is compared to this illustrative threshold. Explore cost-based
                thresholds on the Threshold &amp; Calibration page.
              </div>
            </div>

            <div className="flex gap-2 wrap mt-2">
              <button className="btn btn-primary" onClick={score} disabled={scoring}>
                {scoring ? <><Spinner /> Scoring…</> : 'Estimate default probability'}
              </button>
              <button className="btn btn-secondary" onClick={() => { setValues({}); setPrediction(null); setExplanation(null) }}>
                Clear
              </button>
            </div>

            {error && <div className="mt-3"><ErrorBlock message={error} /></div>}
          </div>
        </div>

        <div className="grid gap-4">
          <div className="card">
            <div className="card-head"><h2>Model estimate</h2></div>
            <div className="card-body">
              {!prediction ? (
                <div className="empty-state" style={{ padding: '30px 8px' }}>
                  <h3 style={{ fontSize: 14 }}>Awaiting input</h3>
                  <p>Submit the form to receive a probability estimate.</p>
                </div>
              ) : (
                <>
                  <Kpi
                    label="Estimated default probability"
                    value={pct(prediction.probability, 1)}
                    sub={`${prediction.probability.toFixed(4)} · threshold ${prediction.threshold.toFixed(2)}`}
                  />
                  <div className="flex items-center justify-between mt-3">
                    <span className="small muted">Risk band</span>
                    <span className={`badge ${riskTone(prediction.risk_band)}`}>{prediction.risk_band}</span>
                  </div>
                  <div className="flex items-center justify-between mt-2">
                    <span className="small muted">Above threshold</span>
                    <span className={`badge ${prediction.above_threshold ? 'badge-amber' : 'badge-green'}`}>
                      {prediction.above_threshold ? 'Yes' : 'No'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between mt-2">
                    <span className="small muted">Prediction ID</span>
                    <span className="mono tiny">{prediction.prediction_id}</span>
                  </div>

                  <button className="btn btn-secondary mt-4" style={{ width: '100%' }}
                    onClick={explain} disabled={explaining}>
                    {explaining ? <><Spinner dark /> Computing SHAP…</> : 'Explain this estimate (SHAP)'}
                  </button>
                  {explainError && (
                    <div className="notice notice-warn mt-3 small">
                      <div><strong>Explanation unavailable.</strong><div className="mt-2">{explainError}</div></div>
                    </div>
                  )}
                  <p className="chart-caption">
                    A probability alone never constitutes an approval or rejection. It is one
                    input to a human review process.
                  </p>
                </>
              )}
            </div>
          </div>

          {explanation && (
            <div className="card">
              <div className="card-head">
                <h2>Why this estimate?</h2>
                <span className="badge badge-teal">{explanation.method}</span>
              </div>
              <div className="card-body">
                <div className="small muted mb-3">{explanation.note}</div>
                <div style={{ height: Math.min(340, explanation.top_contributions.length * 30 + 20) }}>
                  <ShapWaterfall contributions={explanation.top_contributions} />
                </div>
                <div className="chart-caption">
                  Positive SHAP values push the model output toward higher default risk; negative
                  values pull it lower. Direction reflects model behaviour, not causation.
                </div>
                {explanation.is_calibrated_model && (
                  <Notice tone="neutral">
                    The deployed model is calibrated; this explanation refers to the underlying
                    base estimator's log-odds output.
                  </Notice>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </>
  )
}
