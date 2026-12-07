import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, CurvesPayload } from '../api'
import { CalibrationChart, CostChart, ProbDistChart, ThresholdChart } from '../components/charts'
import {
  EmptyState, ErrorBlock, Loading, Notice, PageHead, int, num, pct,
} from '../components/ui'

export default function ThresholdCalibration() {
  const [curves, setCurves] = useState<CurvesPayload | null>(null)
  const [calibration, setCalibration] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [costFp, setCostFp] = useState(1)
  const [costFn, setCostFn] = useState(5)

  const load = useCallback(() => {
    setLoading(true); setError(null)
    api.metrics()
      .then((m) => {
        const r = m as unknown as { curves?: CurvesPayload; calibration?: Record<string, unknown> }
        setCurves(r.curves ?? null)
        setCalibration(r.calibration ?? null)
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false))
  }, [])

  useEffect(load, [load])

  // Recompute cost at every threshold with the user's illustrative weights.
  const points = useMemo(() => {
    if (!curves) return []
    return curves.threshold_analysis.points.map((p) => ({
      ...p, cost: p.fp * costFp + p.fn * costFn,
    }))
  }, [curves, costFp, costFn])

  const best = useMemo(() => {
    if (!points.length) return null
    return points.reduce((a, b) => (b.cost < a.cost ? b : a))
  }, [points])

  if (loading) return <Loading label="Loading threshold and calibration data…" />
  if (error) {
    return (
      <>
        <PageHead title="Threshold & Calibration" />
        {error.includes('No completed') || error.includes('404')
          ? <div className="card"><EmptyState title="No trained model" body="Train a model to explore thresholds and calibration." action={<Link className="btn btn-primary" to="/training">Go to Model Training</Link>} /></div>
          : <ErrorBlock message={error} onRetry={load} />}
      </>
    )
  }
  if (!curves) return <ErrorBlock message="Curve data unavailable for this run." onRetry={load} />

  return (
    <>
      <PageHead
        title="Threshold & Calibration"
        sub="Probabilities become a signal, not a decision, only after a threshold and cost policy are chosen. Explore the trade-off and see how well-calibrated the probabilities are."
      />

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Illustrative cost assumptions</h2></div>
          <div className="card-body">
            <Notice tone="warn">
              These weights are illustrative assumptions for exploration, not a lender policy
              or approved risk appetite. Real institutions derive such weights from
              regulatory review, provisioning models and business strategy.
            </Notice>
            <div className="form-row mt-4">
              <div className="field">
                <label className="field-label" htmlFor="cfp">Cost of a false positive · {costFp}</label>
                <input id="cfp" type="range" min={1} max={10} step={1} value={costFp}
                  onChange={(e) => setCostFp(Number(e.target.value))} />
                <div className="field-help">Rejecting a borrower who would have repaid</div>
              </div>
              <div className="field">
                <label className="field-label" htmlFor="cfn">Cost of a false negative · {costFn}</label>
                <input id="cfn" type="range" min={1} max={20} step={1} value={costFn}
                  onChange={(e) => setCostFn(Number(e.target.value))} />
                <div className="field-help">Approving a borrower who defaults</div>
              </div>
            </div>
            {best && (
              <div className="notice notice-info">
                <div>
                  <strong>Minimum illustrative cost at threshold {best.threshold.toFixed(2)}</strong>
                  <div className="small mt-2">
                    Precision {pct(best.precision)} · Recall {pct(best.recall)} ·
                    FP {int(best.fp)} · FN {int(best.fn)} · Cost {int(best.cost)} units
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Threshold effect</h2></div>
          <div className="card-body">
            <div className="chart-box">
              <ThresholdChart points={curves.threshold_analysis.points} />
            </div>
            <p className="chart-caption">
              As the threshold rises, the model flags fewer positives: precision usually
              increases while recall falls. The default 0.50 is rarely optimal under imbalance.
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Illustrative cost curve</h2></div>
          <div className="card-body">
            <div className="chart-box">
              <CostChart points={points} />
            </div>
            <p className="chart-caption">
              Total illustrative cost = FP × cost of false positive + FN × cost of false negative.
              Note how the optimal threshold shifts as assumptions change.
            </p>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Probability distribution by actual class</h2></div>
          <div className="card-body">
            <div className="chart-box">
              <ProbDistChart dist={curves.probability_distribution} />
            </div>
            <p className="chart-caption">
              Overlap between the two distributions bounds achievable separation. A wide overlap
              at any threshold means both error types occur.
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Calibration (reliability) — test set</h2></div>
          <div className="card-body">
            <div className="chart-box">
              <CalibrationChart bins={curves.calibration_bins.bins} />
            </div>
            <p className="chart-caption">
              Points on the diagonal mean predicted probabilities match observed default rates.
              Deviations reveal over- or under-confidence.
            </p>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Calibration status</h2></div>
          <div className="card-body">
            {calibration ? (
              <>
                <div className="flex justify-between small mb-2">
                  <span className="muted">Calibrated</span>
                  <span>{calibration.calibrated ? <span className="badge badge-green">Yes</span> : <span className="badge badge-slate">No</span>}</span>
                </div>
                {'method' in calibration && (
                  <div className="flex justify-between small mb-2">
                    <span className="muted">Method</span><span className="mono">{String(calibration.method)}</span>
                  </div>
                )}
                {'validation_brier_base' in calibration && (
                  <div className="flex justify-between small mb-2">
                    <span className="muted">Validation Brier (base)</span>
                    <span className="mono">{num(calibration.validation_brier_base as number, 4)}</span>
                  </div>
                )}
                {'test_brier_base' in calibration && (
                  <div className="flex justify-between small mb-2">
                    <span className="muted">Test Brier (base)</span>
                    <span className="mono">{num(calibration.test_brier_base as number, 4)}</span>
                  </div>
                )}
                {'test_brier_deployed' in calibration && (
                  <div className="flex justify-between small mb-2">
                    <span className="muted">Test Brier (deployed)</span>
                    <span className="mono">{num(calibration.test_brier_deployed as number, 4)}</span>
                  </div>
                )}
                <hr className="divider" />
                <p className="chart-caption">{String(calibration.note ?? '')}</p>
              </>
            ) : <p className="muted small">Calibration metadata unavailable for this run.</p>}
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-head"><h2>Threshold table</h2><span className="badge badge-slate">All values from test predictions</span></div>
        <div className="table-wrap" style={{ maxHeight: 380, overflowY: 'auto' }}>
          <table>
            <thead>
              <tr>
                <th className="num">Threshold</th><th className="num">Precision</th><th className="num">Recall</th>
                <th className="num">TP</th><th className="num">FP</th><th className="num">FN</th><th className="num">TN</th>
                <th className="num">Cost</th>
              </tr>
            </thead>
            <tbody>
              {points.map((p) => (
                <tr key={p.threshold} className={best && p.threshold === best.threshold ? 'row-highlight' : ''}>
                  <td className="num mono">{p.threshold.toFixed(2)}</td>
                  <td className="num">{pct(p.precision)}</td>
                  <td className="num">{pct(p.recall)}</td>
                  <td className="num">{int(p.tp)}</td>
                  <td className="num">{int(p.fp)}</td>
                  <td className="num">{int(p.fn)}</td>
                  <td className="num">{int(p.tn)}</td>
                  <td className="num">{int(p.cost)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  )
}
