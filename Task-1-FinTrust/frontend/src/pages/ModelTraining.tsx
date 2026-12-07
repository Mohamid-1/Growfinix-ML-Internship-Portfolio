import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, DatasetRecord, RunRecord } from '../api'
import { ErrorBlock, Loading, Notice, PageHead, Spinner } from '../components/ui'

const MODEL_OPTIONS = [
  { key: 'logistic_regression', label: 'Logistic Regression', desc: 'Interpretable linear baseline with balanced class weights and standard scaling.' },
  { key: 'random_forest', label: 'Random Forest', desc: 'Non-linear tree ensemble with balanced subsample weighting; regularised by depth and leaf size.' },
  { key: 'xgboost', label: 'XGBoost', desc: 'Gradient-boosted trees with scale_pos_weight computed from training class counts.' },
]

export default function ModelTraining() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([])
  const [selectedDataset, setSelectedDataset] = useState('')
  const [models, setModels] = useState<string[]>(MODEL_OPTIONS.map((m) => m.key))
  const [trials, setTrials] = useState(10)
  const [seed, setSeed] = useState(42)
  const [testSize, setTestSize] = useState(0.2)
  const [valSize, setValSize] = useState(0.2)
  const [calibrate, setCalibrate] = useState(true)
  const [run, setRun] = useState<RunRecord | null>(null)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const pollRef = useRef<number | null>(null)
  const selectedRecord = datasets.find((d) => d.dataset_id === selectedDataset)

  const loadDatasets = useCallback(async () => {
    setLoading(true)
    try {
      const list = await api.listDatasets()
      setDatasets(list)
      if (list.length && !selectedDataset) {
        // Prefer a dataset whose canonical file is present, so the default
        // selection is never one that cannot be trained.
        const trainable = list.find((d) => d.available_for_training !== false)
        setSelectedDataset((trainable ?? list[0]).dataset_id)
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setLoading(false)
    }
  }, [selectedDataset])

  useEffect(() => { loadDatasets() }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const stopPolling = () => {
    if (pollRef.current) { window.clearInterval(pollRef.current); pollRef.current = null }
  }

  const poll = (runId: string) => {
    stopPolling()
    pollRef.current = window.setInterval(async () => {
      try {
        const r = await api.getRun(runId)
        setRun(r)
        if (r.status === 'completed' || r.status === 'failed') stopPolling()
      } catch {
        stopPolling()
      }
    }, 1500)
  }

  useEffect(() => () => stopPolling(), [])

  const start = async () => {
    if (!selectedDataset || models.length === 0) return
    setStarting(true); setError(null); setRun(null)
    try {
      const res = await api.startTraining({
        dataset_id: selectedDataset, models, n_trials: trials, seed,
        test_size: testSize, val_size: valSize, calibrate,
      })
      const r = await api.getRun(res.run_id)
      setRun(r)
      poll(res.run_id)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setStarting(false)
    }
  }

  const toggleModel = (key: string) => {
    setModels((prev) => prev.includes(key) ? prev.filter((m) => m !== key) : [...prev, key])
  }

  if (loading) return <Loading label="Loading datasets…" />

  const running = run?.status === 'running' || run?.status === 'queued'
  const manifest = run?.manifest as Record<string, unknown> | null

  return (
    <>
      <PageHead
        title="Model Training"
        sub="Configure a reproducible training run: stratified splits, cost-sensitive learning, Optuna tuning with training-only cross-validation, then a single held-out test evaluation."
      />

      {error && <div className="mb-4"><ErrorBlock message={error} /></div>}

      {datasets.length === 0 ? (
        <div className="card">
          <div className="card-body empty-state">
            <h3>No dataset available</h3>
            <p>Create the synthetic demo dataset or upload a CSV in Dataset Studio first.</p>
            <Link className="btn btn-primary" to="/dataset">Open Dataset Studio</Link>
          </div>
        </div>
      ) : (
        <div className="grid" style={{ gridTemplateColumns: 'minmax(0, 380px) minmax(0, 1fr)', alignItems: 'start' }}>
          <div className="card">
            <div className="card-head"><h2>Run configuration</h2></div>
            <div className="card-body">
              <div className="field">
                <label className="field-label" htmlFor="ds">Dataset</label>
                <select id="ds" className="select" value={selectedDataset}
                  onChange={(e) => setSelectedDataset(e.target.value)} disabled={running}>
                  {datasets.map((d) => (
                    <option key={d.dataset_id} value={d.dataset_id}>
                      {d.name} · {d.n_rows.toLocaleString()} rows
                      {d.is_synthetic ? ' · synthetic' : ''}
                      {d.available_for_training === false ? ' · unavailable' : ''}
                    </option>
                  ))}
                </select>
              </div>

              {selectedRecord?.available_for_training === false && (
                <Notice tone="warn">
                  <strong>This dataset cannot be retrained.</strong>{' '}
                  {selectedRecord.availability_message ||
                    'Its canonical training file is missing.'}{' '}
                  Choose another dataset, or restore the file first. Existing model
                  artifacts remain available for scoring and comparison.
                </Notice>
              )}

              <div className="field">
                <label className="field-label">Models to train</label>
                {MODEL_OPTIONS.map((m) => (
                  <label key={m.key} className={`checkbox-row ${models.includes(m.key) ? 'checked' : ''}`}>
                    <input type="checkbox" checked={models.includes(m.key)}
                      onChange={() => toggleModel(m.key)} disabled={running} />
                    <span>
                      <strong className="small">{m.label}</strong>
                      <div className="tiny muted">{m.desc}</div>
                    </span>
                  </label>
                ))}
              </div>

              <div className="form-row">
                <div className="field">
                  <label className="field-label" htmlFor="trials">Optuna trials / model</label>
                  <input id="trials" type="number" min={1} max={100} className="input"
                    value={trials} onChange={(e) => setTrials(Number(e.target.value))} disabled={running} />
                  <div className="field-help">3-fold CV on training data only</div>
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="seed">Random seed</label>
                  <input id="seed" type="number" min={0} className="input"
                    value={seed} onChange={(e) => setSeed(Number(e.target.value))} disabled={running} />
                  <div className="field-help">Sampler, splits, model seeds</div>
                </div>
              </div>

              <div className="form-row">
                <div className="field">
                  <label className="field-label" htmlFor="test">Test fraction</label>
                  <input id="test" type="number" step={0.05} min={0.1} max={0.4} className="input"
                    value={testSize} onChange={(e) => setTestSize(Number(e.target.value))} disabled={running} />
                </div>
                <div className="field">
                  <label className="field-label" htmlFor="val">Validation fraction</label>
                  <input id="val" type="number" step={0.05} min={0.1} max={0.4} className="input"
                    value={valSize} onChange={(e) => setValSize(Number(e.target.value))} disabled={running} />
                </div>
              </div>

              <label className={`checkbox-row ${calibrate ? 'checked' : ''}`}>
                <input type="checkbox" checked={calibrate} onChange={(e) => setCalibrate(e.target.checked)} disabled={running} />
                <span>
                  <strong className="small">Calibrate champion</strong>
                  <div className="tiny muted">Isotonic calibration fitted on validation data only</div>
                </span>
              </label>

              <button className="btn btn-primary mt-3" style={{ width: '100%' }}
                onClick={start} disabled={running || starting || models.length === 0 || !selectedDataset || selectedRecord?.available_for_training === false}>
                {running || starting ? <><Spinner /> Training in progress…</> : 'Start training run'}
              </button>
              <p className="chart-caption">
                Training executes in a background job; the API never blocks. Typical duration:
                30–90 seconds for 3 models with 10 trials on 3,000 rows.
              </p>
            </div>
          </div>

          <div className="card">
            <div className="card-head">
              <h2>Run status</h2>
              {run && (
                <span className={`badge ${run.status === 'completed' ? 'badge-green'
                  : run.status === 'failed' ? 'badge-red'
                    : 'badge-amber'}`}>
                  {run.status === 'queued' ? 'Queued' : run.status === 'running' ? 'Running'
                    : run.status === 'completed' ? 'Completed' : 'Failed'}
                </span>
              )}
            </div>
            <div className="card-body">
              {!run ? (
                <div className="empty-state" style={{ padding: '40px 10px' }}>
                  <h3 style={{ fontSize: 14 }}>No active run</h3>
                  <p>Configure options and start a run to see live progress and logs.</p>
                </div>
              ) : (
                <>
                  <div className="small muted mb-3">
                    Run <span className="mono">{run.run_id}</span> · started {new Date(run.created_at).toLocaleString()}
                  </div>
                  {running && (
                    <div className="notice notice-info mb-3">
                      <Spinner dark />
                      <span>Training is running in the background. Logs stream below every couple of seconds.</span>
                    </div>
                  )}
                  {run.status === 'failed' && (
                    <Notice tone="danger">
                      <strong>Run failed:</strong> {run.error}
                    </Notice>
                  )}
                  <div className="log-console" aria-live="polite">
                    {run.log.length === 0 && <div>Waiting for first log entry…</div>}
                    {run.log.map((l, i) => (
                      <div key={i} className={l.message.startsWith('ERROR') ? 'log-err' : ''}>
                        <span style={{ opacity: 0.5 }}>{new Date(l.ts).toLocaleTimeString()} </span>
                        {l.message}
                      </div>
                    ))}
                  </div>

                  {run.status === 'completed' && manifest && (
                    <div className="mt-4">
                      <Notice tone="info">
                        <strong>Run completed.</strong> Champion:{' '}
                        {String((manifest as { champion_label?: string }).champion_label)} ·
                        test PR-AUC {((manifest as { champion_test_metrics?: { pr_auc: number } }).champion_test_metrics?.pr_auc ?? 0).toFixed(4)}
                      </Notice>
                      <div className="flex gap-2 mt-3 wrap">
                        <Link className="btn btn-primary btn-sm" to="/comparison">View model comparison</Link>
                        <Link className="btn btn-secondary btn-sm" to="/risk">Score a record</Link>
                        <Link className="btn btn-secondary btn-sm" to="/explainability">Explainability</Link>
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  )
}
