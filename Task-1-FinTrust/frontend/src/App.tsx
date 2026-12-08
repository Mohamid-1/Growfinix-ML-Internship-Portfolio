import { Suspense, lazy, useEffect, useState } from 'react'
import { Link, NavLink, Route, Routes } from 'react-router-dom'
import { api, HealthResponse } from './api'
import { Loading } from './components/ui'

const Overview = lazy(() => import('./pages/Overview'))
const PortfolioDashboard = lazy(() => import('./pages/PortfolioDashboard'))
const DatasetStudio = lazy(() => import('./pages/DatasetStudio'))
const FeatureLab = lazy(() => import('./pages/FeatureLab'))
const ModelTraining = lazy(() => import('./pages/ModelTraining'))
const ModelComparison = lazy(() => import('./pages/ModelComparison'))
const RiskAssessment = lazy(() => import('./pages/RiskAssessment'))
const Explainability = lazy(() => import('./pages/Explainability'))
const ThresholdCalibration = lazy(() => import('./pages/ThresholdCalibration'))
const ResponsibleAI = lazy(() => import('./pages/ResponsibleAI'))
const About = lazy(() => import('./pages/About'))

const NAV = [
  { section: 'Analyse' },
  { to: '/', label: 'Overview', icon: 'M3 3v18h18M7 15l4-6 4 3 5-7' },
  { to: '/analytics', label: 'Portfolio Analytics', icon: 'M3 3v18h18M7 14l3-4 3 2 4-6M7 18h10' },
  { to: '/dataset', label: 'Dataset Studio', icon: 'M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12' },
  { to: '/features', label: 'Feature Lab', icon: 'M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6' },
  { section: 'Model' },
  { to: '/training', label: 'Model Training', icon: 'M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83' },
  { to: '/comparison', label: 'Model Comparison', icon: 'M3 3v18h18M8 17V9M13 17V5M18 17v-4' },
  { to: '/threshold', label: 'Threshold & Calibration', icon: 'M4 20l6-8 4 3 6-9' },
  { section: 'Explain & Govern' },
  { to: '/risk', label: 'Risk Assessment', icon: 'M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z' },
  { to: '/explainability', label: 'Explainability', icon: 'M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7zM12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z' },
  { to: '/responsible', label: 'Responsible AI', icon: 'M12 2 3 7v6c0 5 4 8 9 9 5-1 9-4 9-9V7l-9-5z' },
  { to: '/about', label: 'Documentation', icon: 'M4 19.5A2.5 2.5 0 0 1 6.5 17H20M4 19.5A2.5 2.5 0 0 1 6.5 22H20V2H6.5A2.5 2.5 0 0 0 4 4.5v15z' },
]

function Icon({ d }: { d: string }) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d={d} />
    </svg>
  )
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState(false)

  useEffect(() => {
    let alive = true
    let retryTimer: ReturnType<typeof setTimeout> | undefined

    // Poll quickly while disconnected so the dashboard recovers on its own as
    // soon as the backend comes back, then settle into a slow heartbeat. A
    // single failed request must never leave the UI stuck on "API unreachable".
    const load = (): Promise<void> =>
      api.health()
        .then((h) => { if (alive) { setHealth(h); setHealthError(false) } })
        .catch(() => { if (alive) setHealthError(true) })

    const schedule = () => {
      const delay = healthError ? 4000 : 30000
      retryTimer = setTimeout(async () => {
        if (!alive) return
        await load()
        schedule()
      }, delay)
    }

    load().then(schedule)
    return () => { alive = false; if (retryTimer) clearTimeout(retryTimer) }
  }, [healthError])

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <Link to="/" style={{ textDecoration: 'none' }}>
            <div className="brand-mark">
              <svg width="30" height="30" viewBox="0 0 32 32" fill="none">
                <rect x="1" y="1" width="30" height="30" rx="8" fill="#0e7c86" />
                <path d="M9 22V14M16 22V10M23 22V17" stroke="#fff" strokeWidth="2.5" strokeLinecap="round" />
                <path d="M8 9.5 15 7l8 2.5" stroke="#9fdfe4" strokeWidth="1.6" strokeLinecap="round" />
              </svg>
              <div>
                <div className="brand-name">FinTrust</div>
                <div className="brand-sub">Credit Risk Intelligence</div>
              </div>
            </div>
          </Link>
        </div>
        <nav className="sidebar-nav">
          {NAV.map((item, i) =>
            'section' in item ? (
              <div key={i} className="nav-section">{item.section}</div>
            ) : (
              <NavLink
                key={item.to}
                to={item.to!}
                end={item.to === '/'}
                className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
              >
                <Icon d={item.icon!} />
                {item.label}
              </NavLink>
            ),
          )}
        </nav>
        <div className="sidebar-foot">
          Educational prototype.
          <br />Not for lending decisions.
        </div>
      </aside>

      <div className="main-area">
        <div className="topbar">
          <div className="topbar-title">Credit Risk &amp; Loan Default Analytics</div>
          <div className="topbar-right">
            <span className="status-pill" title={health?.disclaimer}>
              <span className={`status-dot ${healthError ? 'warn' : health?.model_ready ? 'ok' : ''}`} />
              {healthError ? 'API unreachable' : health?.model_ready
                ? `Model ready · ${health.champion?.replace(/_/g, ' ')}`
                : 'API online · no model'}
            </span>
          </div>
        </div>

        <nav className="mobile-nav">
          {NAV.filter((n) => 'to' in n).map((n) => (
            <NavLink key={n.to} to={n.to!} end={n.to === '/'}
              className={({ isActive }) => (isActive ? 'active' : '')}>
              {n.label}
            </NavLink>
          ))}
        </nav>

        <main className="page">
          <Suspense fallback={<Loading />}>
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/analytics" element={<PortfolioDashboard />} />
              <Route path="/dataset" element={<DatasetStudio />} />
              <Route path="/features" element={<FeatureLab />} />
              <Route path="/training" element={<ModelTraining />} />
              <Route path="/comparison" element={<ModelComparison />} />
              <Route path="/risk" element={<RiskAssessment />} />
              <Route path="/explainability" element={<Explainability />} />
              <Route path="/threshold" element={<ThresholdCalibration />} />
              <Route path="/responsible" element={<ResponsibleAI />} />
              <Route path="/about" element={<About />} />
            </Routes>
          </Suspense>
        </main>

        <footer className="footer">
          <span>
            FinTrust · Educational decision-support prototype · Not a credit decision system
          </span>
          <span className="credit">Made by Mohamid Kasmani</span>
        </footer>
      </div>
    </div>
  )
}
