import { Notice, PageHead } from '../components/ui'

export default function ResponsibleAI() {
  return (
    <>
      <PageHead
        title="Responsible AI & Fairness"
        sub="How FinTrust limits harm: excluded sensitive traits, proxy-variable awareness, dataset caveats and a strict human-review policy."
      />

      <div className="grid gap-3 mb-4">
        <Notice tone="danger">
          <strong>FinTrust does not make lending decisions.</strong> It estimates probabilities
          for demonstration and research. No output may be used to approve, reject or deny
          credit automatically. Any real decision requires a qualified human, an appeals
          process and jurisdiction-specific legal review.
        </Notice>
        <Notice tone="warn">
          <strong>This is not a validated credit-scoring system.</strong> The models are
          trained on a small synthetic demonstration dataset or, optionally, a public
          credit-card dataset. Neither represents the regulatory scrutiny, population
          coverage or outcome-monitoring of a production lending model.
        </Notice>
      </div>

      <div className="card mb-4">
        <div className="card-head"><h2>Protected attributes policy</h2></div>
        <div className="card-body">
          <table>
            <thead><tr><th>Trait</th><th>Policy in FinTrust</th></tr></thead>
            <tbody>
              <tr><td>Race, ethnicity, caste</td><td>Never used as predictors; excluded automatically when detected</td></tr>
              <tr><td>Sex / gender, marital status</td><td>Excluded from the predictive feature set by default</td></tr>
              <tr><td>Age</td><td>Excluded from predictors in this build</td></tr>
              <tr><td>Religion, health, disability, sexual orientation</td><td>Never collected or used</td></tr>
              <tr><td>Names, addresses, phone numbers, national IDs</td><td>Not accepted as predictors; record IDs are pseudonymous</td></tr>
            </tbody>
          </table>
          <p className="chart-caption mt-3">
            The validation layer recognises common demographic column names and excludes them
            before any feature engineering. This is a safeguard, not a legal compliance claim.
          </p>
        </div>
      </div>

      <div className="grid grid-2 mb-4">
        <div className="card">
          <div className="card-head"><h2>Proxy risk — removing traits is not enough</h2></div>
          <div className="card-body">
            <p className="small" style={{ color: 'var(--navy-soft)' }}>
              Excluding a protected trait does not guarantee fairness. Other variables often
              correlate with it and can reproduce the same disadvantage:
            </p>
            <ul className="small mt-3" style={{ color: 'var(--navy-soft)', paddingLeft: 18, lineHeight: 2 }}>
              <li><strong>Credit limit</strong> may reflect past lender decisions that disadvantaged certain groups.</li>
              <li><strong>Income and employment history</strong> can encode structural inequality.</li>
              <li><strong>Payment and delinquency history</strong> may reflect hardship rather than intent.</li>
              <li><strong>Geography or device data</strong> (not collected here) frequently act as proxies.</li>
            </ul>
            <p className="small mt-3" style={{ color: 'var(--navy-soft)' }}>
              FinTrust does not infer protected attributes and does not calculate group fairness
              metrics, because the demonstration data carries no lawful, appropriate group labels
              and their use would require explicit legal authorisation.
            </p>
          </div>
        </div>

        <div className="card">
          <div className="card-head"><h2>Dataset and label bias</h2></div>
          <div className="card-body">
            <table>
              <tbody>
                <tr><td className="muted">Synthetic data</td><td className="small">Generated from a known formula; performance reflects that synthetic structure, not the real world.</td></tr>
                <tr><td className="muted">UCI credit-card data</td><td className="small">Credit-card delinquency in Taiwan (2005). Not loan origination; not current; population-limited.</td></tr>
                <tr><td className="muted">Label definition</td><td className="small">A written-off/default flag — a proxy for loss that ignores recoveries and hardship contexts.</td></tr>
                <tr><td className="muted">Sampling</td><td className="small">Who is in the dataset determines who the model works for. Rejected applicants are absent.</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card mb-4">
        <div className="card-head"><h2>Human-review workflow required</h2></div>
        <div className="card-body">
          <ol className="step-list">
            <li>
              <strong>Model estimate as one signal</strong>
              <div className="small muted">The probability is an input to review, never the decision. Threshold context is shown alongside it.</div>
            </li>
            <li>
              <strong>Qualified human review</strong>
              <div className="small muted">A trained credit analyst examines the record, explanation and counter-evidence before any decision.</div>
            </li>
            <li>
              <strong>Adverse-action reasoning</strong>
              <div className="small muted">Any decline must be explained in plain language with the actual factors, which SHAP can support but not replace.</div>
            </li>
            <li>
              <strong>Appeal and correction</strong>
              <div className="small muted">Borrowers must be able to contest data errors; the site never presents scores as final determinations.</div>
            </li>
            <li>
              <strong>Monitoring</strong>
              <div className="small muted">A production system would require ongoing calibration, drift, disparate-impact and outcome audits.</div>
            </li>
          </ol>
        </div>
      </div>

      <div className="card">
        <div className="card-head"><h2>Legal and regulatory limits</h2></div>
        <div className="card-body">
          <p className="small" style={{ color: 'var(--navy-soft)' }}>
            FinTrust makes no claim of compliance with any law or regulation — including but not
            limited to FCRA, ECOA, GDPR, India's DPDP Act or RBI lending guidance. Requirements
            differ by jurisdiction and change over time. Deploying any credit-decision system
            requires qualified legal, risk and data-protection review, model-risk management and
            independent validation.
          </p>
          <hr className="divider" />
          <p className="small" style={{ color: 'var(--navy-soft)' }}>
            The author of this prototype is an intern learning end-to-end ML engineering; the
            project is a portfolio demonstration, not a financial product.
          </p>
        </div>
      </div>
    </>
  )
}
