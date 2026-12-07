import { useState } from 'react'
import { Notice, PageHead } from '../components/ui'

interface FeatureDoc {
  name: string
  meaning: string
  formula: string
  timing: string
  requires: string[]
  caveat: string
  group: 'Affordability' | 'Utilization' | 'Delinquency' | 'Payment behaviour' | 'Raw fields'
}

const FEATURES: FeatureDoc[] = [
  {
    name: 'dti', group: 'Affordability',
    meaning: 'Debt-to-income ratio — share of income consumed by recurring debt obligations.',
    formula: 'monthly_debt ÷ income (NaN when income ≤ 0 or missing)',
    timing: 'Application / statement time',
    requires: ['income', 'monthly_debt'],
    caveat: 'Depends on self-reported or bureau-reported obligations; may omit informal debt.',
  },
  {
    name: 'payment_to_income', group: 'Affordability',
    meaning: 'Mean historical monthly payment relative to income — a repayment-burden proxy.',
    formula: 'mean(pay_amt_1..6) ÷ income',
    timing: 'Statement history',
    requires: ['income', 'pay_amt_1..6'],
    caveat: 'Uses card payment history, not a contractual loan instalment.',
  },
  {
    name: 'loan_to_income', group: 'Affordability',
    meaning: 'Requested/outstanding loan amount relative to income.',
    formula: 'loan_amount ÷ income',
    timing: 'Origination',
    requires: ['loan_amount', 'income'],
    caveat: 'Only computable for datasets that carry loan amounts (not in UCI data).',
  },
  {
    name: 'credit_limit_per_income', group: 'Utilization',
    meaning: 'Available credit relative to income — exposure capacity.',
    formula: 'credit_limit ÷ income',
    timing: 'Account setup',
    requires: ['credit_limit', 'income'],
    caveat: 'Lenders may set limits themselves, embedding prior risk judgements.',
  },
  {
    name: 'utilization', group: 'Utilization',
    meaning: 'Revolving balance divided by available credit limit — classic credit-utilisation signal.',
    formula: 'revolving_balance ÷ credit_limit',
    timing: 'Most recent statement',
    requires: ['revolving_balance', 'credit_limit'],
    caveat: 'High utilisation can reflect either demand for credit or constrained capacity.',
  },
  {
    name: 'balance_to_limit', group: 'Utilization',
    meaning: 'Alias of utilization retained for reporting consistency.',
    formula: 'revolving_balance ÷ credit_limit',
    timing: 'Most recent statement',
    requires: ['revolving_balance', 'credit_limit'],
    caveat: 'Identical to utilization — kept explicit in the dictionary.',
  },
  {
    name: 'delinq_max', group: 'Delinquency',
    meaning: 'Most severe repayment-status level observed across history.',
    formula: 'max(delinq_0..6)',
    timing: 'History window',
    requires: ['delinq_0..6'],
    caveat: 'Severity codes are dataset-specific; monotonic severity is assumed.',
  },
  {
    name: 'delinq_count_late', group: 'Delinquency',
    meaning: 'Number of periods with any late payment.',
    formula: 'Σ 1{delinq_i ≥ 1} for i = 0..6',
    timing: 'History window',
    requires: ['delinq_0..6'],
    caveat: 'Older lates may matter less than recent ones — see recency features.',
  },
  {
    name: 'delinq_recent_count', group: 'Delinquency',
    meaning: 'Late payments in the three most recent periods.',
    formula: 'Σ 1{delinq_i ≥ 1} for i = 0..2',
    timing: 'Recent history',
    requires: ['delinq_0..2'],
    caveat: 'Recency weighting assumes period ordering is reliable.',
  },
  {
    name: 'delinq_mean', group: 'Delinquency',
    meaning: 'Average repayment-status level across history.',
    formula: 'mean(delinq_0..6)',
    timing: 'History window',
    requires: ['delinq_0..6'],
    caveat: 'Averages can hide single severe events.',
  },
  {
    name: 'delinq_trend', group: 'Delinquency',
    meaning: 'Deterioration indicator — recent severity minus earlier severity.',
    formula: 'mean(delinq_0..2) − mean(delinq_3..6); positive = worsening',
    timing: 'History window',
    requires: ['delinq_0..6'],
    caveat: 'Assumes delinq_0 is the most recent period.',
  },
  {
    name: 'delinq_streak', group: 'Delinquency',
    meaning: 'Consecutive late periods counting back from the most recent.',
    formula: 'Count while delinq_i ≥ 1 from i = 0 upward',
    timing: 'History window',
    requires: ['delinq_0..6'],
    caveat: 'Persistent delinquency is often a strong early-warning signal.',
  },
  {
    name: 'pay_to_bill_mean', group: 'Payment behaviour',
    meaning: 'Average share of each bill that was actually paid.',
    formula: 'mean(pay_amt_i ÷ bill_amt_i), safe division per period',
    timing: 'Statement history',
    requires: ['bill_amt_1..6', 'pay_amt_1..6'],
    caveat: 'Zero bills produce NaN, not zero — treated by median imputation.',
  },
  {
    name: 'pay_to_bill_min', group: 'Payment behaviour',
    meaning: 'Worst single payment-to-bill ratio — a stress indicator.',
    formula: 'min(pay_amt_i ÷ bill_amt_i)',
    timing: 'Statement history',
    requires: ['bill_amt_1..6', 'pay_amt_1..6'],
    caveat: 'Sensitive to one-off months; interpret alongside the mean.',
  },
  {
    name: 'pay_shortfall_mean', group: 'Payment behaviour',
    meaning: 'Average unpaid amount per period.',
    formula: 'mean(max(bill_amt_i − pay_amt_i, 0))',
    timing: 'Statement history',
    requires: ['bill_amt_1..6', 'pay_amt_1..6'],
    caveat: 'Currency units; not comparable across currencies without normalisation.',
  },
  {
    name: 'bill_mean', group: 'Payment behaviour',
    meaning: 'Average statement amount — exposure magnitude.',
    formula: 'mean(bill_amt_1..6)',
    timing: 'Statement history',
    requires: ['bill_amt_1..6'],
    caveat: 'Scale-dependent; models may rely on it as a wealth proxy.',
  },
  {
    name: 'bill_trend', group: 'Payment behaviour',
    meaning: 'Balance direction — recent bills minus earlier bills.',
    formula: 'mean(bill_amt_1..3) − mean(bill_amt_4..6); positive = growing debt',
    timing: 'Statement history',
    requires: ['bill_amt_1..6'],
    caveat: 'Seasonal spending can masquerade as trend.',
  },
  {
    name: 'bill_volatility', group: 'Payment behaviour',
    meaning: 'Variability of statement amounts.',
    formula: 'std(bill_amt_1..6)',
    timing: 'Statement history',
    requires: ['bill_amt_1..6'],
    caveat: 'Volatility is not inherently risky; context matters.',
  },
  {
    name: 'pay_mean', group: 'Payment behaviour',
    meaning: 'Average payment amount made per period.',
    formula: 'mean(pay_amt_1..6)',
    timing: 'Statement history',
    requires: ['pay_amt_1..6'],
    caveat: 'Large payments could indicate debt clearing or transfers, not stability.',
  },
  {
    name: 'loan_amount', group: 'Raw fields',
    meaning: 'Raw loan principal, passed through when present.',
    formula: 'direct mapping',
    timing: 'Origination',
    requires: ['loan_amount'],
    caveat: 'Not available in UCI credit-card data; imputed or dropped.',
  },
  {
    name: 'loan_term_months', group: 'Raw fields',
    meaning: 'Raw loan term in months, passed through when present.',
    formula: 'direct mapping',
    timing: 'Origination',
    requires: ['loan_term_months'],
    caveat: 'Longer terms can raise total interest exposure.',
  },
  {
    name: 'interest_rate', group: 'Raw fields',
    meaning: 'Contractual interest rate / APR when provided.',
    formula: 'direct mapping',
    timing: 'Origination',
    requires: ['interest_rate'],
    caveat: 'Rate pricing already encodes lender risk assessments — proxy risk.',
  },
]

const GROUPS = ['Affordability', 'Utilization', 'Delinquency', 'Payment behaviour', 'Raw fields'] as const

export default function FeatureLab() {
  const [filter, setFilter] = useState<string>('All')
  const shown = filter === 'All' ? FEATURES : FEATURES.filter((f) => f.group === filter)

  return (
    <>
      <PageHead
        title="Feature Lab"
        sub="Domain-specific financial features computed from mapped dataset columns. Every formula is implemented in a tested sklearn transformer, fitted on training data only. Features that require absent columns are emitted as missing and reported — never fabricated."
      />

      <div className="grid gap-3 mb-4">
        <Notice tone="info">
          <strong>Availability depends on the dataset.</strong> UCI-style credit-card data
          provides credit limit, repayment-status history, bill and payment amounts — but
          <em> not</em> salary, DTI, loan amount or interest rate. Income-based features are
          available only when a dataset actually contains those fields (e.g. an uploaded CSV).
          The trainer records which features were computable for the active dataset.
        </Notice>
        <Notice tone="warn">
          <strong>SHAP direction ≠ causation.</strong> Feature importance describes what the
          model learned, not what would happen if a borrower changed their behaviour. Several
          features (e.g. credit limit, interest rate) may embed lenders' past decisions.
        </Notice>
      </div>

      <div className="tabs">
        {['All', ...GROUPS].map((g) => (
          <button key={g} className={`tab ${filter === g ? 'active' : ''}`} onClick={() => setFilter(g)}>
            {g}{g !== 'All' ? ` (${FEATURES.filter((f) => f.group === g).length})` : ` (${FEATURES.length})`}
          </button>
        ))}
      </div>

      <div className="card">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th style={{ minWidth: 150 }}>Feature</th>
                <th style={{ minWidth: 220 }}>Business meaning</th>
                <th style={{ minWidth: 230 }}>Formula</th>
                <th>Timing</th>
                <th>Source columns</th>
                <th style={{ minWidth: 200 }}>Caveat</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((f) => (
                <tr key={f.name}>
                  <td>
                    <div className="mono" style={{ fontSize: 12, fontWeight: 600, color: 'var(--navy)' }}>{f.name}</div>
                    <span className="badge badge-slate mt-2">{f.group}</span>
                  </td>
                  <td className="small">{f.meaning}</td>
                  <td className="mono" style={{ fontSize: 11.5, color: 'var(--navy-soft)' }}>{f.formula}</td>
                  <td className="small muted">{f.timing}</td>
                  <td className="small muted">
                    {f.requires.map((r) => (
                      <div key={r} className="inline-code" style={{ display: 'inline-block', margin: '1px 3px 1px 0' }}>{r}</div>
                    ))}
                  </td>
                  <td className="small muted">{f.caveat}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card mt-4">
        <div className="card-head"><h2>Engineering guarantees</h2></div>
        <div className="card-body">
          <ul className="small" style={{ color: 'var(--navy-soft)', paddingLeft: 18, lineHeight: 2 }}>
            <li><strong>No leakage:</strong> target, record ID and sensitive demographics are never predictors.</li>
            <li><strong>Training-fold fitting:</strong> constant columns are pruned and medians imputed using training data only.</li>
            <li><strong>Safe division:</strong> zero or missing denominators yield missing values, never infinity.</li>
            <li><strong>Missingness retained:</strong> imputation indicators mark meaningful gaps so the model can use absence itself.</li>
            <li><strong>Unit tested:</strong> each formula has hand-calculated examples in the backend test suite.</li>
            <li><strong>Prediction-time only:</strong> every feature uses information available at or before the scoring point.</li>
          </ul>
        </div>
      </div>
    </>
  )
}
