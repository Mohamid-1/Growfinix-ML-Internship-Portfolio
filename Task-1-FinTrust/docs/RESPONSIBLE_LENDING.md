# Responsible Lending, Fairness and Limitations

## 1. What FinTrust is — and is not

**It is** an educational decision-support prototype demonstrating end-to-end credit-risk
ML engineering: feature engineering, cost-sensitive learning, Optuna tuning, evaluation,
calibration and SHAP explainability.

**It is not** a credit bureau, a lender, a production underwriting system, a validated
credit-scoring model, or a compliance tool. Nothing in this repository has been validated
by a model-risk function, audited for fairness, or reviewed by a lawyer or regulator.

> A model probability is a *signal for human review*. It is never an approval, rejection,
> denial, limit, price, or recommendation to grant or refuse credit.

---

## 2. Human-review policy

| Rule | Implementation |
|---|---|
| No automatic decision | There is no approve/reject endpoint; the API only returns probabilities and explanations |
| Visible notice | Every prediction surface carries a "Human review required" notice |
| Threshold is contextual | Probabilities are shown with the threshold and an explicit "above threshold" flag, not "approved"/"denied" |
| Explanations offered | SHAP is surfaced so a reviewer can interrogate the drivers |
| No adverse action automation | The system never generates decline letters or decisions |

**A real deployment would additionally require:** a qualified credit analyst per case, a
documented adverse-action reason process, an appeal and data-correction channel, periodic
independent validation, model-risk governance, and jurisdiction-specific legal review.

---

## 3. Protected-attribute policy

### Excluded from predictors

The validation layer detects and excludes columns matching: `sex`, `gender`, `age`,
`education`, `marriage`, `race`, `ethnicity`, `religion`, `caste`, `name`, `email`,
`phone`, `address`, `ssn`, `date_of_birth`, `dob`.

The exclusion is applied **before** feature engineering, so these values cannot enter the
model through a derived feature. Excluded columns are reported in the UI so the exclusion
is visible, not hidden.

### Never inferred

FinTrust does not infer protected attributes from proxies (no name-based ethnicity
inference, no geolocation-based group assignment).

### No group fairness metrics

Group fairness metrics (demographic parity, equal opportunity, disparate impact ratio)
require lawful, appropriate group labels and authorisation to use them. The bundled
synthetic data has no real group labels, and the optional UCI dataset's demographic fields
are excluded by policy. **FinTrust therefore does not compute group fairness metrics** and
states this openly rather than reporting a misleading number.

If an institution later supplies authorised group labels, the correct path is a separate,
access-controlled fairness-audit workflow — not exposing those fields as model inputs.

---

## 4. Proxy risk — removing a trait is not fairness

Excluding a protected attribute does not guarantee fairness. Other variables frequently
correlate with it and reproduce the same disadvantage:

| Proxy | Mechanism |
|---|---|
| **Credit limit** | Lenders historically set limits unevenly; the limit encodes past discrimination |
| **Interest rate** | Pricing reflects lenders' own risk assessments about the borrower's group |
| **Income and employment history** | Reflects structural inequality in opportunity |
| **Delinquency history** | Can reflect hardship (job loss, illness, caregiving) rather than intent |
| **Geography / device** (not collected here) | Strongly correlated with protected characteristics |
| **Spending patterns** | Different consumption needs can appear as "risk" |

FinTrust surfaces SHAP values partly so reviewers can *see* how heavily a model leans on
such variables. This makes proxy reliance inspectable; it does not eliminate it.

---

## 5. Dataset and label bias

| Source of bias | Description |
|---|---|
| **Synthetic data** | Performance reflects the generating formula; it proves the pipeline works, not that credit risk is predictable this way |
| **Credit-card ≠ loan data** | UCI data is card delinquency, not loan origination; results do not transfer |
| **Historical population** | Data describes who was granted credit, not who applied |
| **Reject inference absent** | Applicants refused credit never appear; the model learns from survivors |
| **Label definition** | "Default" is a proxy for loss; it ignores recoveries and hardship contexts |
| **Label noise** | Some defaults are administrative or relationship-driven, not behavioural |
| **Measurement error** | Reported income and balances are frequently inaccurate |
| **Recency** | Older datasets may not reflect current populations or products |
| **Stale calibration** | Calibration on 2005 data will not hold in a different economy |

---

## 6. Model limitations

- Modest discrimination (test PR-AUC ≈ 0.37, ROC-AUC ≈ 0.69) — weak-to-moderate.
- Random split only; **no out-of-time validation**.
- Small validation split (480 rows) limits calibration stability.
- No drift, performance or calibration monitoring.
- SHAP explains the base estimator; the deployed probability is calibrated and can
  differ slightly.
- Explanations are in log-odds space and are **not causal**.

---

## 7. Privacy and security

| Control | Implementation |
|---|---|
| No real PII required | Synthetic data by default; uploads need only a target |
| PII never a predictor | Identifier columns excluded |
| Pseudonymous references | Sample records are labelled `REC-001`… |
| Minimal retention (metadata) | The SQLite store holds **aggregates only**: row/column counts, an allow-listed statistical profile, a content fingerprint, and a value-free preview naming columns and dtypes. No raw upload rows are stored there. |
| Retained training frame | A **canonical borrower-level numeric frame** IS written to `artifacts/logs/dataset_<id>.csv` so the model can be retrained and audited. Personal identifiers (`record_id`, `ID`) and all demographic columns are removed before it is written. This file is the only place borrower-level rows persist on disk. |
| Deletion path | `DELETE /api/datasets/{id}` removes the metadata record **and** the retained canonical frame together. |
| Retention disclosure | `GET /api/datasets/{id}/retention` lists exactly what is retained and what is discarded, so the operator can audit it without reading the source. |
| No raw-row logging | Logs contain run progress, never borrower rows |
| File validation | Type and 25 MB size limit before parsing |
| Safe errors | Structured messages, no stack traces exposed to clients |
| Path traversal guard | Plot endpoint restricted to the artifacts directory |
| Secrets | `.env.example` holds placeholders only; `.env` is git-ignored |
| External services | No borrower data is transmitted to any AI service by this codebase |

---

## 8. Regulatory position

FinTrust makes **no claim of compliance** with any law or regulation, including but not
limited to:

- FCRA and ECOA (United States)
- GDPR and the EU AI Act (European Union)
- India's DPDP Act and RBI lending/model-risk guidance
- Any local consumer-credit, anti-discrimination or data-protection regime

Requirements vary by jurisdiction, change over time, and depend on facts this prototype
does not model (product type, entity, borrower category, disclosure obligations,
adverse-action duties, automated-decision rules, record-keeping). Deploying any
credit-decision system requires qualified legal, risk and data-protection review.

---

## 9. Recommended review checklist before any real use

- [ ] Replace demonstration data with an authorised, representative dataset
- [ ] Obtain independent statistical validation and out-of-time testing
- [ ] Conduct a fairness audit with lawfully held group labels
- [ ] Document adverse-action reason logic and borrower-facing explanations
- [ ] Establish human-review staffing, escalation and appeal channels
- [ ] Implement drift, performance and calibration monitoring
- [ ] Complete model-risk governance and sign-off
- [ ] Complete legal, privacy and data-protection review
- [ ] Obtain regulator engagement where required

FinTrust implements none of these; it is a starting point for learning, not a finished
lending system.

---

## 10. Reporting problems

This is a portfolio artefact. If you believe something in it is misleading or unsafe,
treat that as a defect: open an issue describing the concern rather than deploying it.

**Made by Mohamid Kasmani**
