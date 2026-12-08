# Portfolio Analytics Dashboard — Design & Data Notes

**FinTrust — Automated Credit Risk & Loan Default Prediction Engine**
Growfinix Machine Learning Internship, Task 1
**Made by Mohamid Kasmani**

This document covers the portfolio analytics surface added at `/analytics`: what it
computes, where every number comes from, and the decisions taken where the requested
design could not be satisfied honestly by the available data.

---

## 1. What this dashboard is

A purpose-built analytics page layered onto the existing FinTrust application. It is not
a replacement for the existing screens — Overview, Dataset Studio, Feature Lab, Model
Training, Model Comparison, Threshold & Calibration, Risk Assessment, Explainability,
Responsible AI and Documentation are all unchanged and still reachable.

**Layout** follows the requested reference structure:

| Region | Content |
|---|---|
| Left rail (248 px, sticky) | Dataset, model run, outcome, risk-band, availability, search, apply/clear |
| KPI row | Six cards with icon, value, label, subtitle and accent bar |
| Chart grid | Eight analytical panels in a 2/1 and 3/2 column rhythm |
| Borrower table | Server-paginated, sortable, searchable, exportable |
| Provenance card | How the figures are produced |

**Theme** is FinTrust's existing light canvas (`#f7f8fa`), white surfaces, navy type
(`#0f2740`) and teal accent (`#0e7c86`), with restrained amber/coral for risk. No dark
background was introduced. Typography, spacing, card radius and badge styling reuse the
existing design tokens in `src/styles.css`.

---

## 2. Data integration — the core requirement

### 2.1 The constraint that shaped the design

The existing project has a deliberate privacy posture (`docs/SECURITY.md`,
`backend/app/services/privacy.py`): **no individual borrower record is returned by any
endpoint.** The dataset preview returns column names and dtypes only; `tests/test_privacy.py`
asserts that sentinel personal data never appears in any response.

A dashboard of this kind would normally fetch the frame into the browser and aggregate
client-side. **That would have broken the privacy guarantee.** So aggregation happens
server-side and only summaries cross the wire.

Measured: scoring 30,000 records takes ~110 ms; the complete aggregate payload is **7.6 KB**.

### 2.2 New endpoints

| Endpoint | Purpose |
|---|---|
| `GET /api/analytics/{dataset_id}` | Full aggregate payload. Optional `run_id`. |
| `GET /api/analytics/{dataset_id}/borrowers` | One page of scored records, filtered/sorted server-side. |

Both return **409 with structured instructions** when the dataset's canonical file is
missing (the historical UCI case) and **404** for unknown dataset or run. This reuses the
availability contract documented in `README.md`.

### 2.3 New backend module

`backend/app/ml/analytics.py` — pure aggregation functions:

- `derive_metrics(df)` — attaches utilization, outstanding balance, delinquency severity
  and (only if possible) DTI.
- `metric_availability(df)` — returns which metrics exist **and a plain-English reason
  for each one that does not**.
- `build_analytics(...)` — the payload: KPIs, risk segments, financial quartile segments,
  probability histogram, delinquency summary, repayment behaviour, histograms.

`backend/app/api/analytics.py` — routing, parameter validation, pagination, privacy-shaped
row projection.

### 2.4 What the browser never receives

The borrower endpoint returns exactly eight fields:

```
borrower_ref, probability, risk_band, actual_outcome,
utilization, dti, outstanding_balance, delinq_max
```

No `income`, no `credit_limit`, no `bill_amt_*`, no `target`, no file path. `borrower_ref`
is a positional pseudonym (`FT-000123`), not a stored identifier. A test asserts the field
set exactly, so a future column cannot leak in silently.

---

## 3. Metric definitions and availability

Every figure is computed from the dataset's canonical frame by the run's champion model.
No value is hardcoded, interpolated, or taken from a mock.

| KPI | Definition | Historical (UCI) | Synthetic |
|---|---|---|---|
| Total borrowers | row count | 30,000 | 3,000 |
| Actual default rate | mean of `target` | 22.1% | 21.9% |
| Actual non-default rate | 1 − that | 77.9% | 78.1% |
| Average DTI | mean(`monthly_debt` ÷ `income`) | **Not available** | 18.9% |
| Average utilization | mean(balance ÷ `credit_limit`), clipped at 0 | 42.4% | 44.5% |
| Avg outstanding balance | mean of available statement balances | 44,977 | 6,122 |

### 3.1 The DTI decision

The requested design lists DTI as a KPI. **The UCI credit-card dataset contains no income
column** — it records limits, statement balances, payments and repayment status only.
DTI is therefore mathematically impossible on the dataset that carries the real trained
model.

Two options existed:

1. Approximate DTI with a proxy (e.g. payment-to-balance) and label it "DTI".
2. Report it as unavailable with the reason.

**Option 2 was taken.** The card renders "Not available" with the subtitle "Not in this
dataset", the segment tab is disabled, and the rail lists the metric greyed out with
"needs income column". On the synthetic dataset — which does have `income` — DTI appears
normally at 18.9%. A test (`test_missing_dti_is_reported_not_fabricated`) pins this.

Reporting a fabricated DTI would have been the single most misleading thing this dashboard
could do, because DTI is the figure a credit reviewer would scrutinise first.

### 3.2 Utilization on the historical data

The model's own definition is `revolving_balance ÷ credit_limit`. The UCI frame has no
`revolving_balance`, so utilization is `bill_amt_1 ÷ credit_limit` — the latest statement's
balance against the limit. This is **labelled as such** in the KPI subtitle
("bill_amt_1 / credit_limit (latest statement)") and in the provenance card, because it is
a debt-to-limit ratio, not revolving utilization.

Negative statement balances (credit balances) are clipped to zero — a credit balance is
zero utilization, not negative utilization. `test_utilization_never_negative` pins it.

### 3.3 Risk bands

Bands use the model's documented thresholds from `app/ml/predict.py::risk_band`:

| Band | PD range |
|---|---|
| Low | < 15% |
| Moderate | 15–30% |
| Elevated | 30–50% |
| High | ≥ 50% |

`test_risk_bands_match_model_definition` asserts the dashboard's copy of the thresholds
equals the model's, so the two can never drift.

Observed on the historical data — the ranking behaves as a risk model should:

| Band | Borrowers | Actual default rate | Mean predicted PD |
|---|---|---|---|
| Low | 16,131 | 8.8% | 9.8% |
| Moderate | 6,422 | 20.5% | 19.3% |
| Elevated | 3,581 | 36.5% | 36.5% |
| High | 3,866 | 67.1% | 65.5% |

---

## 4. Chart-by-chart mapping

Every requested chart was implemented against real endpoints. Two requested metrics had
no supporting data and were handled explicitly rather than faked.

| Requested | Delivered | Source |
|---|---|---|
| A. Portfolio overview | Composition by risk band: borrower counts (bars) + mean predicted PD (line) | `/api/analytics` → `risk_segments` |
| B. Default rate by risk segment | Actual default rate per band, count in tooltip | same |
| C. Default vs non-default | Donut with counts, percentages, centre total, interactive tooltip | `default_split` |
| D. Credit risk by financial segment | Tabbed quartile bars: Utilization / DTI / Balance / Delinquency. Unavailable tabs disabled with reason. | `financial_segments` |
| E. Model performance | Grouped bars ROC-AUC, PR-AUC, Precision, Recall, F1 + full metric table + radar | `/api/models` (saved evaluation) |
| F. Risk probability distribution | 10-bin histogram of model PD, split by actual outcome | `probability_distribution` |
| G. SHAP feature importance | Horizontal mean\|SHAP\| bars from the run's stored explanations | `/api/models/{run}/shap/global` |
| H. Delinquency & behaviour | Never-late vs ever-late default rate + 4-stat strip + repayment coverage panel | `delinquency`, `repayment` |
| — | Predicted vs observed calibration across deciles | `probability_distribution` |

### 4.1 "Portfolio-level financial summaries" — partially declined

The reference screenshot shows portfolio aggregates such as total exposure and interest
income. **The UCI dataset has no interest rate, no loan term, and no loan amount**, and the
currency is NT dollars from a 2005 Taiwanese card portfolio. Summing statement balances and
presenting the result as "total portfolio exposure" would invent a portfolio that does not
exist.

What was delivered instead: mean outstanding balance (nominal, dataset currency, labelled
as such), repayment coverage, and delinquency distribution — all genuinely computable.
The provenance card states: *"Balances and limits are in the dataset's own currency…
reported as nominal amounts, not converted."*

### 4.2 Model comparison scope

`/api/models` returns evaluation metrics for all three models, so the comparison chart and
table show all three. **Predicted probabilities, however, come only from each run's
champion bundle**, because `train.py` persists only the champion artifact. The card states:
*"Non-champion rows come from the saved evaluation report — only the champion artifact is
persisted for rescoring."* The UI does not imply that Random Forest probabilities were
recomputed.

---

## 5. Filters — all functional

| Control | Behaviour | Verified |
|---|---|---|
| Dataset | Refetches analytics, rescores every chart and the table | 30,000 → 3,000 records |
| Model run | Refetches with `?run_id=`, switches SHAP source | dropdown lists completed runs |
| Actual outcome | All / Defaulted / Repaid → table filter | 6,636 of 30,000 |
| Risk band | Multi-select checkboxes with live counts | High → 3,866; +Elevated → 7,447 |
| Search | Pseudonymous ref lookup | FT-000123 → 1 row |
| Financial metric availability | Read-only status list with reasons | DTI greyed on UCI, green on synthetic |
| Apply filters | Re-requests analytics | |
| Clear all | Resets bands, outcome, search, run (disabled when nothing set) | back to 30,000 |
| Table sort | Click any of 8 columns, toggles asc/desc | 0.1% ↔ 99.9% verified |
| Pagination | First/Prev/Next/Last + 10/25/50/100 rows | first→next changes ref |
| Row selection | Per-row and select-all-on-page, live count | "1 selected" |
| CSV export | Page or full filtered set, derived fields only | 25 rows, all High band |

**Design decision on filter scope.** Dataset and run change rescore all charts, because
they change which model and data the aggregates describe. Band/outcome/search filter the
borrower table, not the KPIs — recomputing portfolio KPIs over a user-selected subset would
mean "average DTI of high-risk borrowers I chose", which is a different statistic and would
be misread as portfolio health. The rail states this explicitly.

---

## 6. Bugs found and fixed during this work

| # | Bug | Impact | Fix |
|---|---|---|---|
| 1 | `mean_probability` per bin used `bucket.mean()` on a **boolean mask** | Every bin reported 1.0, so the calibration chart showed predicted PD *falling to zero* as observed default rose — looking like a broken model | Index `probs[bucket]`; test added |
| 2 | Provenance read `is_synthetic` from the **run manifest** | The synthetic dataset was labelled "Observed public dataset — Taiwan 2005" | Read from the dataset record; `test_provenance_describes_the_dataset_not_the_run` |
| 3 | Negative statement balances produced **negative utilization** | Impossible figure in a KPI | Clip at 0 |
| 4 | "Predicted default rate" inside a risk band is **tautological** (bands are cut on PD) | Meaningless 0/1 column | Removed; mean PD shown instead |
| 5 | Isotonic calibration outputs exactly 0.0 and 1.0 | Table showed "100% certainty" | Clipped to 0.1–99.9% for display, matching the prediction API; note disclosed |
| 6 | Empty probability deciles plotted as zero | Drew a false declining line | Empty bins excluded |
| 7 | 409 handling matched on message text | Unavailable-dataset state fell through to a generic error | Keyed on the structured `error` code |
| 8 | Missing `math` import | Borrower endpoint 500 | Imported |
| 9 | Radar fills overlapped into mud | Unreadable comparison | Outline-only series |

---

## 7. Preservation

Untouched, verified by the full suite and by rendering all 11 pages:

- Logistic Regression, Random Forest, XGBoost implementations
- SHAP global and local computation
- Optuna tuning
- Model artifacts (`6f3679cd4b78_xgboost.joblib`, `c50f4932f789_logistic_regression.joblib`)
- Calibration logic (isotonic, `FrozenEstimator`)
- Historical dataset workflow and availability gating
- Evaluation methodology (single held-out test evaluation)
- Every pre-existing page and route

No new frontend dependency was added — charts use the existing `recharts`; styling extends
the existing `styles.css`; data access extends the existing `src/api.ts` service layer.

---

## 8. Known limitations

Stated here and in the UI itself, not buried:

- **The model was trained on credit-card repayment data**, not loan origination. Metrics
  do not transfer to loan default.
- **DTI is unavailable on the flagship dataset.** It is shown as unavailable, never
  proxied.
- **Only champion bundles are persisted**, so non-champion models cannot rescore records.
- **The API has no authentication** (`docs/SECURITY.md`). This dashboard must not be
  exposed publicly as-is.
- **Docker and GitHub Actions remain unexecuted.**
- **Gemini and ChatGPT collaboration evidence remains pending.**
