# Portfolio Analytics Dashboard — Test Report

**Date:** 2026-12-08
**Scope:** Redesigned `/analytics` dashboard, its two new endpoints, and regression
of the whole existing suite.
**Package:** `FinTrust_Growfinix_Task1_Mohamid_Kasmani.zip` — 161 files, 7.52 MB
**Environment:** Python 3.13.18, Node 20.20.2, scikit-learn 1.6.1, xgboost 3.4.1,
shap 0.54.1, Chromium (headless) via Playwright.

Everything below was executed. Nothing is projected.

---

## 1. Backend suite

```
cd backend && python -m pytest tests/ -p no:warnings
```

```text
147 passed, 1 xfailed in 9.40s
```

| File | Tests | Δ |
|---|---|---|
| `test_analytics.py` | **20** | **new** |
| `test_availability.py` | 16 | |
| `test_feature_engineering.py` | 17 | |
| `test_ml_pipeline.py` | 13 | |
| `test_privacy.py` | 12 | |
| `test_artifacts.py` | 11 | |
| `test_validation.py` | 10 | |
| `test_api.py` | 8 | |
| `test_calibration.py` | 8 | |
| `test_historical_ingestion.py` | 8 | |
| `test_run_metadata.py` | 8 | |
| `test_static_serving.py` | 7 | |
| `test_reproducibility.py` | 5 | |
| `test_security_posture.py` | 5 (+1 xfail) | |
| **Total collected** | **148** → 147 passed + 1 xfailed | +20 |

The single `xfail` is the pre-existing, deliberate documentation of an unauthenticated
destructive endpoint. Unchanged.

### 1.1 What `test_analytics.py` covers

| Test | Asserts |
|---|---|
| `test_risk_bands_match_model_definition` | Dashboard thresholds == `app.ml.predict.risk_band` |
| `test_risk_band_boundaries` | Exact behaviour at 0.15 / 0.30 / 0.50 |
| `test_kpis_match_independent_recomputation` | Each KPI equals a fresh pandas computation |
| `test_segments_and_histogram_cover_every_row` | No record dropped or double-counted |
| `test_segment_counts_match_band_assignment` | Band membership recomputed from raw PD |
| `test_utilization_never_negative` | Credit balances clip to 0 |
| `test_probabilities_are_clipped_for_display` | 0.0/1.0 → 0.001/0.999, count disclosed |
| `test_missing_dti_is_reported_not_fabricated` | No income ⇒ DTI unavailable, not proxied |
| `test_dti_present_when_income_exists` | Income present ⇒ DTI = 0.30 exactly |
| `test_length_mismatch_is_rejected` | Probability vector must match row count |
| `test_metric_availability_reasons_are_populated` | Every absent metric has a reason |
| `test_analytics_endpoint_returns_aggregates` | Live endpoint shape |
| `test_analytics_unknown_dataset_404` | 404 |
| `test_analytics_unknown_run_404` | 404 |
| `test_borrowers_endpoint_pages_and_filters` | Paging, band filter, 400 on bad band |
| `test_borrowers_endpoint_never_returns_raw_inputs` | Exactly 8 derived fields |
| `test_borrowers_sorting_is_honoured` | Descending order respected |
| `test_provenance_describes_the_dataset_not_the_run` | Synthetic ≠ "Taiwan 2005" |
| `test_bin_mean_probability_is_a_probability_not_a_proportion` | The mask-mean regression |
| `test_binned_predicted_rate_tracks_observed_on_separable_data` | Monotone bins |

The endpoint tests **train a real run in-fixture** (`n_trials=1`) rather than borrowing the
shipped artifacts, because the test DB is isolated. No skips.

---

## 2. Frontend toolchain

| Check | Command | Result |
|---|---|---|
| Lint | `npm run lint` | **0 errors, 0 warnings** (`--max-warnings 0`) |
| Types | `npx tsc -b` | **0 errors** |
| Build | `npm run build` | **success, 3.42 s** |

The dashboard is code-split into its own chunk: `PortfolioDashboard-bko5xRjV.js`
**76.5 kB / 19.5 kB gzip**, loaded only when `/analytics` is visited. All other pages keep
their existing chunk sizes.

---

## 3. API verification

`GET /api/analytics/1214cdfec8` (30,000 records):

| Measure | Result |
|---|---|
| Status | 200 |
| Response time | **324 ms** (includes 30k-row scoring) |
| Payload size | **7,624 bytes** |
| Raw rows in payload | **none** |

### 3.1 KPI values verified against independent recomputation

Recomputed directly from the CSV with pandas, compared to what the API returned:

| KPI | Independent | API | |
|---|---|---|---|
| Total borrowers | 30000 | 30000 | pass |
| Default rate | 0.2212 | 0.2212 | pass |
| Non-default rate | 0.7788 | 0.7788 | pass |
| Avg utilization | 0.4239 | 0.4239 | pass |
| Avg outstanding balance | 44976.9452 | 44976.9452 | pass |
| Risk segments sum to total | 30000 | 30000 | pass |
| Histogram bins sum to total | 30000 | 30000 | pass |
| Band Low / Moderate / Elevated / High | 16131 / 6422 / 3581 / 3866 | identical | pass |

### 3.2 KPI values verified as rendered in the browser

Backend JSON vs the actual DOM text of the six cards:

```
PASS  Total borrowers           ui=        30,000  backend=        30,000
PASS  Actual default rate       ui=         22.1%  backend=         22.1%
PASS  Actual non-default rate   ui=         77.9%  backend=         77.9%
PASS  Average DTI               ui= Not available  backend= Not available
PASS  Average utilization       ui=         42.4%  backend=         42.4%
PASS  Avg outstanding balance   ui=        44,977  backend=        44,977
```

### 3.3 Model comparison verified against the saved evaluation report

Dashboard table vs `artifacts/reports/6f3679cd4b78_manifest.json` — **15/15 exact**:

| Model | ROC | PR | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.739 | 0.495 | 44.9% | 59.5% | 51.2% |
| Random Forest | 0.769 | 0.544 | 48.6% | 59.5% | 53.5% |
| XGBoost (champion) | 0.771 | 0.550 | 46.1% | 62.8% | 53.2% |

### 3.4 SHAP verified against stored explanations

`/api/models/6f3679cd4b78/shap/global` → `delinq_max` mean|SHAP| **0.3067** is the dominant
bar (drawn in coral as the top feature); `delinq_streak` 0.1237, `delinq_mean` 0.1479,
`bill_volatility` 0.1113 all appear at their stored magnitudes. No SHAP value is computed
or invented in the browser.

---

## 4. Interaction tests — 20/20

Executed with Playwright against the running app.

```
PASS  table loads records               30,000 matching of 30,000 records
PASS  band filter changes total         3,866 matching of 30,000 records
PASS  band filter: only High rows       {'High'}
PASS  filter marked active
PASS  stacked bands accumulate          7,447 matching of 30,000 records
PASS  clear all resets                  30,000 matching of 30,000 records
PASS  outcome filter: defaulted only    6,636 matching of 30,000 records
PASS  outcome filter rows agree         {'Default'}
PASS  search narrows to one             1 matching of 30,000 records
PASS  search returns right row          FT-000123
PASS  sort toggles to ascending         first=0.1 last=1.6
PASS  sort toggles to descending        first=99.9
PASS  pagination advances               FT-000863 -> FT-011740
PASS  row selection registers           1 selected
PASS  segment tab switches
PASS  DTI tab disabled on this dataset
PASS  dataset switch rescores           3,000 records · scored by XGBoost
PASS  KPIs update on dataset switch     ['3,000', '21.9%', '78.1%']
PASS  DTI tab enabled on synthetic
PASS  no console errors                 []

RESULT: 20/20 checks passed
```

---

## 5. CSV export

| Check | Result |
|---|---|
| File produced | `fintrust-borrowers-1214cdfec8-page-....csv` |
| Header | `borrower_ref, probability, risk_band, actual_outcome, utilization, dti, outstanding_balance, delinq_max` |
| Columns are exactly the derived set | **yes** |
| Rows | 25 (one page) |
| Filter honoured | all exported rows High band under a High filter |
| PII fields present (`name`, `email`, `phone`, `ssn`, `passport`, `address`) | **none** |
| Raw model inputs present (`income`, `credit_limit`, `bill_amt_*`) | **none** |
| Confirmation banner shown | yes |

---

## 6. Empty and error states

| Scenario | Expected | Result |
|---|---|---|
| Search with no match | "No records match these filters." | pass |
| Backend 500 | Error panel + Retry button | pass |
| 409 dataset unavailable | "This dataset cannot be analysed" + instructions + link | pass |
| 409 bundle unavailable | "This run cannot rescore records" | pass (distinct copy) |
| Dataset with no income | DTI card "Not available", tab disabled, rail greyed | pass |
| Dataset with no target | Donut + outcome filter disabled with reason | covered by unit test |

---

## 7. Responsiveness

| Viewport | Horizontal overflow | KPI columns | Chart cards | Console errors |
|---|---|---|---|---|
| 1600 × 1100 desktop | 0 px | 6 | 11 | 0 |
| 900 × 1200 tablet | 0 px | 3 | 11 | 0 |
| 390 × 844 mobile | 1 px | 2 | 11 | 0 |

The 1 px at 390 is a sub-pixel rounding artefact, not a scrolling break — the page does not
scroll horizontally. Rail collapses above the content below 1180 px; charts stack below
900 px; KPI cards go 2-up below 640 px. The existing bottom-nav appears on mobile.

---

## 8. Regression: every page still renders

All 11 routes loaded at 1600 × 1100 with console-error capture:

```
OK  /               OK  /analytics     OK  /dataset      OK  /features
OK  /training       OK  /comparison    OK  /threshold    OK  /risk
OK  /explainability OK  /responsible   OK  /about
failing pages: none
```

Each shows `Model ready · xgboost` — the shared health check still works.

---

## 9. Performance

| Measure | Result |
|---|---|
| Score 30,000 rows | ~110 ms |
| Full analytics request (30k) | 324 ms end-to-end |
| Analytics payload | 7.6 KB |
| Table page (25 rows) | one request, server-filtered |
| Dashboard chunk | 76.5 kB (19.5 kB gzip), lazy |
| Chart data to browser | aggregated only — never raw records |

Aggregation is server-side, so the browser holds a 7.6 KB summary rather than 30,000 rows.
Pagination means the client only ever receives the page it displays.

---

## 10. Not verified / not claimed

| Item | Status |
|---|---|
| Docker build / compose | **NOT EXECUTED** — no daemon available |
| GitHub Actions CI | **NOT EXECUTED** |
| Public deployment | **NOT ATTEMPTED** — API still unauthenticated |
| Gemini / ChatGPT review | **PENDING USER ACTION** |
| Compatibility outside the pinned lockfile | **NOT TESTED** |
| Group fairness audit | **DELIBERATELY OMITTED** — protected attributes excluded |
