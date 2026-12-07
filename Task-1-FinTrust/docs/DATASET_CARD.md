# Dataset Card

## 1. Datasets available to FinTrust

FinTrust is dataset-agnostic. It ships three ways to obtain data; all three pass through
the same validation, mapping and profiling pipeline.

| # | Dataset | Status | Real or synthetic | Verified run |
|---|---|---|---|---|
| 1 | Seeded synthetic credit demo | Default; bundled | **SYNTHETIC** | `c50f4932f789` |
| 2 | UCI "Default of Credit Card Clients" | **EXECUTED** — downloaded, parsed, trained, evaluated | **Real public dataset** | `6f3679cd4b78` |
| 3 | User-supplied CSV | Optional; upload | Depends on source | covered by tests |

---

## 2. Dataset 1 — Synthetic credit demonstration data

### Identity

| Field | Value |
|---|---|
| File | `data/sample/synthetic_credit_demo.csv` |
| Generator | `backend/app/ml/data_ingestion.py::generate_synthetic_credit_data` |
| CLI | `python scripts/generate_demo_data.py --rows 3000 --seed 42` |
| Rows | 3,000 (default) |
| Columns | 25 |
| Default rate | ≈ 22% |
| Label | `SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA` (in file header docs and every UI surface) |

### Target

`target` ∈ {0, 1}. 1 = simulated default. Generated from a latent risk variable plus
delinquency, utilisation and debt-burden contributions, passed through a logistic
function so the label has a real relationship with the predictors (unlike random labels).

### Columns

| Column | Type | Meaning |
|---|---|---|
| `record_id` | string | `SYN-000000` … pseudonymous, never a predictor |
| `income` | float | synthetic income |
| `monthly_debt` | float | synthetic recurring debt obligations |
| `credit_limit` | float | synthetic available credit |
| `revolving_balance` | float | synthetic outstanding revolving balance |
| `delinq_0..6` | int | synthetic repayment status, 0 = on time, higher = more severe |
| `bill_amt_1..6` | float | synthetic monthly statement amounts |
| `pay_amt_1..6` | float | synthetic monthly payments |
| `target` | int | 0/1 default label |

### Generation process (summary)

1. Latent risk ~ N(0, 1) per record.
2. Income ~ log-normal, credit limit proportional to income, debt and balance scaled by
   risk.
3. Seven delinquency periods drawn with a risk-dependent late probability; severe
   statuses sampled for a subset.
4. Six bill/payment periods; payment ratio decreases with latent risk.
5. Default label sampled from a logistic function of risk, recent delinquency,
   utilisation and DTI, with the intercept calibrated toward a 22% target rate.

### Intended use and limitations

- **Use:** demonstrating the full pipeline, UI and explainability workflow without
  personal data; teaching model comparison and overfitting diagnostics.
- **Do not use:** as evidence of real credit-model performance, for lending decisions, or
  for benchmarking against published credit-scoring results.
- Because the label comes from a known formula, metrics reflect that formula — a real
  model would face far messier signal.

---

## 3. Dataset 2 — UCI "Default of Credit Card Clients" (optional)

| Field | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset 350 |
| URL | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| Original authors | I-Cheng Yeh and Che-hui Lien (2009) |
| Records | 30,000 |
| Population | Credit-card clients in Taiwan |
| Collection period | April–September 2005 |
| Target | `default payment next month` (1 = default) |

### What this dataset is — and is not

It is **credit-card repayment behaviour with a next-month default label**. It is **not**
loan-origination data, not a comprehensive credit-bureau extract, and not current. Results
trained on it do **not** directly generalise to loan default, and any claim that they do
would be a serious misrepresentation.

Known structural properties worth reviewing before use:

- No income, employment, loan amount, term or interest rate → DTI and loan features are
  not computable; FinTrust emits them as missing and reports them as unavailable.
- Includes demographics (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`). **FinTrust excludes these
  from predictors** by default.
- Repayment-status columns (`PAY_0`, `PAY_2..PAY_6`) are ordinal but not uniformly spaced.
- Extreme class imbalance relative to loan books (~22% positives).

### Licence and terms

The UCI repository distributes this dataset for research and educational use. Terms are
governed by UCI's repository policy and the original paper; **verify the current licence
at the source before redistribution**. FinTrust does not bundle this dataset and does not
assert any licence on the user's behalf.

### Access path in FinTrust

1. **CLI (used for the documented run):**
   ```bash
   python scripts/train_historical.py \
       --workbook data/historical/uci_credit_default.xls --trials 12 --seed 42
   # or let it download the archive itself:
   python scripts/train_historical.py --download --trials 12 --seed 42
   ```
2. **Manual upload:** download the file yourself, then upload it via **Dataset Studio**.
   Column aliases (`LIMIT_BAL`, `PAY_0`, `BILL_AMT1`, `PAY_AMT1`,
   `default payment next month`) are recognised automatically.
3. **Automatic fetch:** `fetch_uci_dataset()` downloads the ZIP and extracts the
   workbook. If the network or source is unavailable it raises an explicit error — it
   never silently substitutes data.

### Excel parsing requirement (important)

The published workbook has a **title row above the real header**, so a naive
`pd.read_excel(path)` returns columns named `X1..X23` and treats the actual header as a
data row. FinTrust reads it with:

```python
pd.read_excel(path, header=1, engine="xlrd")   # .xls  -> xlrd >= 2.0
```

`xlrd>=2.0` and `openpyxl>=3.1` are declared dependencies. The behaviour is pinned by
`backend/tests/test_historical_ingestion.py` (8 tests, including one that asserts the
naive read *would* produce `X*` columns, so the bug cannot silently return).

### Column mapping applied

| Original column | Canonical name | Used as predictor |
|---|---|---|
| `LIMIT_BAL` | `credit_limit` | yes |
| `PAY_0`, `PAY_2`…`PAY_6` | `delinq_0` … `delinq_5` | yes |
| `BILL_AMT1`…`BILL_AMT6` | `bill_amt_1` … `bill_amt_6` | yes |
| `PAY_AMT1`…`PAY_AMT6` | `pay_amt_1` … `pay_amt_6` | yes |
| `default payment next month` | `target` | label |
| `ID` | — | **dropped** (personal identifier) |
| `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | — | **dropped** (demographics) |

20 columns survive mapping; 5 are excluded (`ID` + 4 demographics), recorded in
`n_sensitive_dropped` and reported to the client by name only.

### Executed result on this dataset (run `6f3679cd4b78`)

| Item | Value |
|---|---|
| Rows loaded | 30,000 × 25 |
| Default rate | 0.2212 |
| Split | train 19,200 / validation 4,800 / test 6,000 |
| Champion | XGBoost (validation PR-AUC 0.542) |
| Test PR-AUC | **0.5504** |
| Test ROC-AUC | **0.7707** |
| Calibrated Brier | 0.1830 → **0.1363** |
| Manifest origin | `historical_public`, `is_synthetic: false` |

Reproduce with the CLI command above. The full manifest is
`artifacts/reports/6f3679cd4b78_manifest.json`.

---

## 4. Dataset 3 — User-supplied CSV

### Requirements

- UTF-8 CSV, ≤ 25 MB.
- A **binary** target column, with 1 meaning default. Recognised aliases:
  `target`, `default`, `label`, `y`, `bad`, `is_default`, `defaulted`,
  `default.payment.next.month`, `default_payment`, `default_payment_next_month`.
- At least 50 rows and at least 3 examples of the minority class.

### Optional fields (enable more features)

`income`, `monthly_debt`, `credit_limit`/`LIMIT_BAL`, `revolving_balance`,
`delinq_0..6`/`PAY_0..PAY_6`, `bill_amt_1..6`/`BILL_AMT1..6`,
`pay_amt_1..6`/`PAY_AMT1..6`, `loan_amount`, `loan_term_months`, `interest_rate`.

### Automatically excluded

`record_id` and any column whose name matches a demographic/sensitive pattern
(`sex`, `gender`, `age`, `education`, `marriage`, `race`, `ethnicity`, `religion`,
`caste`, `name`, `email`, `phone`, `address`, `ssn`, `date_of_birth`, `dob`).

### Validation performed

| Check | Severity | Behaviour |
|---|---|---|
| File is `.csv` and parses | Error | 422 |
| Non-empty | Error | 422 |
| Duplicate column names | Error | 422 |
| Target present | Error | 422 + preview-only guidance |
| Target binary 0/1 | Error | 422 |
| Both classes present | Error | 422 |
| < 50 rows | Warning | accepted, flagged |
| < 10 positives | Warning | accepted, flagged as unstable |
| Column > 60% missing | Warning | accepted, flagged |
| Negative income / limit | Warning | flagged, values never altered |
| Duplicate rows | Warning | flagged, rows never silently dropped |
| Unique ID column | Warning | excluded from predictors |
| Demographics found | Warning | excluded from predictors |

---

## 5. Privacy

- No real borrower personal data is required or bundled.
- The synthetic dataset contains no personal information.
- **The metadata store (SQLite) keeps no raw uploaded rows.** It stores aggregates only:
  row/column counts, an allow-listed statistical profile, a content fingerprint, and a
  preview that names columns and dtypes but never returns a value.
- **A canonical borrower-level numeric frame IS retained on disk** at
  `artifacts/logs/dataset_<dataset_id>.csv`. This is deliberate: training, retraining and
  auditing all require the actual rows. Before it is written, the pipeline drops the
  personal identifier (`record_id` / `ID`) and every demographic column, so the retained
  file holds repayment and financial features plus the target only.
- **This retained frame is the sensitive artifact.** Treat it as borrower-level data if
  the upload was real. It is deleted together with the metadata record by
  `DELETE /api/datasets/{id}`, and `GET /api/datasets/{id}/retention` reports its status.
- One derivative of the frame is also retained: the SHAP background sample held inside
  each `.joblib` bundle — a 100–200 row matrix of **engineered numeric features only**,
  containing no identifiers and no demographic columns.
- Prediction payloads store feature values, never identifiers.
- No data is sent to any external AI service by this codebase.

## 6. Provenance record per run

Every training run writes to its manifest:

- dataset id, name and source flag (synthetic / upload)
- row and column counts
- SHA-256 fingerprint (shape + first 100 rows)
- column mapping used
- split sizes and per-split default rates
- class weights derived from training rows
- seed, trial count, model parameters
- timestamp and duration

This makes any reported metric traceable to the exact data and configuration that
produced it.
