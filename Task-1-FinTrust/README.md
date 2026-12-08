# FinTrust — Credit Risk & Loan Default Prediction Engine

**Made by Mohamid Kasmani**

An end-to-end, reproducible machine-learning system for estimating borrower default
probability, comparing classifiers honestly, tuning hyperparameters with Optuna, and
explaining individual predictions with SHAP — wrapped in a professional risk-analytics
dashboard.

> **Educational prototype.** FinTrust is a decision-support demonstration built for the
> Growfinix internship. It is **not** a credit bureau, lender, or validated underwriting
> system, and it must **never** be used to approve, reject, or deny a person's credit.
> Every model output requires qualified human review and jurisdiction-specific legal
> assessment.

---

## 1. Internship context

| | |
|---|---|
| **Internship** | Growfinix 45-Day Internship Programme |
| **Task** | Task 1 (Days 1–7) — FinTrust: Automated Credit Risk & Loan Default Prediction Engine |
| **Objective** | Design an end-to-end ML system: algorithm selection, overfitting control, reproducible training pipelines, model optimisation, and explainable behaviour. |
| **Author** | Mohamid Kasmani |

---

## 2. What this project demonstrates

| Capability | Where it lives |
|---|---|
| Domain feature engineering (DTI, utilisation, delinquency aggregated + trend + streak, payment-to-bill, volatility) | `backend/app/ml/feature_engineering.py` |
| Flexible CSV ingestion with automatic column mapping + schema validation | `backend/app/ml/validation.py` |
| Privacy-safe data profiling | `backend/app/ml/profiling.py` |
| Leakage-safe stratified train/val/test splits | `backend/app/ml/splitting.py` |
| Three required models with cost-sensitive learning | `backend/app/ml/train.py` |
| Optuna hyperparameter search (PR-AUC objective, training-only CV) | `backend/app/ml/optimize.py` |
| Metrics, threshold/cost analysis, calibration curves | `backend/app/ml/evaluate.py` |
| Isotonic calibration fitted on validation only | `backend/app/ml/calibrate.py` |
| Global + per-record SHAP explanations | `backend/app/ml/explain.py` |
| FastAPI REST backend with background training jobs | `backend/app/` |
| React + TypeScript dashboard (10 pages) | `frontend/src/` |
| 148 automated backend tests | `backend/tests/` |

---

## 3. Verified results

Two runs are reported and **kept strictly separate**. Every number comes from an actual
executed training run; none are estimates.

### 3.1 Historical public dataset — genuine performance evidence

Trained on the real **UCI "Default of Credit Card Clients"** dataset (30,000 records,
22.1% default rate). Run `6f3679cd4b78`.

```bash
python scripts/train_historical.py \
    --workbook data/historical/uci_credit_default.xls --trials 12 --seed 42
```

| Model | Test PR-AUC | Test ROC-AUC | Recall @0.50 | Precision @0.50 |
|---|---|---|---|---|
| Logistic Regression | 0.4946 | 0.7388 | 0.595 | 0.449 |
| Random Forest | 0.5438 | 0.7687 | 0.595 | 0.486 |
| **XGBoost** (champion) | **0.5504** | **0.7707** | **0.628** | **0.461** |

**Calibration (champion, test set):** Brier **0.1830 → 0.1363** with isotonic
calibration fitted on the validation split only.

**What this does and does not show.** PR-AUC 0.55 against a 22% base rate is a real
~2.5× lift and matches the published literature on this dataset family. But this is
credit-card repayment behaviour from one institution in 2005 — it has no income,
employment, loan amount, term or interest rate. **It is not loan-origination data and
these numbers must not be presented as loan-default performance.**

### 3.2 Synthetic demonstration run — pipeline verification only

Run `c50f4932f789`, deterministic synthetic data (3,000 records, seed 42).

| Model | Test PR-AUC | Test ROC-AUC |
|---|---|---|
| **Logistic Regression** (champion) | **0.3697** | **0.6882** |
| Random Forest | 0.3022 | 0.6567 |
| XGBoost | 0.3033 | 0.6656 |

Because the label comes from a known generating formula, these numbers measure how well
the pipeline recovers that formula — **not** real-world credit performance. The Random
Forest's large train→validation overfitting gap is surfaced in the dashboard rather
than hidden.

**Selection rule (both runs):** highest validation PR-AUC; the test set is opened
exactly once, after selection.

---

## 4. Architecture

```mermaid
flowchart TB
    subgraph Browser
        UI["React + TypeScript dashboard<br/>Overview · Dataset · Features · Training<br/>Comparison · Risk · Explainability<br/>Threshold · Responsible AI · Docs"]
    end

    subgraph API["FastAPI backend (Python 3.13)"]
        DS["Dataset service<br/>validate · map · profile"]
        TR["Training job manager<br/>background thread"]
        MR["Model registry<br/>bundle + SHAP"]
        PR["Prediction service"]
    end

    subgraph ML["Scikit-Learn pipelines"]
        FE["FinancialFeatureTransformer<br/>19 engineered features"]
        PRE["Prune → Impute → Scale<br/>(fitted on training folds)"]
        MODELS["Logistic Regression<br/>Random Forest<br/>XGBoost"]
        OPT["Optuna<br/>PR-AUC · 3-fold CV"]
        SHAP["SHAP<br/>Tree / Linear explainers"]
    end

    DB[("SQLite metadata<br/>no raw PII")]
    ART[("artifacts/<br/>models · plots · reports · logs")]

    UI -- "same-origin /api/*<br/>(Vite proxy in dev)" --> API
    DS --> FE
    TR --> ML
    FE --> PRE --> MODELS
    OPT --> MODELS
    MODELS --> MR
    MR --> SHAP
    DS --> DB
    TR --> DB
    MR --> ART
    PR --> MR
```

Full detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## 5. Technology stack and rationale

| Layer | Choice | Why |
|---|---|---|
| Classification | **Scikit-Learn** Pipelines | Reproducible fit/transform semantics; preprocessing travels with the model. |
| Models | **Logistic Regression**, **Random Forest**, **XGBoost** | Required by the brief: interpretable baseline, non-linear bagging, non-linear boosting. |
| Tuning | **Optuna** (TPE sampler, seeded) | Efficient seeded search; optimises average precision under imbalance. |
| Explainability | **SHAP** (Tree / Linear explainers) | Exact game-theoretic attribution appropriate to each model family. |
| API | **FastAPI** + Pydantic v2 | Typed schemas, automatic OpenAPI, easy background jobs. |
| Frontend | **React 18 + TypeScript + Vite + Recharts** | Typed components, fast dev server, lightweight SVG charts. |
| Metadata | **SQLite** | Local, zero-infrastructure persistence of run/dataset records (no raw borrower rows). |

---

## 6. Dataset provenance and limitations

### 6.1 Synthetic demonstration data (default)

`data/sample/synthetic_credit_demo.csv` — 3,000 records generated by a **seeded
deterministic process** (`scripts/generate_demo_data.py`). Fields mirror the UCI
credit-card schema (credit limit, 7-period delinquency status, bill/payment amounts)
plus income and debt obligations so income-based features are computable.

**Every record is synthetic. No real borrower data is used at any point.**
Every screen displaying synthetic data carries the label
*SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA*.

Because the data is generated from a known formula, model performance reflects that
formula — not real-world credit risk.

### 6.2 UCI "Default of Credit Card Clients" — what it is and is not

A legitimate public dataset (Yeh & Lien, 2009; 30,000 records; Taiwan; April–September
2005), from the UCI Machine Learning Repository. It has been **actually downloaded,
parsed and trained on** — run `6f3679cd4b78`, champion XGBoost, test PR-AUC 0.5504.

**It is not credit-bureau data and it is not loan-origination data.** The distinction is
not pedantic — it determines what the metrics can legally and ethically be used to claim:

| | Real credit-**bureau** data | This UCI **credit-card** dataset |
|---|---|---|
| What it records | Credit accounts across many lenders, enquiries, public records | One bank's card clients' monthly statements and repayment status |
| Breadth | Multi-lender panel | Single institution, single country |
| Fields | Loan type, amount, term, rate, arrears history, utilisation | Credit limit, 6 months of bill/payment amounts, ordinal repayment status |
| Loan-origination fields | Present | **Absent** — no income, employment, loan amount, term or interest rate |
| Vintage | Current, refreshed | 2005, frozen |
| What it can support | Underwriting and origination modelling | **Behavioural** card-repayment modelling |

Consequences that are stated everywhere the results appear:

- DTI, loan-to-income and loan-term features are **not computable**. The pipeline emits
  them as missing and reports them as unavailable rather than inventing them.
- The target is *next-month card default*, not *loan default*.
- A model trained here would need complete redevelopment and validation before any
  origination use. **These metrics must not be presented as loan-default performance.**

The repository runs fully without the download. `scripts/train_historical.py --download`
fetches it; `app/ml/data_ingestion.py::fetch_uci_dataset` raises a clear error rather
than substituting synthetic data if the network is unavailable. The data itself is **not
redistributed in the submission ZIP** — UCI's licence is UCI's to grant.

Because of this, the historical dataset appears in the dashboard marked **Not trainable**:
its models, metrics, plots and SHAP values all ship and work, but retraining needs the file
restored first. The API says so explicitly with **HTTP 409** rather than failing obscurely —
see [Dataset availability](#dataset-availability) in the API reference.

### 6.3 Uploads

Any licensed CSV can be uploaded and mapped automatically. Required: a binary target
column (`default`, `target`, `label`, `default.payment.next.month`, …). Recognised
fields are mapped by alias; unmapped and demographic columns are reported and excluded.

Full detail: [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)

---

## 7. Quick start

### Prerequisites
Python 3.11–3.13 (built and verified on **3.13.18**), Node.js 18+, npm.

### Start both servers with one command

```bash
./scripts/dev.sh          # backend :8000 + dashboard :5173
./scripts/dev.sh --check  # report what is up/down without starting anything
```

> **Seeing "API unreachable" in the header?** That badge means the dashboard could not
> reach `GET /health`. The Vite dev server proxies `/health` and `/api/*` to
> `http://127.0.0.1:8000`, so the almost-always cause is that **the backend is not
> running**. Run `./scripts/dev.sh --check`; it prints which port is down and what the
> proxy returns. The dashboard retries every 4 s while disconnected and recovers on its
> own as soon as the API is back — no refresh needed.
>
> If the backend runs elsewhere, point the proxy at it:
> `FINTRUST_API_TARGET=http://host:port npm run dev`.

### macOS / Linux

The repository ships **trained model artifacts**. To load them, install the pinned
environment — not the loose ranges.

```bash
cd FinTrust

# 1. Backend — use the LOCKFILE so the shipped .joblib models load
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-lock.txt   # 54 exact pins, verified environment

# Verify the shipped models load in your environment before anything else:
cd backend && PYTHONPATH=. python -c "
import joblib
for n in ('6f3679cd4b78_xgboost','c50f4932f789_logistic_regression'):
    b = joblib.load(f'../artifacts/models/{n}.joblib')
    print(n, 'OK', b.is_calibrated, len(b.feature_names))
"
cd ..

# 2. Dashboard
cd frontend
npm ci                 # uses package-lock.json
npm run dev            # http://localhost:5173
```

Then start the API in a second terminal:

```bash
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Or skip the two-terminal dance entirely with `./scripts/dev.sh`, which starts both,
waits for the API to actually accept connections before launching Vite, and prints a
status summary.

The shipped artifacts give you a working app immediately. Retraining is only needed if
you want your own model:

```bash
python scripts/generate_demo_data.py --rows 3000 --seed 42
python scripts/train.py --rows 3000 --trials 12 --seed 42
```

> **`requirements.txt` vs `requirements-lock.txt`**
> `requirements-lock.txt` pins the exact versions that produced the shipped artifacts —
> use it to **load existing models**. `requirements.txt` carries compatible ranges and is
> intended for Docker/CI where a fresh resolution is fine. Mixing them up is the most
> likely cause of an artifact that will not load. See
> [`docs/MODEL_COMPATIBILITY.md`](docs/MODEL_COMPATIBILITY.md).

### Windows PowerShell

```powershell
cd FinTrust

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements-lock.txt    # pinned — required to load shipped models

# verify artifacts load
cd backend
$env:PYTHONPATH="."
python -c "import joblib; b=joblib.load('../artifacts/models/6f3679cd4b78_xgboost.joblib'); print('OK', b.is_calibrated)"
cd ..

# terminal 1
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000

# terminal 2
cd frontend
npm ci
npm run dev
```

Retraining (optional) uses `python scripts\train.py --rows 3000 --trials 12 --seed 42`.

### Production-style single origin

```bash
cd frontend && npm run build          # emits frontend/dist
cd ../backend && uvicorn app.main:app --host 0.0.0.0 --port 8000
# FastAPI serves the built dashboard at http://localhost:8000/
# Verified: / loads the app shell, /assets/*.js resolves, client-side routes
# (/responsible) fall back to index.html, and /health + /api/* stay JSON.
```

### Docker

```bash
docker compose up --build
# backend  → http://localhost:8000
# frontend → http://localhost:5173
```

### Tests

```bash
cd backend  && python -m pytest tests/ -q       # 148 tests
cd frontend && npm run lint                      # ESLint, 0 warnings
cd frontend && npx tsc -b && npm run build       # typecheck + production build
```

---

## 8. Using the dashboard

| Page | What it does |
|---|---|
| **Overview** | Live API status, dataset count, champion model, real test metrics, next steps. |
| **Portfolio Analytics** | The analytics dashboard: filter rail, six KPIs, eight chart panels (risk bands, outcome donut, financial segments, model comparison, PD distribution, SHAP, delinquency, calibration), and a server-paginated borrower table with CSV export. Every figure is aggregated server-side from the selected dataset scored by the selected run — see [`docs/DASHBOARD_REDESIGN.md`](docs/DASHBOARD_REDESIGN.md). |
| **Dataset Studio** | Generate synthetic data or upload CSV; view validation, mapping, profile, correlations, sample rows. |
| **Feature Lab** | Every engineered feature with formula, timing, source columns and caveats. |
| **Model Training** | Choose dataset, models, Optuna trials, seed, split sizes, calibration; watch live logs from the background job. |
| **Model Comparison** | Test metrics table, PR/ROC curves per model, overfitting diagnostics, selection rationale. |
| **Risk Assessment** | Load a pseudonymous record or type values → probability, risk band, threshold context, then SHAP waterfall. |
| **Explainability** | Global SHAP bar chart, beeswarm summary image, ranked feature table with reading guidance. |
| **Threshold & Calibration** | Interactive cost sliders, threshold sweep, reliability curve, full threshold table. |
| **Responsible AI** | Protected-attribute policy, proxy risk, dataset bias, human-review workflow, legal limits. |
| **Documentation** | Architecture, stack, model card, provenance, API list, attribution. |

---

## 9. Column mapping reference

Canonical fields consumed by the feature engine (aliases are case-insensitive):

| Canonical | Example aliases | Used by |
|---|---|---|
| `target` | `default`, `label`, `default.payment.next.month`, `is_default` | supervised label (never a predictor) |
| `record_id` | `ID`, `customer_id`, `borrower_id` | reference only (never a predictor) |
| `income` | `annual_income`, `monthly_income`, `salary` | DTI, payment-to-income |
| `monthly_debt` | `total_debt`, `debt_payments` | DTI |
| `credit_limit` | `LIMIT_BAL`, `total_credit_limit` | utilisation |
| `revolving_balance` | `balance`, `outstanding_balance` | utilisation |
| `delinq_0..6` | `PAY_0`, `PAY_2..PAY_6`, `delinq_0..6`, `days_past_due_i` | delinquency features |
| `bill_amt_1..6` | `BILL_AMT1..6`, `bill_amount_i` | payment behaviour |
| `pay_amt_1..6` | `PAY_AMT1..6`, `payment_amount_i` | payment behaviour |
| `loan_amount`, `loan_term_months`, `interest_rate` | `principal`, `term_months`, `apr` | pass-through (optional) |

Demographic columns (`sex`, `age`, `education`, `marriage`, `race`, …) are detected and
**excluded from predictors**.

---

## 10. Feature engineering formulas

| Feature | Formula | Notes |
|---|---|---|
| `dti` | `monthly_debt ÷ income` | NaN when income ≤ 0/missing |
| `payment_to_income` | `mean(pay_amt_1..6) ÷ income` | repayment-burden proxy |
| `utilization` / `balance_to_limit` | `revolving_balance ÷ credit_limit` | NaN when limit = 0 |
| `credit_limit_per_income` | `credit_limit ÷ income` | exposure capacity |
| `loan_to_income` | `loan_amount ÷ income` | requires loan amount |
| `delinq_max` | `max(delinq_0..6)` | severity |
| `delinq_count_late` | `Σ 1{delinq_i ≥ 1}` | frequency |
| `delinq_recent_count` | `Σ 1{delinq_i ≥ 1}` for i=0..2 | recency |
| `delinq_trend` | `mean(0..2) − mean(3..6)` | positive = worsening |
| `delinq_streak` | count of consecutive lates from period 0 | persistence |
| `pay_to_bill_mean` / `_min` | `mean` / `min` of `pay_amt_i ÷ bill_amt_i` | stress indicator |
| `pay_shortfall_mean` | `mean(max(bill_i − pay_i, 0))` | unpaid exposure |
| `bill_mean`, `bill_volatility`, `bill_trend` | mean / std / `mean(1..3) − mean(4..6)` | exposure dynamics |
| `pay_mean` | `mean(pay_amt_1..6)` | payment depth |

Full dictionary with assumptions: [`docs/FEATURE_DICTIONARY.md`](docs/FEATURE_DICTIONARY.md)

---

## 11. Why PR-AUC and default recall

With roughly 22% defaults, a model that predicts "no default" for everyone is 78%
accurate and completely useless. **PR-AUC (average precision)** summarises the
precision/recall trade-off across thresholds and is not inflated by the large negative
class the way ROC-AUC can be. **Default recall** answers the business question: *of the
borrowers who actually defaulted, how many did we flag?* Every metric in the dashboard
is computed from actual predictions, never invented.

---

## 12. Imbalance handling

Cost-sensitive learning is fitted **on the training split only**:

- Logistic Regression → `class_weight='balanced'`
- Random Forest → `class_weight='balanced_subsample'`
- XGBoost → `scale_pos_weight = n_negative / n_positive` (computed from training rows)

Validation and test data are never resampled and never reweighted. The trade-off is
explicit: raising default recall increases false positives, which the threshold/cost tool
quantifies with user-controlled, clearly-illustrative cost weights.

---

## 13. SHAP interpretation guide

- **Global** — mean |SHAP| ranks what drives the model overall; the beeswarm shows
  direction (high feature value → higher risk) and dispersion.
- **Local** — the waterfall decomposes one record's output into contributions relative
  to the background expected value.
- **Space** — values are in the base model's log-odds space; calibrated probability may
  differ slightly from the raw score.
- **Limit** — SHAP explains *this model on this data*. It is **not** causal: it does not
  mean changing a feature changes a real borrower's outcome, and it is not proof of
  fairness.

---

## 14. API reference

Base URL `http://localhost:8000`. Interactive OpenAPI docs at `/docs`.

All 24 endpoint operations (23 paths — `/api/datasets/{id}` serves GET and DELETE).
**None of them are authenticated** — see
[`docs/SECURITY.md`](docs/SECURITY.md) before exposing this anywhere.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Backend + model readiness |
| GET | `/api-info` | API root info |
| POST | `/api/datasets/demo` | Create synthetic demo dataset (`n_rows`, `seed`) |
| POST | `/api/datasets/upload` | Upload CSV (multipart `file`) |
| GET | `/api/datasets` | List datasets — aggregates only, no paths |
| GET | `/api/datasets/{id}` | Dataset detail |
| GET | `/api/datasets/{id}/profile` | Data-quality profile (aggregates) |
| GET | `/api/datasets/{id}/preview` | **Column names and dtypes only — never row values** |
| GET | `/api/datasets/{id}/retention` | What is retained vs discarded |
| GET | `/api/datasets/{id}/availability` | Whether the canonical training file is present |
| GET | `/api/analytics/{dataset_id}` | Portfolio aggregates for a dataset under one run |
| GET | `/api/analytics/{dataset_id}/borrowers` | Paged scored records — derived fields only |
| DELETE | `/api/datasets/{id}` | Purge dataset record + retained canonical frame |
| POST | `/api/training/run` | Start background training run |
| GET | `/api/training` | List runs |
| GET | `/api/training/{run_id}` | Status, logs, manifest |
| GET | `/api/models` | Registry + comparison metadata + data provenance |
| GET | `/api/models/{run_id}/metrics` | Metrics + curve arrays |
| GET | `/api/models/{run_id}/shap/global` | Global SHAP summary |
| GET | `/api/models/{run_id}/report` | Full manifest |
| GET | `/api/models/plots/{path}` | Generated PNG plot |
| POST | `/api/predictions` | Score one record |
| GET | `/api/predictions/{id}/explanation` | Local SHAP explanation |
| GET | `/api/predictions/samples/test-records` | Pseudonymous sample records |

### Dataset availability

A dataset record can outlive its canonical training file. This happens here by
design: the UCI credit-card dataset is **not redistributed** (the licence is UCI's
to grant), so its derived frame is excluded from the archive while the models
trained on it, and all their evaluation results, ship intact.

Rather than silently failing, or implying an untrainable dataset is ready:

- `GET /api/datasets` and `GET /api/datasets/{id}` include
  `available_for_training`, `availability_reason` and `availability_message`.
- `GET /api/datasets/{id}/availability` reports the same explicitly, with
  remediation `instructions` and the `required_path`.
- `POST /api/training/run` on an unavailable dataset returns **HTTP 409** with
  `{error: "dataset_unavailable", reason, message, instructions, required_path}`
  instead of an obscure failure.
- The dashboard shows a **Not trainable** badge, disables the run button, and
  explains how to restore the data.
- Scoring, local SHAP, metrics, plots and reports for the existing models keep
  working — they never re-read the source frame.

`availability_reason` is one of `ok`, `dataset_not_found`, `no_stored_path`,
`canonical_file_missing`, `wrong_format`, `empty_file`.

<details>
<summary>Example: score a record</summary>

```bash
curl -X POST http://localhost:8000/api/predictions \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "income": 50000, "monthly_debt": 20000,
      "credit_limit": 100000, "revolving_balance": 80000,
      "delinq_0": 1, "delinq_1": 0
    },
    "threshold": 0.4
  }'
```

```json
{
  "prediction_id": "3629634373f9",
  "probability": 0.0736842080950737,
  "risk_band": "Low",
  "threshold": 0.4,
  "above_threshold": false,
  "run_id": "6f3679cd4b78",
  "human_review_notice": "Human review required. This is a model-estimated probability from an educational prototype \u2014 not a credit decision, approval, or rejection."
}
```

Captured from the running server against the shipped `6f3679cd4b78` XGBoost champion.
</details>

---

## 15. Project structure

```text
FinTrust/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app, health, static dashboard
│   │   ├── api/                    # datasets, training, models, predictions
│   │   ├── core/                   # config, logging
│   │   ├── schemas/                # Pydantic request/response models
│   │   ├── services/               # SQLite store, registry, job manager
│   │   └── ml/                     # the ML system
│   │       ├── data_ingestion.py   # synthetic generator + optional UCI fetch
│   │       ├── validation.py       # schema validation + column mapping
│   │       ├── profiling.py        # privacy-safe data profile
│   │       ├── feature_engineering.py
│   │       ├── preprocessing.py    # prune → impute → scale pipeline
│   │       ├── splitting.py        # stratified splits + class weights
│   │       ├── optimize.py         # Optuna studies
│   │       ├── train.py            # orchestrator + champion selection
│   │       ├── evaluate.py         # metrics, curves, thresholds, calibration bins
│   │       ├── calibrate.py        # isotonic calibration (validation only)
│   │       ├── explain.py          # SHAP global + local
│   │       ├── predict.py          # inference + risk bands
│   │       ├── plots.py            # matplotlib artifacts
│   │       └── bundle.py           # serialisable model bundle
│   ├── tests/                      # 50 pytest tests
│   ├── requirements.txt
│   ├── pytest.ini
│   └── Dockerfile
├── frontend/                       # React + TS + Vite
│   ├── src/{pages,components}/
│   ├── package.json
│   ├── vite.config.ts
│   └── Dockerfile
├── data/
│   ├── sample/synthetic_credit_demo.csv   # labelled synthetic demo
│   └── README.md
├── artifacts/                      # generated (git-ignored): models, plots, reports
├── docs/
│   ├── ARCHITECTURE.md · DATASET_CARD.md · MODEL_CARD.md
│   ├── FEATURE_DICTIONARY.md · RESPONSIBLE_LENDING.md
│   ├── AI_COLLABORATION_GUIDE.md · TEST_REPORT.md
│   ├── LINKEDIN_DEMO_SCRIPT.md · PRESENTATION_OUTLINE.md
│   ├── BUILD_STATUS.md
│   └── screenshots/
├── scripts/
│   ├── generate_demo_data.py · train.py · evaluate.py
│   ├── capture_screenshots.py · e2e_smoke_test.py
├── .github/workflows/ci.yml
├── .env.example · .gitignore
├── docker-compose.yml
├── LICENSE
└── README.md
```

---

## 15b. Privacy, retention and security

Two different stores hold two different things. Being precise about this matters:

| Store | Contains | Raw borrower rows? |
|---|---|---|
| SQLite metadata DB (`artifacts/fintrust.db`) | dataset aggregates, allow-listed profile, fingerprint, value-free preview (columns + dtypes), run logs, metrics | **No** |
| Retained canonical frame (`artifacts/logs/dataset_<id>.csv`) | the mapped numeric rows needed to train/retrain — **with `record_id`/`ID` and every demographic column already removed** | **Yes — this is the sensitive artifact** |
| Model bundle (`.joblib`) | fitted pipeline + 100–200 row SHAP background of *engineered numeric features only* | No identifiers, no demographics |
| Manifests and plots | metrics, parameters, aggregate charts | **No** |

So: **raw uploaded bytes are never written to disk**, and **no raw rows ever reach the
SQLite database** — but a cleaned, borrower-level canonical frame *is* deliberately
retained on disk so models can be retrained and audited. It is deleted together with the
dataset record by `DELETE /api/datasets/{id}`, and `GET /api/datasets/{id}/retention`
reports exactly what currently exists.

- Preview endpoints return **column names and dtypes only**, never values.
- Personal identifiers and demographics are detected by name pattern, dropped before
  persistence, and reported by name only.
- No data is sent to any external AI service by this codebase.
- `.env.example` contains placeholders only; `.env` is git-ignored.

**Security: this API has no authentication, permissive CORS and no rate limiting.**
It must not be exposed publicly as-is. Before any deployment, add authentication,
role-based authorisation, restricted CORS, rate limiting and TLS — a minimum checklist is
in [`docs/SECURITY.md`](docs/SECURITY.md), which also lists exactly which routes are
currently unprotected.

---

## 16. Responsible lending statement

FinTrust estimates risk; it does not decide credit. The system excludes protected and
sensitive attributes from predictors, never infers them from proxies, reports which
columns it excluded, and states plainly that removing a protected trait does not
guarantee fairness — correlated variables can reproduce the same disadvantage. No group
fairness metric is calculated because the demonstration data carries no lawful group
labels for that purpose. Legal requirements (FCRA, ECOA, GDPR, DPDP, RBI guidance, …)
vary by jurisdiction; this project claims compliance with none of them.

Read: [`docs/RESPONSIBLE_LENDING.md`](docs/RESPONSIBLE_LENDING.md)

---

## 17. Testing and known limitations

**Verified in this environment:** 148 backend tests collected (147 pass, 1 expected failure); ESLint, TypeScript typecheck and
the Vite production build all succeed; the full UI flow (generate data → train → compare
→ score → explain → threshold) was driven in a headless browser with zero console errors;
and a genuine historical training run on 30,000 real UCI records completed end-to-end.
See [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) for the exact commands and outcomes, and
[`docs/FINAL_VERIFICATION.md`](docs/FINAL_VERIFICATION.md) for the complete final pass.

**Known limitations**

- The default dataset is synthetic; results reflect its generative formula. Use
  `scripts/train_historical.py` for the real UCI dataset.
- No demographic fairness audit (by design — no lawful labels in demo data).
- No drift/performance monitoring; single-shot batch training.
- Training runs in an in-process background thread — fine for a laptop, not for
  multi-worker production.
- SHAP explanations target the base estimator; calibrated probabilities can differ
  slightly.
- Docker images are provided but were **not built** in this environment (no Docker
  daemon available). Configurations are syntactically complete and untested here.

---

## 18. AI collaboration (Gemini & ChatGPT)

The internship brief names Gemini and ChatGPT for supporting engineering reviews. FinTrust
ships the full prompt library and evidence-log templates, but **neither review has been
run**, so both are marked **PENDING USER ACTION**. No AI output is claimed or fabricated.

→ [`docs/AI_COLLABORATION_GUIDE.md`](docs/AI_COLLABORATION_GUIDE.md) — prompts,
   evidence capture instructions, and blank result logs.

---

## 19. Submission package

- Complete ZIP: `FinTrust_Growfinix_Task1_Mohamid_Kasmani.zip` (includes code, tests, docs,
  11 genuine screenshots, the labelled synthetic sample and the small trained model).
- Checklist and honest limitation statement: [`docs/SUBMISSION_CHECKLIST.md`](docs/SUBMISSION_CHECKLIST.md)
- Build/continuation record: [`docs/BUILD_STATUS.md`](docs/BUILD_STATUS.md)

## 20. Credits

Built for the Growfinix internship programme, Task 1.

**Made by Mohamid Kasmani**
