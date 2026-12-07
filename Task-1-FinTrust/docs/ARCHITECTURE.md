# Architecture

## 1. System overview

FinTrust is a three-tier system: a React/TypeScript single-page dashboard, a FastAPI
Python backend, and a scikit-learn ML layer accessed through typed service boundaries.
The ML pipeline and the API are deliberately separated so a reviewer can run, test and
inspect the modelling code without the browser.

```mermaid
flowchart LR
    subgraph client["Browser"]
        SPA["React SPA<br/>10 pages · lazy-loaded routes"]
    end

    subgraph api["FastAPI"]
        H["/health"]
        D["/api/datasets/*"]
        T["/api/training/*"]
        M["/api/models/*"]
        P["/api/predictions/*"]
    end

    subgraph services["Service layer"]
        ST["store.py<br/>SQLite metadata"]
        REG["registry.py<br/>model bundle cache"]
        JOB["training_service.py<br/>background thread"]
    end

    subgraph ml["ML layer (backend/app/ml)"]
        ING["data_ingestion"]
        VAL["validation"]
        PROF["profiling"]
        FE["feature_engineering"]
        PRE["preprocessing"]
        SPL["splitting"]
        OPT["optimize (Optuna)"]
        TRN["train (orchestrator)"]
        EVA["evaluate"]
        CAL["calibrate"]
        EXP["explain (SHAP)"]
        PRD["predict"]
        PLT["plots"]
    end

    FS[("artifacts/<br/>models · plots · reports · logs · fintrust.db")]

    SPA --> api
    D --> VAL --> FE
    D --> PROF
    D --> ST
    T --> JOB --> TRN
    M --> REG --> FS
    P --> REG
    TRN --> SPL --> OPT --> PRE --> FE
    TRN --> EVA --> CAL --> EXP --> PLT --> FS
    ST --> FS
```

## 2. Request/response contracts

All API payloads are typed with Pydantic v2 (`backend/app/schemas/api_models.py`) and
mirrored in TypeScript (`frontend/src/api.ts`). Error responses use standard HTTP codes
(409 no model, 413 file too large, 422 validation failure, 404 unknown resource) with a
structured `detail` object carrying validation reports rather than stack traces.

## 3. Data flow

### 3.1 Ingestion

```text
CSV bytes ──► load_csv_bytes (size + parse guards)
          ──► validate_dataframe
                 ├─ duplicate column detection
                 ├─ alias mapping to canonical fields
                 ├─ PII + demographic exclusion  (services/privacy.py)
                 ├─ target presence + binary check
                 ├─ single-class guard
                 ├─ missingness + impossible-value warnings
                 └─ ID-leakage warning
          ──► to_canonical_frame  (drops record_id + sensitive columns)
          ──► profile_dataframe (aggregates only)
          ──► build_safe_preview (column names + dtypes, never row values)
          ──► store.save_dataset  (metadata + canonical CSV in artifacts/logs)

Excel workbook ──► load_uci_workbook  (header=1, engine="xlrd")
                ──► same validation path as CSV
```

**What is retained, and what is not.** Raw uploaded bytes are parsed in memory and never
written to disk. The metadata database stores only aggregates (row/column counts, an
allow-listed profile, a content fingerprint) plus a *value-free* preview describing
column names and types. A canonical numeric frame — necessary to retrain — is
written under `artifacts/logs/`, with the ID and every sensitive/demographic column
already removed. `services/privacy.py` owns the classification rules
(`PII_PATTERNS`, `DEMOGRAPHIC_PATTERNS`), the safe-preview builder, the response scrubber
that strips path-like keys from every API payload, and the retention manifest served by
`GET /api/datasets/{id}/retention`. `DELETE /api/datasets/{id}` purges the record and the
canonical file together.

### 3.2 Training

```text
POST /api/training/run
  └─ validate options + dataset
  └─ store.create_run(run_id)
  └─ TrainingService.start_training_run (daemon thread)
        └─ split_data          stratified train/val/test
        └─ compute_class_weights (train only)
        └─ per model:
              optimize_model   Optuna TPE, 3-fold CV on training rows,
                               objective = average precision
              Pipeline(prep, clf).fit(train)
              validation metrics + train metrics (gap)
        └─ select_champion (validation only)
        └─ calibrate (validation only, optional)
              services: ml/calibrate.py → FrozenEstimator + CalibratedClassifierCV
              returns {"calibrated": False, "reason": ...} on any failure
        └─ evaluate champion ONCE on test
        └─ matplotlib plots + SHAP artifacts
        └─ joblib ModelBundle → artifacts/models/
        └─ manifest JSON      → artifacts/reports/
  └─ store.update_run(status=completed, manifest=…)
```

Progress is streamed into the `runs.log_json` column and polled by the dashboard every
1.5 s, so the UI shows real log lines, not a synthetic progress bar.

### 3.3 Prediction & explanation

```text
POST /api/predictions {features}
  └─ coerce to canonical numeric frame
  └─ bundle.predict_model.predict_proba (calibrated if available)
  └─ clip to [0.001, 0.999]
  └─ risk band + threshold comparison
  └─ store.save_prediction (features + probability; no PII)

GET /api/predictions/{id}/explanation
  └─ rebuild the record from the stored payload
  └─ SHAP explainer on the BASE pipeline
       background = bundle.background_processed (held-out sample)
  └─ contributions sorted by |SHAP|
```

## 4. Key design decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| Engineered features computed inside a transformer | Guarantees identical logic in training, CV and inference; no train/serve skew. | Raw columns must be mapped before the pipeline. |
| Constant-column pruning fitted on training | Optional fields (loan amount) would otherwise become all-NaN columns. | Adds one custom transformer. |
| Median imputation with indicators | Missingness itself is informative for optional financial fields. | Slightly wider feature matrix. |
| Champion chosen on validation only | Prevent the test set leaking into model selection. | Requires a correctly sized validation split. |
| Base model for SHAP, calibrated model for probability | Calibrated wrappers are not directly explainable. | Explanations are in log-odds of the base model; documented in the UI. |
| Validation-fitted isotonic calibration | Calibration must not see test data. | Uses the validation split twice (metrics + calibration). |
| SQLite for metadata | Zero infrastructure, fully local, easy to inspect. | Not multi-worker; fine for a laptop demo. |
| Background thread for training | Simple, no broker, keeps requests fast. | Not durable across process restarts. |
| Vite proxy in development | Browser talks only to one origin; no CORS in the SPA. | — |

## 5. Leakage safeguards

1. Target, record ID and demographic columns are removed before feature engineering.
2. Splitting happens **before** any fitting.
3. Imputation, pruning and scaling live inside the pipeline, fitted per fold.
4. Optuna cross-validation touches training rows only.
5. Champion selection reads validation metrics only.
6. The test set is evaluated once, after selection and calibration.
7. `scale_pos_weight` and class weights are computed from training rows only.
8. Tests assert these properties explicitly (`test_preprocessing_not_fitted_on_full_data`,
   `test_target_and_id_never_engineered_into_features`).

## 6. Failure behaviour

| Condition | Behaviour |
|---|---|
| No trained model | Prediction/explanation endpoints return 409; UI shows an empty state with a training link. |
| CSV without a target | 422 with guidance; preview/profiling only. |
| Single-class target | 422; training refused with an explicit reason. |
| Minority class too small | `ValueError` from `split_data` propagated as a failed run with a clear log. |
| SHAP cannot explain the model | `ExplainabilityError` → 422; UI shows "Explanation unavailable" rather than fake values. |
| SHAP background too small | Explicit error rather than all-zero contributions (regression-tested). |
| Invalid plot path | 404; path traversal blocked by `is_relative_to`. |
| Oversized upload | 413 before parsing. |

## 7. Artifact layout

```text
artifacts/
├── models/{run_id}_{model}.joblib      # ModelBundle (base + calibrated)
├── reports/{run_id}_manifest.json      # full run record
├── reports/{run_id}_imbalance.json     # class weights, train counts
├── plots/{run_id}/*.png                # roc, pr, confusion, comparison,
│                                       # calibration, shap_bar, shap_beeswarm
├── logs/dataset_{id}.csv               # canonical training data
├── logs/                               # structured logs
└── fintrust.db                         # SQLite metadata
```

## 8. Frontend architecture

- **Routing**: `react-router-dom` with lazy-loaded page bundles.
- **State**: local component state + `useCallback` loaders; no global store needed at
  this scale.
- **API client**: one typed module (`src/api.ts`) with a shared `request<T>()` that
  normalises error shapes.
- **Charts**: Recharts SVG components in `src/components/charts.tsx`, themed to the
  FinTrust palette; the SHAP beeswarm is served as a pre-rendered PNG because it is
  generated by the SHAP library on the backend.
- **Design system**: `src/styles.css` — CSS custom properties, no CSS framework, no
  external fonts or CDNs (works offline and inside sandboxed previews).

## 9. Extensibility

- Add a model: implement `_make_model` + `_suggest_params` and register the name in
  `SUPPORTED_MODELS`.
- Add a feature: extend `compute_financial_features`, add a dictionary row, add a unit
  test, and add any new aliases to `COLUMN_ALIASES`.
- Add a fairness audit: extend the profiling service with an authorised group-label
  workflow — the current build deliberately omits it.
- Swap the metadata store: `services/store.py` is the only module touching SQLite.
