# Build Status

**Last updated:** 2026-12-07
**Status:** Milestones 1–6 complete. Project is runnable end-to-end, packaged and
re-tested from the extracted ZIP.

This file is the continuation checkpoint. Read it before making changes; it records what
was actually executed versus what was authored but never run.

---

## 1. Milestone summary

| Milestone | Scope | State |
|---|---|---|
| 1 | Workspace inspection, architecture, separate from ChurnShield | **DONE** — workspace was empty; FinTrust created as an independent project |
| 2 | Data layer: synthetic generator, ingestion, validation, profiling, feature engineering + unit tests | **DONE**, tested |
| 3 | ML: 3 models, cost-sensitive learning, splits, Optuna, evaluation, calibration, persistence | **DONE**, real runs executed |
| 4 | SHAP global/local + responsible-lending docs and UI notices | **DONE**, verified non-zero local explanations |
| 5 | API + dashboard integration, all 10 pages wired to real endpoints | **DONE**, browser-verified |
| 6 | Docs, CI, Docker, env examples, screenshots, LinkedIn script, packaging | **DONE** — Docker not built (no daemon) |

---

## 2. Verified execution record

### Commands actually run in this environment

```bash
python -m pytest tests/ -q                     # 147 passed, 1 xfailed
npm ci                                         # clean lockfile install, 217 packages
npm run lint                                   # eslint --max-warnings 0 → clean
npx tsc -b                                     # 0 errors
npm run build                                  # success
python scripts/train_historical.py \
    --workbook data/historical/uci_credit_default.xls \
    --trials 12 --seed 42                      # run 6f3679cd4b78 (real UCI data)
python scripts/train.py --rows 3000 --trials 12 --seed 42     # synthetic run
python scripts/evaluate.py                     # metrics table printed
python scripts/e2e_smoke_test.py               # all steps pass, 0 console errors
python scripts/capture_screenshots.py          # 14 screenshots, 0 errors
uvicorn app.main:app --port 8000               # served; 21 routes checked with curl
npm run dev                                    # Vite dev server on :5173
```

### Verified run — historical public dataset ⭐

| Field | Value |
|---|---|
| Run ID | `6f3679cd4b78` |
| Dataset | UCI Default of Credit Card Clients, 30,000 real rows |
| Origin flag | `historical_public`, `is_synthetic: false` |
| Champion | XGBoost (calibrated, isotonic via `FrozenEstimator`) |
| Split | 19,200 / 4,800 / 6,000 (train/val/test), stratified, seed 42 |
| Test PR-AUC | 0.5504 |
| Test ROC-AUC | 0.7707 |
| Test recall @0.50 | 0.628 |
| Test precision @0.50 | 0.461 |
| Test Brier (base → calibrated) | 0.1830 → 0.1363 |
| SHAP top feature | `delinq_max` |
| Excluded columns | `ID` (PII) + `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` (demographics) |

### Verified run — synthetic demonstration

| Field | Value |
|---|---|
| Run ID | `c50f4932f789` |
| Champion | Logistic Regression (calibrated, isotonic) |
| Split | train/val/test from 3,000 synthetic rows, stratified, seed 42 |
| Test PR-AUC | 0.3697 |
| Test ROC-AUC | 0.6882 |

**These two runs must never be merged into one "results" claim.** The historical run is
the evidence of real-world performance; the synthetic run only exercises the pipeline.

---

## 3. Files created

```
backend/app/core/{config,logging_config}.py
backend/app/api/{datasets,training,models,predictions}.py
backend/app/schemas/api_models.py
backend/app/services/{store,registry,training_service}.py
backend/app/ml/{data_ingestion,validation,profiling,feature_engineering,
                preprocessing,splitting,optimize,train,evaluate,calibrate,
                explain,predict,plots,bundle}.py
backend/app/main.py
backend/tests/{conftest,test_feature_engineering,test_validation,
               test_ml_pipeline,test_api,test_reproducibility}.py
backend/{requirements.txt,pytest.ini,Dockerfile}

frontend/src/{main.tsx,App.tsx,api.ts,styles.css}
frontend/src/components/{ui,charts}.tsx
frontend/src/pages/{Overview,DatasetStudio,FeatureLab,ModelTraining,
                    ModelComparison,RiskAssessment,Explainability,
                    ThresholdCalibration,ResponsibleAI,About}.tsx
frontend/{package.json,package-lock.json,vite.config.ts,tsconfig*.json,
          index.html,Dockerfile,nginx.conf}

scripts/{generate_demo_data,train,evaluate,capture_screenshots,e2e_smoke_test}.py
data/sample/synthetic_credit_demo.csv   (labelled synthetic)
docs/{README files and guides listed below}
docs/screenshots/*.png                  (11 genuine captures)
```

Docs present: `ARCHITECTURE.md`, `DATASET_CARD.md`, `MODEL_CARD.md`,
`FEATURE_DICTIONARY.md`, `RESPONSIBLE_LENDING.md`, `AI_COLLABORATION_GUIDE.md`,
`TEST_REPORT.md`, `LINKEDIN_DEMO_SCRIPT.md`, `PRESENTATION_OUTLINE.md`, `BUILD_STATUS.md`.

---

## 4. Defects found and fixed (chronological)

1. Column aliases missing for `delinq_*`, `bill_amt_*`, `pay_amt_*` → only 6/25 columns mapped.
2. Pandas name-aligned DataFrame division made every pay-to-bill ratio NaN.
3. All-NaN optional columns broke imputation → added training-fitted `ColumnPruner`.
4. SHAP feature names fell back to `feature_N` → recursive feature-name resolution.
5. Registry could not find models: `run_training` minted its own run id.
6. Champion metrics compared calibrated vs uncalibrated models inconsistently.
7. `/api/models/plots/...` 404 — route shadowed and path resolved one level too deep.
8. ROC/PR charts rendered empty with `ScatterChart` → rebuilt on `LineChart`; added
   per-model curve storage.
9. Local SHAP returned all zeros — the explained record was its own background.
10. JSX fragment mismatch + missing `@types/node` broke the frontend build.
11. **Fixed-history assumption**: requiring exactly 7 delinquency / 6 bill periods
    silently dropped all delinquency features on UCI-style data. Now any ≥2 periods work,
    with recency/trend split at the midpoint. Three regression tests added.
12. `payment_to_income` required all 6 payment periods → now requires ≥2.
13. Probabilities of exactly 0.0/1.0 displayed as flat "0.0%" → clipped to [0.001, 0.999].
14. **Production single-origin mode was broken**: only `/` was served, so the built
    dashboard's `/assets/*.js` and every client-side route returned 404. A catch-all SPA
    route added as a first fix then *shadowed* `/health` and `/api/*` because FastAPI
    matches routes in declaration order. Fixed by mounting `/assets` and registering the
    catch-all **after** all API routers. `tests/test_static_serving.py` (7 tests) pins
    both behaviours, including a route-order invariant.
15. UCI `.xls` parsed with default settings yields `X1..X23` columns and treats the real
    header as a data row → `header=1, engine="xlrd"`. Pinned by 8 ingestion tests.
16. **Packaging dropped `.env.example`.** The `.env*` exclusion rule also removed the
    placeholder template, so the documented file was missing from the delivered archive.
    Fixed: templates ship, real env files never do, and the build now fails if either
    rule is violated.
17. **Documented model-loading example was wrong.** The docs called
    `predict_proba_positive(background_processed)`, which raises
    `Shape of passed values is (n, 15), indices imply (n, 19)`. The method takes a
    canonical **raw** DataFrame. Corrected and pinned by `tests/test_artifacts.py`.
18. **E2E smoke runs polluted the showcase state** by leaving an extra training run that
    shadowed the historical champion as "latest". Packaging now verifies the DB contains
    exactly the two documented runs and that the historical run is active.
19. **Dataset record outlived its data, and still advertised itself as ready.** The UCI
    canonical frame is excluded from the archive for licensing, but the `datasets` row
    remained, so *Run training* on it failed obscurely. Fixed with availability gating:
    `app/services/availability.py`, flags on every dataset payload, a dedicated
    `GET /api/datasets/{id}/availability`, and **HTTP 409 with instructions** from
    `POST /api/training/run`. The dashboard shows *Not trainable* and disables the run
    button. Pinned by `tests/test_availability.py` (16 tests).
20. **`shap/global` raised HTTP 500 when the source dataset was absent.** It re-read the
    canonical CSV purely to obtain column names, even though global SHAP was already
    cached in the run manifest. Fixed to serve the cached values, with a 409-guarded
    recompute path as fallback. This was reachable for the shipped historical model.
21. **`predictions/samples/test-records` raised HTTP 500 in the same situation.** Now
    returns 409 with an explanation; scoring and explaining user input still work.
22. **Dashboard showed "API unreachable" and stayed there.** The status badge reports a
    failed `GET /health`, and the Vite dev server proxies that to `127.0.0.1:8000`. If only
    the frontend is started, every request 500s and the header reads *API unreachable*.
    Two fixes: `scripts/dev.sh` starts both (waiting for the API to accept connections
    before launching Vite) and diagnoses the state with `--check`; the header now retries
    every **4 s** while disconnected instead of every 30 s, so it recovers on its own.
    Verified with a headless browser: backend up → `Model ready · xgboost`; backend
    stopped → *API unreachable*; backend restarted → recovers without a reload.
23. **Run timestamps could not be trusted.** A run's `created_at` was later than its
    `updated_at` because the active model was chosen by recency and the timestamp had been
    edited by hand. Training now records `started_at`/`completed_at`; the active run is an
    explicit `settings.active_run_id`; the historical timestamps were repaired to match the
    measured 206.24 s duration. Pinned by `tests/test_run_metadata.py` (8 tests).

24. **Bin mean probability used a boolean mask.** ``bucket`` is a boolean array, so
    ``bucket.mean()`` returned the *share of rows in the bin* (always 1.0) rather than the
    mean predicted probability. The calibration chart therefore appeared to show predicted
    PD collapsing to zero while observed default rose — it looked like the model was
    inverted. Fixed to ``probs[bucket].mean()``; two tests pin it.
25. **Provenance was read from the run, not the dataset.** The analytics payload copied
    ``is_synthetic`` from the active run's manifest, so the synthetic demo dataset was
    labelled "Observed public dataset — Taiwan 2005" whenever the historical run was
    active. Now read from the dataset record, with an explicit
    ``run_trained_on_this_dataset`` flag so cross-dataset scoring is disclosed rather than
    implied.
26. **Negative utilization from credit balances.** ``bill_amt_1 / credit_limit`` is
    negative when the statement balance is a credit. Clipped to zero — a credit balance is
    zero utilization, not negative utilization.
27. **Tautological "predicted default rate" inside risk bands.** Bands are cut on
    probability, so a predicted-default rate at a fixed threshold is 0 or 1 by
    construction. Removed from the band table; mean predicted PD is shown instead.

---

## 5. Test counts

| Suite | Count | Status |
|---|---|---|
| `test_feature_engineering.py` | 17 | pass |
| `test_validation.py` | 10 | pass |
| `test_ml_pipeline.py` | 13 | pass |
| `test_api.py` | 8 | pass |
| `test_reproducibility.py` | 5 | pass |
| `test_privacy.py` | 12 | pass |
| `test_calibration.py` | 8 | pass |
| `test_historical_ingestion.py` | 8 | pass |
| `test_static_serving.py` | 7 | pass |
| `test_artifacts.py` | 11 | pass |
| `test_security_posture.py` | 5 (+1 xfail) | pass |
| `test_availability.py` | 16 | pass |
| `test_run_metadata.py` | 8 | pass |
| `test_analytics.py` | 20 | pass |
| **Total** | **148** | **147 passed, 1 xfailed** |

Verified with `python -m pytest tests/ -q -p no:warnings` → `147 passed, 1 xfailed in 9.40s`.
From a fresh extraction of the delivered ZIP (no frontend build): `141 passed, 6 skipped, 1 xfailed`.

**Why the two numbers differ.** The six skips are `test_static_serving.py`, which asserts the production single-origin setup and cannot run until `frontend/dist` exists. They are *skips*, not failures: a fresh ZIP has no `node_modules` and no build output. Running `npm ci && npm run build` in `frontend/` makes all six pass, after which the ZIP suite reports **147 passed, 1 xfailed** — identical to the built workspace.

The one `xfail` is intentional: it documents that `DELETE /api/datasets/{id}` is reachable
without authentication. It will pass as an ordinary test once auth is added. See `SECURITY.md`.

---

## 6. Known gaps / not executed here

| Item | Status | Note |
|---|---|---|
| Docker build / compose up | **IMPLEMENTED BUT NOT EXECUTED** | No Docker daemon in the sandbox; Dockerfiles and compose file are complete and YAML-validated |
| `npm run lint` | **EXECUTED AND VERIFIED** | `eslint.config.js` flat config authored; `eslint . --max-warnings 0` → 0 errors, 0 warnings |
| UCI real dataset download + training | **EXECUTED AND VERIFIED** | Downloaded (5.5 MB ZIP → `.xls`), parsed with `header=1, engine="xlrd"`, trained and evaluated → run `6f3679cd4b78`, test PR-AUC 0.5504 |
| GitHub Actions CI | **IMPLEMENTED BUT NOT EXECUTED** | `ci.yml` written and YAML-validated; has never run on GitHub |
| Deployment | **PENDING USER ACTION** | No hosting credentials; no deployment is claimed |
| Gemini review | **PENDING USER ACTION** | Prompts ready in `AI_COLLABORATION_GUIDE.md` |
| ChatGPT review | **PENDING USER ACTION** | Prompts ready in `AI_COLLABORATION_GUIDE.md` |
| Group fairness audit | **DELIBERATELY OMITTED** | Protected attributes are excluded from predictors entirely, so no lawful subgroup labels exist in the model frame |

---

## 6b. Packaging verification

Run immediately before packaging; see `docs/SUBMISSION_CHECKLIST.md` for the current
file count and size of the delivered ZIP.

## 7. How to resume

```bash
cd FinTrust
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
cd backend && python -m pytest tests/ -q          # expect 147 passed, 1 xfailed
cd .. && python scripts/train.py --rows 3000 --trials 12 --seed 42
cd backend && uvicorn app.main:app --port 8000 &
cd ../frontend && npm install && npm run dev
```

If a future change touches the ML layer, re-run `pytest` and one training run — the
manifest is the ground truth for reported numbers.

## 8. Next sensible work (not required for submission)

- Run the GitHub Actions workflow once on a real repository to convert CI from
  IMPLEMENTED BUT NOT EXECUTED to EXECUTED AND VERIFIED.
- Run `docker compose up` on a machine with a Docker daemon.
- Complete the Gemini/ChatGPT review prompts and paste results into the evidence log.
- Add out-of-time splitting when an origination date exists.
- Add a fairness-audit workflow behind explicit authorisation.
- Add drift monitoring for a deployed model.
- Complete the Gemini and ChatGPT reviews and fill in the evidence logs.
