# Final Verification Report

**Project:** FinTrust — Credit-Risk Decision Support
**Made by Mohamid Kasmani**
**Date:** 2026-12-07
**Package:** `FinTrust_Growfinix_Task1_Mohamid_Kasmani.zip` — 145 files, 4.97 MB

This report records what was **actually executed** in this environment. Nothing below is
estimated, projected, or copied from an earlier draft. Where something was not run, it
says so.

---

## 0. What changed in this final round

Three user-visible defects were found in the previously delivered archive. One was
serious: the historical dataset's canonical CSV was excluded from the ZIP for licensing
reasons, but its database record still advertised the dataset as ready — so a grader
could select it, press *Run*, and get an opaque failure.

| # | Defect | Impact | Fix |
|---|---|---|---|
| 1 | Dataset record present, canonical CSV absent → shown as trainable | A reviewer could not retrain, and nothing said why | Availability gating: explicit flags on every dataset payload, a dedicated endpoint, and **HTTP 409 with remediation instructions** |
| 2 | `GET /api/models/{run}/shap/global` re-read the source CSV just to obtain column names | **HTTP 500** (`FileNotFoundError`) whenever the source data was absent — i.e. the shipped historical model | Serve the SHAP values already cached in the run manifest; recompute only as a fallback |
| 3 | `GET /api/predictions/samples/test-records` read the source CSV unguarded | **HTTP 500** in the same situation | Returns 409 with an explanation; scoring and explanation of user input still work |

Both 500s were found by deliberately removing the historical CSV and sweeping every
endpoint. They were real, reachable failures — not hypothetical.

---

## 1. Environment

| Component | Version |
|---|---|
| Python | 3.13.18 (GCC 14.2.0) |
| Node.js / npm | 20.20.2 / 10.8.2 |
| scikit-learn | 1.6.1 |
| xgboost | 3.4.1 |
| shap | 0.54.1 |
| optuna | 5.1.0 |
| pandas | 2.2.3 |
| numpy | 2.3.5 |
| joblib | 1.5.3 |
| fastapi | 0.165.2 |
| pytest | 9.0.3 |
| xlrd | 2.0.2 |
| OS | Linux x86_64 (sandbox) |

`requirements-lock.txt` pins exactly these versions. The installed tree matches the
lockfile; nothing below was run against an unpinned upgrade.

---

## 2. Backend test suite

```bash
cd backend && python -m pytest tests/ -q -p no:warnings
```

```text
127 passed, 1 xfailed in 5.90s
```

### Per-file counts (measured with `--collect-only`)

| File | Tests |
|---|---|
| `test_feature_engineering.py` | 17 |
| `test_availability.py` | 16 |
| `test_ml_pipeline.py` | 13 |
| `test_privacy.py` | 12 |
| `test_artifacts.py` | 11 |
| `test_validation.py` | 10 |
| `test_api.py` | 8 |
| `test_calibration.py` | 8 |
| `test_historical_ingestion.py` | 8 |
| `test_run_metadata.py` | 8 |
| `test_static_serving.py` | 7 |
| `test_reproducibility.py` | 5 |
| `test_security_posture.py` | 5 (+1 xfail) |
| **Total** | **128** → 127 passed + 1 xfailed |

### The one expected failure

`tests/test_security_posture.py::test_destructive_route_exists_and_is_unprotected`
is an `xfail` that documents a real, unfixed property: `DELETE /api/datasets/{id}` is
reachable without authentication. It is marked expected so the suite stays green while
the gap stays visible. See `SECURITY.md`.

---

## 3. Run metadata

The previously shipped database contained a run whose `created_at` (15:14:40) was later
than its `updated_at` (14:28:11) — impossible for a process that starts then finishes.
Root cause: the active model was chosen by "newest `created_at`", and the timestamp had
been edited by hand to steer that choice.

Corrected properly:

* `app/ml/train.py` records `started_at` when work begins and `completed_at` when it ends;
  the manifest's `created_at` is the **start**, matching `updated_at`.
* `store.set_active_run()` writes an explicit `settings.active_run_id`. The served model
  no longer depends on timestamp ordering at all.
* The historical run was repaired to `created_at = 2026-12-07T14:24:44Z`,
  `updated_at = 2026-12-07T14:28:11Z`, consistent with its measured 206.24 s duration.

| Run | created_at | updated_at | Status |
|---|---|---|---|
| `6f3679cd4b78` (XGBoost, historical) | `2026-12-07T14:24:44Z` | `2026-12-07T14:28:11Z` | active |
| `c50f4932f789` (Logistic Regression) | `2026-12-07T14:31:01Z` | `2026-12-07T14:31:43Z` | completed |

Even though `c50f4932f789` is now the *newer* run, the server correctly serves
`6f3679cd4b78` because the selection is explicit.

`tests/test_run_metadata.py` (8 tests) pins the invariants: `created_at <= updated_at`
for **every** stored run, UTC ISO-8601 with `Z`, explicit selection beating recency, safe
fallback on a dangling or incomplete selection, and deterministic resolution when two
runs share a timestamp.

---

## 4. Dataset availability — the historical dataset

The UCI "Default of Credit Card Clients" dataset is **not redistributed** with this
project: the licence is UCI's to grant, not the author's. Its derived training frame is
therefore excluded from the archive.

The dataset **record** stays, because the models trained on it, their metrics, plots,
calibration statistics and SHAP values all ship and must remain usable.

Verified by moving the canonical CSV aside and exercising the live server:

| Request | Result |
|---|---|
| `GET /api/datasets` | `1214cdfec8` → `available_for_training: false`, `reason: canonical_file_missing` |
| `GET /api/datasets/1214cdfec8/availability` | 200, with `instructions` and `required_path` |
| `POST /api/training/run` (that dataset) | **409** `dataset_unavailable`, with remediation text |
| `GET /health` | 200, `active_run_id: 6f3679cd4b78`, `champion: xgboost` |
| `GET /api/models` | 200, champion PR-AUC 0.5504 / ROC 0.7707 |
| `GET /api/models/6f3679cd4b78/metrics` | 200 |
| `GET /api/models/6f3679cd4b78/shap/global` | 200 — served from the manifest |
| `GET /api/models/6f3679cd4b78/report` | 200 |
| `POST /api/predictions` | 200, `prob=0.7519`, band `High` |
| `GET /api/predictions/samples/test-records` | 409 (needs real rows), not 500 |

**No endpoint returned 500.** The file was then restored and every check returned to
normal.

The 409 body (verbatim, from the running server):

```json
{
  "detail": {
    "error": "dataset_unavailable",
    "reason": "canonical_file_missing",
    "dataset_id": "1214cdfec8",
    "message": "The canonical training file for this dataset is missing, so it cannot be retrained. Its existing model artifacts and evaluation results are still available.",
    "instructions": "This is the UCI 'Default of Credit Card Clients' dataset. It is not redistributed with this project because the licence is UCI's to grant, so its derived training file is excluded from the archive. To retrain, either (a) run `python scripts/train_historical.py --download --trials 12 --seed 42`, or (b) download the workbook yourself from https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients and upload it via Dataset Studio. Existing model artifacts and evaluation results remain available for scoring and comparison.",
    "required_path": "artifacts/logs/dataset_1214cdfec8.csv",
    "note": "Existing model artifacts and evaluation results for this dataset remain available for scoring and comparison."
  }
}
```

The dashboard mirrors this: a **Not trainable** badge in the dataset table, an explanatory
notice on the selected dataset, and a disabled *Run training* button. Dataset Studio also
prefers a trainable dataset when it loads.

---

## 5. Frontend

```bash
cd frontend && npm ci && npm run lint && npx tsc -b && npm run build
```

| Check | Result |
|---|---|
| `npm ci` | 217 packages |
| `npm run lint` | 0 errors, 0 warnings (`--max-warnings 0`) |
| `npx tsc -b` | 0 errors |
| `npm run build` | success, **3.32 s**, 12 chunks / 10 pages |

Production single-origin serving re-checked with the freshly built `dist/`:

| Request | Result |
|---|---|
| `GET /` | 200 `text/html` |
| `GET /assets/index-*.js` | 200 `text/javascript` |
| `GET /responsible` (client route) | 200 `text/html` (SPA fallback) |
| `GET /health` | 200 `application/json` |
| `GET /api/models` | 200 `application/json` |

---

## 6. Live API — 21 paths / 22 operations

`/api/datasets/{id}` serves both GET and DELETE, hence 21 paths → 22 operations. Read
from `/openapi.json` on the running server; the README table lists all 22.

Privacy spot-checks against the live server:

| Check | Result |
|---|---|
| `GET /api/datasets/{id}/preview` returns row values? | **No** — `values` absent, `value_policy` stated |
| `GET /api/datasets/{id}/retention` | 5 retained artifacts, 4 discarded classes |

---

## 7. Model artifacts

Verified under the locked environment, both bundles loaded and scored on the same raw
record:

| Artifact | Load | Champion | Calibrated | Probability on a fixed record |
|---|---|---|---|---|
| `6f3679cd4b78` (historical) | OK | XGBoost | `True` (isotonic) | `0.561798` |
| `c50f4932f789` (synthetic) | OK | Logistic Regression | `True` (isotonic) | `0.275510` |

Distinct outputs confirm both bundles are genuinely live, not one masking the other.
`predict_proba_positive` takes **canonical raw columns**; feeding it
`background_processed` raises `Shape of passed values is (n, 15), indices imply (n, 19)`
by design, and `tests/test_artifacts.py` asserts that error so the distinction cannot
silently regress.

**Expected failure outside the repo:** both bundles are `app.ml.bundle.ModelBundle`
pickles, so `joblib.load` without `backend/` on `sys.path` raises
`ModuleNotFoundError: No module named 'app'`. Documented in `MODEL_COMPATIBILITY.md`.

---

## 8. Fresh-extraction verification (the delivered ZIP)

Unpacked to a clean directory and re-tested — the exact state a grader receives.

| Check | Result |
|---|---|
| Top-level contents | `LICENSE README.md artifacts backend data docs frontend scripts` |
| `.env.example` present | **Yes** — placeholders only |
| `artifacts/logs/` contains | `dataset_c023044c70.csv` only — the UCI frame is excluded by licence |
| `pytest tests/ -q` | **121 passed, 6 skipped, 1 xfailed** |
| Why 6 skip | `frontend/dist/` is build output and is excluded; the 6 single-origin serving tests skip until it exists |
| Artifacts load | Both bundles OK |
| API serves | `/health`, `/api/datasets`, `/api/models` → JSON 200 |
| Champion after extraction | XGBoost, `dataset_origin: historical_public` |
| Historical dataset reported | `available_for_training: false`, `canonical_file_missing` |
| `npm ci` | 217 packages |
| `npm run lint` / `npx tsc -b` | 0 / 0 |
| `npm run build` | success, 3.07 s |

**The 128 vs 121 distinction:** 128 is what the suite collects. In a built workspace 127
pass and 1 xfails. In a fresh ZIP, 6 of those fail fast on a missing `frontend/dist` and
are reported as **skips**, not failures; building the frontend makes them pass. Neither
number is "more correct" — they measure the same suite in two documented states.

---

## 9. Documentation reconciliation

| Document | Test count | Route count | Status |
|---|---|---|---|
| `README.md` | 128 | 22 ops | reconciled |
| `docs/TEST_REPORT.md` | 128 | 21 paths / 22 ops | reconciled |
| `docs/BUILD_STATUS.md` | 128 | — | reconciled |
| `docs/SUBMISSION_CHECKLIST.md` | 128 | 22 ops | reconciled |
| `frontend/src/pages/About.tsx` (live UI) | 128 | — | reconciled |
| `docs/SECURITY.md` | — | 22 ops | reconciled |

Both stale "88" references in the README (line 44 and line 592) are now 128, along with
the previously missed line 314.

---

## 10. Security posture — stated plainly

Verified by reading the code and by `tests/test_security_posture.py`:

| Control | State |
|---|---|
| Authentication | **None** — every operation anonymous |
| Authorisation | **None** — no roles |
| CORS | `allow_origins=["*"]` |
| Rate limiting | **None** |
| TLS | Not configured (HTTP only) |
| Upload cap | 25 MB enforced |
| Plot / SPA path traversal | Guarded |
| Raw rows in SQLite | **None** — aggregates only |
| Retained canonical frame | **Exists on disk** by design, identifiers and demographics stripped |

**The API must not be exposed publicly as-is.** Minimum requirements before any
deployment — authentication, role-based authorisation, restricted CORS, rate limiting,
TLS, audit logging — are enumerated in [`SECURITY.md`](SECURITY.md).

**No deployment is claimed.** None was performed.

---

## 11. Not run / not claimed

| Item | Status |
|---|---|
| Docker build or `docker compose up` | **IMPLEMENTED BUT NOT EXECUTED** — no Docker daemon in this sandbox; YAML validated only |
| GitHub Actions CI | **IMPLEMENTED BUT NOT EXECUTED** — never run on GitHub |
| Public deployment | **BLOCKED** — requires authentication first; not claimed |
| ChatGPT review | **COMPLETED 2026-12-07** — model behaviour, SHAP and custom transformers reviewed; see `docs/evidence/CHATGPT_REVIEW_2026-12-07.md` |
| Gemini review | **PENDING USER ACTION** — prompt prepared; actual Gemini response and screenshot still required |
| Group fairness audit | **DELIBERATELY OMITTED** — protected attributes excluded entirely |
| Compatibility under other package versions | **NOT TESTED** — only the lockfile versions above are verified |

---

## 12. Preserved

Verified present after all changes:

- Both trained models, loadable and scoring
- SHAP global (15 features) and local (non-zero contributions) explanations
- Optuna tuning history in both manifests
- All 10 dashboard pages, in the production build
- 14 screenshots in `docs/screenshots/`
- Full documentation set (none removed)
- Attribution **"Made by Mohamid Kasmani"** — README (×2), About page, app footer

---

## 13. Bottom line

The project installs, lints, typechecks, builds, and runs. **127 backend tests pass**, with
one intentional xfail documenting an unauthenticated destructive endpoint. Both shipped
model bundles load and score under the pinned lockfile. The historical dataset is honestly
reported as not retrainable, with instructions to restore it, and its model, metrics and
explanations remain fully usable meanwhile.

The two HTTP 500s fixed in this round were genuine and reachable: a reviewer who could not
supply the UCI data would have hit them. A genuine training run on 30,000 real UCI records
remains the evidence for performance claims — and those claims are explicitly scoped to
credit-card repayment, not loan origination.
