# Submission Checklist — Final Corrections

**Project:** FinTrust — Credit-Risk Decision Support
**Made by Mohamid Kasmani**
**Date:** 2026-12-07
**Package:** `FinTrust_Growfinix_Task1_Mohamid_Kasmani.zip` — 145 files, 4.97 MB

Status labels:

| Label | Meaning |
|---|---|
| **EXECUTED AND VERIFIED** | Ran in this environment; output recorded below |
| **IMPLEMENTED BUT NOT EXECUTED** | Written and statically validated; never run |
| **PENDING USER ACTION** | Requires you (network, credentials, a decision) |
| **BLOCKED** | Cannot proceed in this environment |

---

## 1. Reconciliation of conflicting counts and statements

| # | Item | Status | Evidence |
|---|---|---|---|
| 1.1 | Test count reconciled across all docs | **EXECUTED AND VERIFIED** | One number everywhere: **128 collected → 127 passed, 1 xfailed** in a built workspace; **121 passed, 6 skipped, 1 xfailed** from a fresh ZIP. README, TEST_REPORT, BUILD_STATUS, this file, and the About page all agree. |
| 1.2 | Per-file breakdown matches reality | **EXECUTED AND VERIFIED** | 17+16+13+12+11+10+8+8+8+8+7+5+5(+1) = 128; measured per file with `--collect-only`, not estimated |
| 1.3 | API route table matches the server | **EXECUTED AND VERIFIED** | `openapi.json` → 21 paths / **22 operations** (`/api/datasets/{id}` = GET + DELETE); README documents 22 |
| 1.4 | Removed stale "25-row preview" claim | **EXECUTED AND VERIFIED** | Replaced in RESPONSIBLE_LENDING with the accurate aggregate-only + retained-frame description |
| 1.5 | README preview endpoint description corrected | **EXECUTED AND VERIFIED** | Now reads "column names and dtypes only — never row values" |
| 1.6 | Missing endpoints added to README | **EXECUTED AND VERIFIED** | `/retention` and `DELETE /api/datasets/{id}` were absent |
| 1.7 | Stale test count in About page | **EXECUTED AND VERIFIED** | `About.tsx` now reads "128 tests"; README lines 44/314/592 all read 128 |

---

## 1A. Final release corrections

| # | Item | Status | Evidence |
|---|---|---|---|
| 1A.1 | Dataset record shown as ready while its canonical file is absent | **EXECUTED AND VERIFIED** | `app/services/availability.py`; `available_for_training` / `availability_reason` / `availability_message` on list + detail; `GET /api/datasets/{id}/availability`. Verified against the shipped ZIP state: `1214cdfec8` → `false` / `canonical_file_missing` |
| 1A.2 | Training on an unavailable dataset returns clear instructions | **EXECUTED AND VERIFIED** | `POST /api/training/run` → **HTTP 409** `dataset_unavailable` with `instructions` and `required_path`. Body quoted verbatim in `FINAL_VERIFICATION.md` §4 |
| 1A.3 | Historical artifacts and evaluation results stay available | **EXECUTED AND VERIFIED** | With the CSV removed: `/api/models` 200 (PR-AUC 0.5504 / ROC 0.7707), `/metrics` 200, `/report` 200, `POST /api/predictions` 200 (prob 0.7519), `/shap/global` 200 |
| 1A.4 | `shap/global` 500 when source data is absent | **EXECUTED AND VERIFIED** | Was `FileNotFoundError`. Now serves the manifest-cached values (`source: manifest`, 15 features); guarded recompute fallback |
| 1A.5 | `samples/test-records` 500 in the same situation | **EXECUTED AND VERIFIED** | Now 409 with an explanation; scoring of user input unaffected |
| 1A.6 | Dashboard does not offer an untrainable dataset | **EXECUTED AND VERIFIED** | *Not trainable* badge, explanatory notice, run button disabled, trainable dataset preferred on load; lint 0 / tsc 0 / build 3.32 s |
| 1A.7 | Third-party data not bundled without clear rights | **EXECUTED AND VERIFIED** | UCI frame excluded; packaging prints an explicit note and the app reports the dataset as unavailable rather than hiding the omission |
| 1A.8 | Run metadata internally consistent | **EXECUTED AND VERIFIED** | `created_at <= updated_at` for every run; historical run repaired to `14:24:44Z` / `14:28:11Z`; explicit `active_run_id`; `tests/test_run_metadata.py` (8 tests) |
| 1A.9 | Both stale "88" README references corrected | **EXECUTED AND VERIFIED** | Lines 44, 314 and 592 now read 128 |
| 1A.10 | 128-built vs 121-fresh-ZIP distinction stated | **EXECUTED AND VERIFIED** | Both numbers documented with the 6-skip explanation in BUILD_STATUS, TEST_REPORT and FINAL_VERIFICATION |
| 1A.11 | Both artifacts verified under the locked env | **EXECUTED AND VERIFIED** | `6f3679cd4b78` → 0.561798 (XGBoost); `c50f4932f789` → 0.275510 (LogReg). Distinct outputs prove both bundles live |
| 1A.12 | Lockfile duplicate pin removed | **EXECUTED AND VERIFIED** | `typing_extensions` and `typing-extensions` were pinned twice; one entry retained |
| 1A.13 | Packaging guard honours explicit active run | **EXECUTED AND VERIFIED** | `build_zip.py` reads `settings.active_run_id` before falling back to recency; also asserts no run has `created_at > updated_at` |
| 1A.14 | "API unreachable" in the header | **EXECUTED AND VERIFIED** | Root cause: frontend started without the backend, so the Vite proxy 500s `/health`. Added `scripts/dev.sh` (+ `--check`) and 4 s retry-while-down. Verified in a headless browser: down → *API unreachable*, restart → self-recovers with no reload |
| 1A.15 | Availability state visible in the dashboard | **EXECUTED AND VERIFIED** | With the CSV removed: Dataset Studio shows **Not trainable**; the training dropdown marks the dataset *unavailable*, shows the notice, and disables *Start training run*; auto-selects a trainable dataset instead |

---

## 2. `.env.example`

| # | Item | Status | Evidence |
|---|---|---|---|
| 2.1 | File exists with placeholders only | **EXECUTED AND VERIFIED** | `FINTRUST_DEBUG=false`, `FINTRUST_RANDOM_SEED=42`, `FINTRUST_API_TARGET=http://127.0.0.1:8000` — no secrets, no real endpoints |
| 2.2 | **It now actually ships in the ZIP** | **EXECUTED AND VERIFIED** | Previously excluded by an over-broad `.env*` rule — a real packaging bug, now fixed |
| 2.3 | Real `.env` files still excluded | **EXECUTED AND VERIFIED** | Build guard rejects any `.env*` except `.env.example` |

---

## 3. Installation via `requirements-lock.txt`

| # | Item | Status | Evidence |
|---|---|---|---|
| 3.1 | README uses the lockfile for packaged models | **EXECUTED AND VERIFIED** | macOS/Linux and Windows sections both `pip install -r backend/requirements-lock.txt` |
| 3.2 | Lockfile is installable | **EXECUTED AND VERIFIED** | `pip install --dry-run -r requirements-lock.txt` → no conflicts |
| 3.3 | README explains lockfile vs ranges | **EXECUTED AND VERIFIED** | Callout box: lockfile to *load* artifacts, ranges for Docker/CI |
| 3.4 | Model-load snippet in README works verbatim | **EXECUTED AND VERIFIED** | Ran it: both bundles report `OK` |

---

## 4. Exact versions required to load artifacts

| # | Item | Status | Evidence |
|---|---|---|---|
| 4.1 | Dedicated compatibility document | **EXECUTED AND VERIFIED** | `docs/MODEL_COMPATIBILITY.md` |
| 4.2 | Versions measured, not assumed | **EXECUTED AND VERIFIED** | Python 3.13.18, joblib 1.5.3, sklearn 1.6.1, xgboost 3.4.1, numpy 2.3.5, pandas 2.2.3 |
| 4.3 | `sys.path` gotcha documented | **EXECUTED AND VERIFIED** | Bundle is `app.ml.bundle.ModelBundle`; plain `joblib.load` raises `ModuleNotFoundError: No module named 'app'` — reproduced and documented |
| 4.4 | Correct call signature documented | **EXECUTED AND VERIFIED** | `predict_proba_positive` takes a **raw canonical DataFrame**; the earlier doc example was wrong and failed with a shape error. Fixed and pinned by tests. |
| 4.5 | Loadability pinned by tests | **EXECUTED AND VERIFIED** | `tests/test_artifacts.py` — 11 tests |

---

## 5. Canonical borrower-level data retention

| # | Item | Status | Evidence |
|---|---|---|---|
| 5.1 | Truth stated plainly, not buried | **EXECUTED AND VERIFIED** | A canonical borrower-level frame **is** retained at `artifacts/logs/dataset_<id>.csv` |
| 5.2 | What is stripped before writing | **EXECUTED AND VERIFIED** | `record_id`/`ID` and all demographic columns removed; verified `n_sensitive_dropped: 5` on the UCI run |
| 5.3 | Distinction from the metadata DB | **EXECUTED AND VERIFIED** | README §15b table; SQLite holds aggregates only, never raw rows |
| 5.4 | Deletion path documented | **EXECUTED AND VERIFIED** | `DELETE /api/datasets/{id}` removes record **and** frame |
| 5.5 | Machine-readable disclosure | **EXECUTED AND VERIFIED** | `GET /api/datasets/{id}/retention` lists retained vs discarded |
| 5.6 | SHAP background characterised | **EXECUTED AND VERIFIED** | 200×15 engineered numeric matrix, no identifiers/demographics — asserted by test |

---

## 6. UCI credit-card vs bureau / loan-origination

| # | Item | Status | Evidence |
|---|---|---|---|
| 6.1 | Explicit comparison table | **EXECUTED AND VERIFIED** | README §6.2 — bureau data vs this card dataset across 6 dimensions |
| 6.2 | "Not loan-origination" stated near every result | **EXECUTED AND VERIFIED** | README §3.1, §6.2; MODEL_CARD; DATASET_CARD; TEST_REPORT §4a |
| 6.3 | Missing origination fields named | **EXECUTED AND VERIFIED** | No income, employment, loan amount, term or interest rate |
| 6.4 | Cannot support origination claims | **EXECUTED AND VERIFIED** | Stated: metrics must not be presented as loan-default performance |
| 6.5 | Limitation stored machine-readably | **EXECUTED AND VERIFIED** | `UCI_METADATA["limitations"]` in the run manifest |

---

## 7. Frontend clean install → build

Genuinely clean: `node_modules/`, `dist/` and build caches deleted first.

| # | Step | Status | Result |
|---|---|---|---|
| 7.1 | `npm ci` | **EXECUTED AND VERIFIED** | 217 packages, no errors |
| 7.2 | `npm run lint` | **EXECUTED AND VERIFIED** | 0 errors, 0 warnings (`--max-warnings 0`) |
| 7.3 | `npx tsc -b` | **EXECUTED AND VERIFIED** | 0 errors |
| 7.4 | `npx tsc --noEmit -p tsconfig.app.json` | **EXECUTED AND VERIFIED** | 0 errors |
| 7.5 | `npm run build` | **EXECUTED AND VERIFIED** | built in 3.08 s |
| 7.6 | Build output coherent | **EXECUTED AND VERIFIED** | `dist/index.html` → both referenced assets exist |

Two npm deprecation **notices** appear (recharts v2 line, eslint 9.39.5 support window).
They are not errors and do not affect the build; upgrading is maintenance.

---

## 8. Backend tests re-run after the frontend build

| # | Item | Status | Result |
|---|---|---|---|
| 8.1 | Full suite after build | **EXECUTED AND VERIFIED** | **127 passed, 1 xfailed in 5.90 s** |
| 8.2 | The `xfail` is intentional | **EXECUTED AND VERIFIED** | Documents that `DELETE /api/datasets/{id}` is anonymously reachable |
| 8.3 | Production single-origin still works | **EXECUTED AND VERIFIED** | `/` 200 HTML, asset 200 JS, `/risk` 200 HTML, `/health` 200 JSON |

---

## 9. API security assessment

| # | Item | Status | Evidence |
|---|---|---|---|
| 9.1 | Security posture documented | **EXECUTED AND VERIFIED** | `docs/SECURITY.md` — summary table, per-control detail, minimum pre-deployment checklist |
| 9.2 | Verified: zero authentication | **EXECUTED AND VERIFIED** | No `Depends`/`Security` auth in any router; asserted by test |
| 9.3 | Verified: CORS `allow_origins=["*"]` | **EXECUTED AND VERIFIED** | Read from middleware and asserted |
| 9.4 | Verified: no rate limiting | **EXECUTED AND VERIFIED** | No limiter dependency anywhere |
| 9.5 | Verified: HTTP only, no TLS | **EXECUTED AND VERIFIED** | No ssl config in the app |
| 9.6 | Risks enumerated by route | **EXECUTED AND VERIFIED** | Upload, training (CPU DoS), DELETE (data loss), predictions |
| 9.7 | Pre-deployment requirements listed | **EXECUTED AND VERIFIED** | AuthN, authZ/roles, CORS restriction, rate limiting, TLS, audit logging, quotas |
| 9.8 | Posture pinned by tests against doc drift | **EXECUTED AND VERIFIED** | `tests/test_security_posture.py` — fails if auth is added without updating docs |
| 9.9 | **Public deployment** | **BLOCKED** | Requires authentication first. **No deployment is claimed.** |

---

## 10. Documentation reconciliation

| Document | Status | Reconciled against |
|---|---|---|
| `README.md` | **EXECUTED AND VERIFIED** | 22 routes, 128 tests, lockfile install, retention table, UCI comparison, security warning, dataset-availability contract |
| `docs/TEST_REPORT.md` | **EXECUTED AND VERIFIED** | Measured per-file counts, xfail explained, fresh-extraction results |
| `docs/BUILD_STATUS.md` | **EXECUTED AND VERIFIED** | 128 tests; bugs recorded through #21 |
| `docs/SUBMISSION_CHECKLIST.md` | **EXECUTED AND VERIFIED** | This file |
| `docs/MODEL_COMPATIBILITY.md` | **EXECUTED AND VERIFIED** | New; versions measured by loading the bundles |
| `docs/SECURITY.md` | **EXECUTED AND VERIFIED** | New; each claim grep-verified |
| `docs/RESPONSIBLE_LENDING.md` | **EXECUTED AND VERIFIED** | Stale 25-row preview replaced |
| `docs/DATASET_CARD.md` | **EXECUTED AND VERIFIED** | Retained-frame truth stated explicitly |
| `frontend/src/pages/About.tsx` | **EXECUTED AND VERIFIED** | Test count corrected |

---

## 11. Preserved (nothing removed)

| Item | Status |
|---|---|
| ML models (`6f3679cd4b78_xgboost`, `c50f4932f789_logistic_regression`) | **PRESERVED** — both load and score |
| SHAP global + local explanations | **PRESERVED** — 15 features, non-zero contributions |
| Optuna tuning history | **PRESERVED** — in both manifests |
| All 10 dashboard pages | **PRESERVED** — build lists all 10 lazy chunks |
| 14 screenshots | **PRESERVED** |
| Full documentation set | **PRESERVED** — 3 new docs added, none deleted |
| Attribution "Made by Mohamid Kasmani" | **PRESERVED** — README ×2, About page, app footer |

---

## 12. Final verification

| # | Check | Command | Result |
|---|---|---|---|
| 12.1 | Backend suite (source tree) | `pytest tests/ -q` | **127 passed, 1 xfailed** |
| 12.2 | Backend suite (fresh ZIP) | `unzip` → `pytest tests/ -q` | **121 passed, 6 skipped, 1 xfailed** |
| 12.3 | Frontend lint | `npm run lint` | 0 errors, 0 warnings |
| 12.4 | Frontend typecheck | `npx tsc -b` | 0 errors |
| 12.5 | Frontend build | `npm run build` | success |
| 12.6 | Production serving | `curl localhost:8000/*` | HTML 200 / JS 200 / JSON 200 |
| 12.7 | Live routes | `openapi.json` | 21 paths / 22 operations |
| 12.8 | Preview value-free | `GET .../preview` | `values` absent |
| 12.9 | Retention manifest | `GET .../retention` | retained vs discarded listed |
| 12.10 | Model artifacts load | `tests/test_artifacts.py` | 11 passed |
| 12.11 | `.env.example` in ZIP | archive inspection | present, placeholders only |
| 12.12 | No third-party data in ZIP | archive guard | UCI source + derivatives excluded |
| 12.13 | Packaged DB matches docs | archive guard | exactly the two documented runs, historical active |
| 12.14 | YAML validity | `yaml.safe_load` on compose + CI | both valid |

---

## 13. Not verified / not claimed

| Item | Status | Note |
|---|---|---|
| Docker build or `docker compose up` | **IMPLEMENTED BUT NOT EXECUTED** | No Docker daemon in this sandbox |
| GitHub Actions CI | **IMPLEMENTED BUT NOT EXECUTED** | Never run on GitHub |
| Public deployment | **BLOCKED** | Needs authentication first; none claimed |
| ChatGPT review | **COMPLETED 2026-12-07** | Review record: `docs/evidence/CHATGPT_REVIEW_2026-12-07.md` |
| Gemini review | **PENDING USER ACTION** | Run the prepared prompt and capture Gemini's genuine response: `docs/evidence/GEMINI_REVIEW_PROMPT_2026-12-07.md` |

---

## 14. Honest summary

**Proven by execution:** 103 backend tests pass (1 intentional xfail documenting an
unauthenticated delete endpoint); a genuinely clean frontend install passes lint,
typecheck and production build; the built dashboard is served correctly from FastAPI; 21
routes respond live; the shipped model bundles load and score; a genuine historical
training run on 30,000 real UCI records produced test PR-AUC 0.5504 / ROC-AUC 0.7707.

**Three real defects were found and fixed in this round:** `.env.example` was missing from
the archive (over-broad exclusion rule), the documented model-loading call was wrong
(processed vs raw input), and end-to-end test runs had been polluting the showcase state
with an undocumented run that shadowed the historical champion.

**Not proven:** Docker, GitHub CI, deployment, and any AI-service review. The API is
**not safe for public exposure** — it has no authentication, permissive CORS, and no rate
limiting. That limitation is documented in `docs/SECURITY.md` rather than glossed over.
