# Model Artifact Compatibility

Exact environment required to load the model artifacts shipped in this repository.
Everything below was determined by actually loading the bundles, not assumed.

---

## 1. Why this matters

The shipped models are **joblib pickles**. A pickle records the *import path* of the
classes it contains, so loading one is sensitive to:

- the Python version that wrote it,
- the versions of scikit-learn / xgboost / numpy / pandas, which define the internals
  of the objects being unpickled,
- the availability of FinTrust's own classes (`app.ml.bundle.ModelBundle`).

A mismatch can fail outright, or worse, load with subtly wrong behaviour. Pin the
environment if you intend to reuse the trained models.

---

## 2. Verified environment

Verified on 2026-12-07 by loading both bundles and scoring a record end-to-end.

| Component | Version | Notes |
|---|---|---|
| Python | **3.13.18** | Built and tested on 3.13. Requires **≥ 3.11** (syntax) |
| joblib | **1.5.3** | Serialisation format |
| scikit-learn | **1.6.1** | Calibration is wrapped in `FrozenEstimator`; treat 1.6.1 as the supported version |
| xgboost | **3.4.1** | `tree_method='hist'`; saved booster must match major version |
| numpy | **2.3.5** | NumPy 2 ABI |
| pandas | **2.2.3** | |
| shap | 0.54.1 | Required to *explain*, not to *load* |
| optuna | 5.1.0 | Required to *retrain*, not to *load* |

Full transitive pins: [`backend/requirements-lock.txt`](../backend/requirements-lock.txt)
(54 exact pins).

---

## 3. The one critical gotcha: `sys.path`

The artifacts are **not** plain estimators. They are `app.ml.bundle.ModelBundle`
instances, so unpickling needs the FinTrust backend importable.

```python
import joblib
joblib.load("artifacts/models/6f3679cd4b78_xgboost.joblib")
# ModuleNotFoundError: No module named 'app'
```

This is expected, not corruption. Load from the backend directory, or put it on the path:

```bash
cd backend
PYTHONPATH=. python -c "
import joblib
b = joblib.load('../artifacts/models/6f3679cd4b78_xgboost.joblib')
print(type(b).__name__, b.is_calibrated, b.calibration_method, len(b.feature_names))
"
# ModelBundle True isotonic 15
```

Running the app is unaffected — the API process already has `backend/` on its path.

---

## 4. What is inside a bundle

| Attribute | Type | Example (run `6f3679cd4b78`) |
|---|---|---|
| `base_pipeline` | sklearn `Pipeline` | preprocessing + XGBClassifier |
| `champion` / `champion_label` | str | `xgboost` / `XGBoost` |
| `is_calibrated` | bool | `True` |
| `calibration_method` | str | `isotonic` |
| `feature_names` | list | 15 engineered features |
| `background_processed` | ndarray | shape `(200, 15)` — SHAP background |
| `run_id` | str | `6f3679cd4b78` |
| `seed` | int | 42 |

### How to call it correctly

`predict_proba_positive(X)` expects a **canonical raw DataFrame** — the same shape the
API builds — not the already-processed `background_processed` matrix. The pipeline does
its own feature engineering and imputation inside.

```python
import joblib, pandas as pd, numpy as np

b = joblib.load("../artifacts/models/6f3679cd4b78_xgboost.joblib")
X = pd.DataFrame([{"credit_limit": 50000, "delinq_0": 2,
                   "bill_amt_1": 12000, "pay_amt_1": 800}])   # missing fields -> NaN
print(b.predict_proba_positive(X))
```

Passing `background_processed` instead raises
`ValueError: Shape of passed values is (n, 15), indices imply (n, 19)` — the transformer
expects the 19 raw canonical columns and derives the 15 engineered features itself.

`predict_proba_positive()` and `predict_model()` are the supported access points — do
not reach into `base_pipeline` directly if you want calibrated probabilities.

**Privacy note:** `background_processed` is a preprocessed numeric matrix of engineered
features only and is only meaningful to the SHAP explainer. It contains no identifiers
and no demographic columns.

---

## 5. Installation for artifact compatibility

Use the lockfile, not the ranges, when you want the **exact** environment that produced
the shipped models:

```bash
cd FinTrust

python3.13 -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1

pip install -r backend/requirements-lock.txt
```

`backend/requirements.txt` carries compatible ranges and is intended for Docker/CI, where
a fresh resolution is fine. It is **not** guaranteed to reproduce the exact artifact
environment.

### Verify the load before trusting it

```bash
cd backend && PYTHONPATH=. python -c "
import joblib
for name in ('6f3679cd4b78_xgboost', 'c50f4932f789_logistic_regression'):
    b = joblib.load(f'../artifacts/models/{name}.joblib')
    assert len(b.feature_names) > 0
    print(f'{name}: OK  calibrated={b.is_calibrated} features={len(b.feature_names)}')
"
```

Expected: both bundles load and report `OK`.

---

## 6. Cross-version behaviour

| Change | Effect |
|---|---|
| Same pins, any OS | Loads. Pickles are architecture-independent here. |
| scikit-learn 1.5 → 1.6 | **Do not downgrade.** `FrozenEstimator` did not exist in 1.5. |
| scikit-learn minor bump | Usually loads; re-run the verify snippet. Retraining is cleaner. |
| NumPy 1.x | **Will fail** — the environment is NumPy 2 (`_core` ABI). |
| Python 3.10 | **Will fail** — the codebase uses 3.11+ syntax. |
| xgboost major change | Re-verify; booster serialisation is not guaranteed stable across majors. |

If a load fails, the honest fix is to retrain in your environment:

```bash
python scripts/train.py --rows 3000 --trials 12 --seed 42
```

Retraining is deterministic for a given seed, so you will reproduce the documented
synthetic metrics.

---

## 7. Related documents

- [`BUILD_STATUS.md`](BUILD_STATUS.md) — what was executed vs configured
- [`TEST_REPORT.md`](TEST_REPORT.md) — test and build evidence
- [`MODEL_CARD.md`](MODEL_CARD.md) — what each model is and is not
