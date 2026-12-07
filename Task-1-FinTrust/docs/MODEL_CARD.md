# Model Card — FinTrust Champion Model

This card follows the structure of the Mitchell et al. (2019) model-card framework.

**Two configurations are documented, and they are never conflated:**

| # | Configuration | Dataset | Run ID | Real performance evidence? |
|---|---|---|---|---|
| A | Historical public dataset | UCI Default of Credit Card Clients (30,000 real records) | `6f3679cd4b78` | **Yes** — genuine held-out test set |
| B | Synthetic demonstration | bundled generator (3,000 simulated records) | `c50f4932f789` | **No** — illustrates the pipeline only |

All numbers below are copied from the actual run manifests in `artifacts/reports/`;
retrieve current values from the dashboard **Model Comparison** page or
`python scripts/evaluate.py`.

---

## 1. Model details

| Field | Value |
|---|---|
| **A: historical champion** | **XGBoost 3.4.1**, `tree_method='hist'`, `scale_pos_weight` from training rows |
| **B: synthetic champion** | Logistic Regression, `class_weight='balanced'` |
| Task | Binary classification — probability of default |
| Framework A | scikit-learn 1.6.1 Pipeline (`FinancialFeatureTransformer → ColumnPruner → SimpleImputer → XGBClassifier`), wrapped in `CalibratedClassifierCV` |
| Framework B | scikit-learn 1.6.1 Pipeline (`FinancialFeatureTransformer → ColumnPruner → SimpleImputer → StandardScaler → LogisticRegression`) |
| Output | Probability in [0.001, 0.999] after calibration |
| Calibration | Isotonic via `FrozenEstimator`, fitted on the **validation split only**; reports `calibrated: false` with a reason if it cannot fit |
| Hyperparameters | Optuna TPE, 12 trials (run A) / 8 trials (run B), 3-fold stratified CV on training rows only |
| Seed | 42 (sampler, splits, model) |
| Features | 15 engineered financial features in run A (6-period history), 19 in run B (7-period history) — see Feature Dictionary |
| Persistence | `artifacts/models/{run_id}_{model}.joblib` (ModelBundle) |

### Trained challengers (same run, for comparison)

| Model | Imbalance handling |
|---|---|
| Random Forest (`balanced_subsample`) | depth and leaf-size constrained, Optuna-tuned |
| XGBoost | `scale_pos_weight = n_neg / n_pos` from training rows, Optuna-tuned |

---

## 2. Intended use

**Primary use.** Educational demonstration of an end-to-end credit-risk ML workflow:
data validation, feature engineering, cost-sensitive learning, hyperparameter tuning,
evaluation, calibration and SHAP explainability.

**Secondary use.** Portfolio evidence of ML engineering practice for the Growfinix
internship.

**Out-of-scope uses.**

- Any real credit decision — approval, rejection, limit setting, pricing.
- Screening for employment, housing, insurance or immigration.
- Regulatory reporting or capital modelling.
- Research conclusions about real borrower behaviour.
- Any use where a person could be harmed by the model's output.

---

## 3. Evaluation

### Data split (from the verified run)

| Split | Rows | Defaults | Default rate |
|---|---|---|---|
| Train | 1,920 | 420 | 21.9% |
| Validation | 480 | 105 | 21.9% |
| Test | 600 | 131 | 21.8% |

Stratified random split, seed 42. Test set opened once, after all tuning and selection.

---

### 3A. Configuration A — historical public dataset (run `6f3679cd4b78`) ⭐

This is the configuration with **real performance evidence**.

| Split | Rows | Positives | Default rate |
|---|---|---|---|
| Train | 19,200 | 4,247 | 22.12% |
| Validation | 4,800 | 1,062 | 22.13% |
| Test (opened once) | 6,000 | 1,327 | 22.12% |

**Test-set metrics (threshold 0.50, from actual predictions):**

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.4946 | 0.7388 | 0.449 | 0.595 | — |
| Random Forest | 0.5438 | 0.7687 | 0.486 | 0.595 | — |
| **XGBoost (champion)** | **0.5504** | **0.7707** | **0.461** | **0.628** | **0.532** |

Champion confusion matrix at 0.50: TN 3,699 · FP 974 · FN 493 · TP 834.
Specificity 0.792, false-positive rate 0.208.

**Calibration:**

| Comparison | Brier score |
|---|---|
| Base model, validation | 0.1830 |
| Base model, test | 0.1830 |
| Calibrated deployed model, test | **0.1363** |

Isotonic calibration (fitted on the validation split only via `FrozenEstimator`)
reduced the test Brier score by ~25.5%, so predicted probabilities track observed
default rates more closely.

**Interpretation.** PR-AUC 0.55 against a 22% base rate is a genuine ~2.5× lift over
random ranking and is in line with published results on this dataset family. It is a
credible academic result — **not** a production credit model, because the data is
credit-card repayment from one institution in 2005 and carries none of the
loan-origination fields a real underwriting model would use.

**Top SHAP signals** (mean |SHAP| over 200 explained samples): `delinq_max`,
`pay_mean`, `delinq_recent_count`, `delinq_mean`, `delinq_streak`, `bill_volatility`.
Repayment history dominates — which is what one expects from this dataset and is a
useful sanity check that the model learned real structure rather than noise.

**Documented limitations.** No income, employment, loan amount, term or interest rate;
single institution, single country, 2005 vintage; credit-card behaviour rather than loan
origination. Do not generalise these numbers to loan default.

---

### 3B. Configuration B — synthetic demonstration (run `c50f4932f789`)

Illustrates the pipeline; **carries no real-world performance evidence** because the
label is generated from a known formula.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.3697** | **0.6882** | 0.325 | 0.656 | — |
| Random Forest | 0.3022 | 0.6567 | 0.340 | 0.527 | 0.413 |
| XGBoost | 0.3033 | 0.6656 | 0.321 | 0.687 | 0.438 |

A larger 12-trial synthetic run executed during development produced PR-AUC 0.3694 /
ROC-AUC 0.6889 with Brier 0.2293 → 0.1624 after calibration. That run's artifacts were
removed during the final cleanup, so only the figures are quoted, not a run ID.

**Interpretation.** Because the label comes from a known generating formula, these
numbers measure how well the pipeline recovers that formula — not how well it would
predict real borrower behaviour. The Random Forest's large train→validation gap
(0.524) shows it memorised the training data; the dashboard reports this rather than
hiding it.

---

## 4. Training data

- **Configuration A:** UCI "Default of Credit Card Clients" — 30,000 real records,
  25 columns, 22.12% default rate. Downloaded, parsed (`header=1, engine='xlrd'`),
  mapped, and trained. Provenance flagged `historical_public`, `is_synthetic: false`.
- **Configuration B:** bundled synthetic generator — 3,000 records, 25 columns,
  ~22% default rate, deterministic with seed 42, labeled
  `SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA`.

See `DATASET_CARD.md` for both datasets' provenance, mapping and limitations.

The optional UCI credit-card dataset (30,000 records, Taiwan, 2005) can be substituted;
metrics will differ materially and should be re-derived, not assumed.

---

## 5. Features and provenance

Features are computed at scoring time from fields available in the dataset: debt-to-income,
utilisation, delinquency aggregates (max, counts, recency, trend, streak), payment-to-bill
ratios, shortfall, bill dynamics and payment depth.

Protected attributes are excluded. No feature is derived from the target, the record ID,
or any post-outcome field. Full formulas and caveats:
`docs/FEATURE_DICTIONARY.md`.

---

## 6. Ethical considerations

| Risk | Mitigation in this build |
|---|---|
| Treating scores as decisions | Human-review notices on every prediction surface; no auto-approval workflow exists. |
| Protected-attribute use | Demographic columns detected and excluded; never inferred from proxies. |
| Proxy discrimination | Documented in Responsible AI; SHAP surfaced so reviewers can inspect reliance. |
| Historical bias in labels | Dataset card explains label bias and population limits. |
| False certainty | Probabilities clipped to [0.001, 0.999]; calibration reported; limitations stated. |
| Privacy | No PII required; no raw rows logged; predictions store features only. |
| Regulatory over-claim | Explicit statement that no compliance is claimed with any regulation. |

---

## 7. Limitations

1. **Synthetic data.** Performance reflects a known generative formula, not real credit
   behaviour.
2. **Modest discrimination.** PR-AUC 0.37 / ROC-AUC 0.69 is weak-to-moderate.
3. **No fairness audit.** No lawful group labels exist in the demo data; disparate impact
   is unmeasured.
4. **No temporal validation.** Random split only; a production model would need
   out-of-time validation.
5. **No drift monitoring.** A deployed model would require population-stability, calibration
   drift and outcome monitoring.
6. **Calibration/explanation split.** SHAP explains the base estimator; the deployed
   probability is calibrated, so they can differ slightly.
7. **Small validation split.** Calibration stability is limited at 480 rows.
8. **No reject inference.** Datasets of approved applicants omit those never granted credit.

---

## 8. Human oversight requirements

Any use of these outputs in a real workflow would require, at minimum:

- a qualified credit analyst reviewing each flagged case,
- a documented adverse-action reason process,
- an appeal and data-correction channel,
- periodic independent validation,
- model-risk governance sign-off,
- jurisdiction-specific legal review.

FinTrust itself implements none of these processes; it only states that they are
required.

---

## 9. Reproduction

```bash
python scripts/generate_demo_data.py --rows 3000 --seed 42
python scripts/train.py --rows 3000 --trials 12 --seed 42
python scripts/evaluate.py
```

Every metric above is regenerated by these commands; the manifest records seed, split
sizes, class weights, parameters and dataset fingerprint so the run is auditable.

**Made by Mohamid Kasmani**
