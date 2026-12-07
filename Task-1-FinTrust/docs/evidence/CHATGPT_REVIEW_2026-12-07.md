# FinTrust — ChatGPT Engineering Review Record

**Status:** COMPLETED  
**Review date:** 7 December 2026  
**Product:** ChatGPT  
**Model:** GPT-6  
**Project:** FinTrust — Growfinix Task 1, Automated Credit Risk & Loan Default Prediction Engine  
**Author:** Mohamid Kasmani

## 1. Review scope

This review addresses the two ChatGPT contributions described in the Growfinix Task 1 brief:

1. Review model behaviour using aggregated training, validation and held-out test metrics.
2. Review the SHAP explanations and the design of the project's custom feature transformers.

The review inspected the existing project source and documentation, including:

- `backend/app/ml/feature_engineering.py`
- `backend/app/ml/preprocessing.py`
- `backend/app/ml/optimize.py`
- `backend/app/ml/train.py`
- `backend/app/ml/splitting.py`
- `backend/app/ml/evaluate.py`
- `backend/app/ml/explain.py`
- `backend/app/ml/validation.py`
- `docs/FEATURE_DICTIONARY.md`
- `docs/MODEL_CARD.md`
- `artifacts/reports/6f3679cd4b78_manifest.json`
- `artifacts/reports/c50f4932f789_manifest.json`
- SHAP plot: `artifacts/plots/6f3679cd4b78/shap_beeswarm.png`

**Data shared with the reviewer:** project source code, model manifests, aggregate metrics, feature definitions and aggregate SHAP plots. No individual borrower rows, names, identifiers, uploaded raw borrower files, credentials or `.env` secrets were used as review inputs.

**Important scope limitation:** This is an engineering review of the implementation and reported experiment outputs. It is not an independent re-run of every model in the exact locked environment, a third-party model validation, a fairness audit, or approval for real credit decisions.

## 2. Model behaviour review

### 2.1 Historical UCI configuration

The historical run is `6f3679cd4b78`, using the UCI Default of Credit Card Clients dataset. The manifest reports 30,000 records, a default prevalence of approximately 22.12%, and a stratified train/validation/test split of 19,200 / 4,800 / 6,000 records.

| Model | CV PR-AUC (Optuna best) | Validation PR-AUC | Test PR-AUC | Test ROC-AUC | Train-to-validation PR-AUC gap |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.4994 | 0.4831 | 0.4946 | 0.7388 | 0.0166 |
| Random Forest | 0.5457 | 0.5442 | 0.5438 | 0.7687 | 0.0618 |
| XGBoost | 0.5453 | 0.5423 | 0.5504 | 0.7707 | 0.0472 |

**Evidence-based interpretation:**

- The positive-class prevalence is about 0.221. The XGBoost test PR-AUC of 0.5504 is about 2.49 times that prevalence baseline. This shows useful ranking signal on this specific held-out dataset, not production-grade lending validity.
- Random Forest and XGBoost are close. Their test PR-AUC differs by about 0.0066, so the results do not show a large separation between those two models.
- The train-to-validation gaps are approximately 0.0166 for Logistic Regression, 0.0618 for Random Forest and 0.0472 for XGBoost. The tree models show some generalisation gap, with Random Forest's gap the largest; the evidence does not support describing the historical XGBoost run as severely overfit.
- The XGBoost test PR-AUC and ROC-AUC are slightly higher than its validation values. That is possible from sampling variation and should not be described as proof that the model improves on unseen populations.

**Champion-selection clarification:** The training code ranks validation PR-AUC, then applies a stability preference: if a model is within 0.005 PR-AUC of the best, higher validation ROC-AUC wins. In this run, Random Forest validation PR-AUC (0.5442) is slightly above XGBoost (0.5423), but the gap is within 0.005 and XGBoost has slightly higher validation ROC-AUC (0.7684 versus 0.7676). That explains the XGBoost choice. The stored narrative string says XGBoost achieved the “highest validation PR-AUC”; that wording is not strictly accurate. The implemented tie-band rule, rather than that sentence, is the accurate explanation. No code or report wording was changed as part of this review because the project was frozen at the owner's request.

### 2.2 Operating-threshold and calibration interpretation

For the historical XGBoost base model at threshold 0.50, the test metrics are:

- Precision: 0.4613
- Recall: 0.6285
- F1: 0.5321
- ROC-AUC: 0.7707
- PR-AUC: 0.5504
- Confusion matrix: TN 3,699; FP 974; FN 493; TP 834

The isotonic calibration step was fitted on the validation split (4,800 rows; 1,062 positive cases), not the test set. The test Brier score moved from 0.18303 for the base model to 0.13629 for the calibrated output, a reduction of approximately 25.5%.

At the same numerical threshold of 0.50, the calibrated output has precision 0.6452 and recall 0.3768. This is a meaningful operating-point shift: calibration improved the reported probability error (Brier score), but the same 0.50 cutoff now identifies fewer default cases and has higher precision. It would be inaccurate to summarize calibration as simply “improving all classification metrics.” Threshold choice is a separate decision that depends on the use case and the costs of false positives and false negatives. The project's disclaimer that illustrative cost weights are not lender policy is appropriate.

### 2.3 Synthetic demonstration configuration

The synthetic run `c50f4932f789` is correctly distinguished from historical performance evidence. Its held-out PR-AUC values are about 0.3697 for Logistic Regression, 0.3022 for Random Forest and 0.3033 for XGBoost, against an approximately 22% generated positive rate. The manifest shows a large Random Forest train-to-validation PR-AUC gap (about 0.524) and a substantial XGBoost gap (about 0.292). This is useful evidence that the application exposes overfitting in the synthetic demonstration. These metrics must not be presented as real-world credit performance because the synthetic label is generated by a known formula.

## 3. SHAP review

The historical XGBoost run reports global mean absolute SHAP values for 200 explained records. The leading features are:

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | `delinq_max` | 0.3067 |
| 2 | `pay_mean` | 0.1809 |
| 3 | `delinq_mean` | 0.1479 |
| 4 | `delinq_recent_count` | 0.1295 |
| 5 | `delinq_streak` | 0.1237 |
| 6 | `pay_to_bill_min` | 0.1213 |
| 7 | `bill_volatility` | 0.1113 |
| 8 | `bill_mean` | 0.1086 |
| 9 | `bill_trend` | 0.0731 |
| 10 | `delinq_count_late` | 0.0435 |

**Evidence-based interpretation:** delinquency severity/history features dominate the mean absolute attribution ranking. This is directionally plausible for a next-period credit-card default dataset, where prior repayment behaviour is directly relevant. Payment and statement dynamics also contribute, but their relative importance is lower in this run.

**What the bar ranking does not show:** mean absolute SHAP magnitude gives average contribution size, not direction. Direction should be read from the beeswarm: the horizontal SHAP position shows whether a value moves the model output up or down; point colour encodes low-to-high feature values. The supplied beeswarm visually suggests that higher delinquency severity/history values often push the model output toward the positive/default class, while higher `pay_mean` values often push it in the opposite direction in this sample. This is an association learned by this model on this dataset, not a causal effect or a universal credit rule.

**SHAP cautions:**

- Correlated delinquency features can share or redistribute attribution; rankings should not be interpreted as independent effects.
- SHAP explains the fitted base estimator's output scale. It does not directly explain the isotonic-calibrated probability transformation, and the project documentation appropriately discloses that distinction.
- A global summary over 200 records does not establish fairness, causality, stability across populations, or suitability for adverse-action reasons.
- For this UCI dataset, the trained historical pipeline's listed feature set does not contain DTI or loan-to-income: the UCI data lacks the income and loan fields required for those features. The feature-engineering framework supports such features when a dataset supplies them, but they should not be claimed as active inputs in this historical run.

## 4. Custom transformer review

### Confirmed strengths

1. `FinancialFeatureTransformer` follows the scikit-learn `BaseEstimator` / `TransformerMixin` interface and returns a deterministic feature order.
2. Its feature calculations are value-stateless: `fit()` records input-column and availability metadata but does not calculate medians, scales or target-dependent statistics.
3. `ColumnPruner`, `SimpleImputer` and optional `StandardScaler` are inside the preprocessing pipeline. These learned steps are fitted within each CV fold or training partition, which is the correct pattern for preventing preprocessing-statistic leakage.
4. The target and record ID are not emitted by the feature transformer. The upstream canonical mapping also drops identifiers and sensitive columns before modelling.
5. Safe division converts zero/missing denominators and infinite results to `NaN`; absent optional fields are emitted as missing and can be pruned/imputed using training-fold statistics.
6. The custom classes are defined at module scope, which is compatible with joblib serialization when the same project module path and compatible package environment are available.

### Risks and limitations identified

| Finding | Assessment | Explanation |
|---|---|---|
| Missing delinquency values are treated as not late in count/streak logic | Confirmed behaviour; conditional data risk | Comparisons such as `NaN >= 1` evaluate false, so missing recent statuses can reduce counts or reset a streak to zero. This is not an issue for a complete status-history row, but can understate delinquency when history is partially missing. |
| Non-contiguous bill/payment periods | Confirmed edge-case limitation | The paired-period list is generated using `range(1, len(avail_bills) + 1)`, which assumes period numbers start at 1 and are contiguous. A sparse history such as periods 1, 3 and 6 may omit later available periods despite the general comment that available periods are used. |
| Negative income in ratios | Confirmed mismatch between documentation and implementation | Validation warns about negative income but does not reject it. `_safe_divide` only excludes zero/missing denominators, while the feature dictionary says income <= 0 gives `NaN`. A negative income value can therefore produce a negative DTI or payment-to-income value. |
| Loan amount, term and interest rate passthrough | Dataset-conditional policy consideration | Those fields are passed through when present, despite a transformer comment suggesting they are excluded by default. They are absent from the UCI historical dataset and therefore are not in this run's fitted feature list. If used on another dataset, the documented responsible-lending policy should govern their use. |
| Numeric averaging of repayment-status codes | Known modelling assumption | `delinq_mean` and `delinq_trend` treat ordinal repayment-status codes numerically. This can be useful as a compact signal, but equal distances between status codes are not guaranteed. The feature dictionary already cautions that the codes are ordinal. |
| XGBoost class weight within Optuna CV | Mild methodological caveat | `scale_pos_weight` is computed once from the outer training labels and reused within inner CV. Each fold's validation-label prevalence therefore contributes to the weight used in that fold. This is not feature/target leakage into predictors, but fold-specific class-weight calculation would be more strictly isolated. |
| Sparse Optuna search | Scope limitation, not defect | 12 trials per model and 3-fold stratified CV provide a reproducible demonstration, not an exhaustive hyperparameter search. |

`SafeRatioTransformer` is a separate helper class in the same module; it is stateless and uses the same safe-division helper, but it is not a step in the current main preprocessor pipeline. The production feature calculations are performed by `FinancialFeatureTransformer`.

## 5. Overall ChatGPT conclusion

The existing project demonstrates a coherent end-to-end supervised-learning workflow: stratified splits, training-fold preprocessing, class-imbalance handling, Optuna tuning on training data, validation-based model selection, held-out test reporting, calibration, and global/local SHAP explainability.

The historical UCI experiment shows useful ranking performance against the dataset's 22.12% default prevalence, with XGBoost and Random Forest close to one another. Calibration improves the Brier score but changes the precision/recall balance at a fixed threshold. The custom transformer design is generally sound for the complete UCI history used in the shipped historical run, with edge cases for partially missing/sparse histories and negative inputs recorded above.

The project must continue to be presented as an educational credit-card default modelling prototype. The UCI dataset is from one institution in Taiwan and dates to 2005; it is not a contemporary credit-bureau loan-origination dataset. No result here justifies automated credit approval or rejection.

**Review disposition:** Completed. The owner requested that the current code be frozen. No source-code changes were made as part of this review; findings are recorded transparently for presentation and limitations.

## 6. Evidence and reproducibility

- Review source: current FinTrust ZIP supplied in this conversation.
- Aggregate run: `6f3679cd4b78` (historical UCI configuration).
- Aggregate comparison run: `c50f4932f789` (synthetic demonstration).
- SHAP source image: `artifacts/plots/6f3679cd4b78/shap_beeswarm.png`.
- No borrower-level data was used in this review.
- A screenshot of the ChatGPT review conversation may be captured by the author and stored alongside this record if Growfinix requests visual proof of the AI interaction.

**Made by Mohamid Kasmani**
