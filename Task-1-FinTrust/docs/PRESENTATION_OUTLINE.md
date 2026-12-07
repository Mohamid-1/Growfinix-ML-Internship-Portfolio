# Presentation Outline — FinTrust (7 slides)

A 6–8 minute walkthrough for the Growfinix internship review. Every number below comes
from the verified run in `docs/TEST_REPORT.md`. Do not add performance claims that were
not measured.

---

## Slide 1 — Problem & framing

**Purpose.** Make clear what is being built and what it is not.

- Title: *FinTrust — Automated Credit Risk & Loan Default Prediction*
- The problem: lenders must estimate default probability from limited, noisy signals.
- The internship objective: design an **end-to-end ML system** — algorithm choice,
  overfitting control, reproducible pipelines, tuning, explainability.
- The boundary: decision **support**, not decisions. Educational prototype, human review
  required.
- Speaker note: state up front that the demo uses synthetic data.

---

## Slide 2 — Data and pipeline

**Purpose.** Show that data handling is engineered, not ad hoc.

- Two data paths: seeded synthetic generator (default) and any licensed CSV upload.
- Automatic column mapping to canonical fields; demographics excluded by policy.
- Validation catches: missing target, non-binary target, single class, duplicate columns,
  excessive missingness, unique-ID leakage.
- Splitting: stratified train 64% / validation 16% / test 20%, seed 42, verified counts.
- Message: *the test set is opened once, at the very end.*

---

## Slide 3 — Feature engineering

**Purpose.** Demonstrate domain reasoning, not just library calls.

- 19 engineered features across four families:
  - **Affordability** — DTI, payment-to-income, loan-to-income
  - **Utilisation** — utilisation / balance-to-limit, limit-per-income
  - **Delinquency** — max severity, counts, recency, trend, consecutive streak
  - **Payment behaviour** — pay-to-bill mean/min, shortfall, bill trend and volatility
- Every formula documented with assumptions and zero/missing handling.
- Absent fields are emitted as missing and reported — never fabricated.
- Hand-calculated unit tests for each formula.
- Speaker note: mention the positional-division bug as an example of why tests matter.

---

## Slide 4 — Models and imbalance

**Purpose.** Explain the modelling decisions and the honest comparison.

| Model | Imbalance handling |
|---|---|
| Logistic Regression | `class_weight='balanced'` + scaling |
| Random Forest | `class_weight='balanced_subsample'`, constrained depth |
| XGBoost | `scale_pos_weight` from training counts |

- Cost-sensitive learning fitted on training rows only; validation/test never resampled.
- Why accuracy is misleading at a 22% default rate.
- Why PR-AUC and default recall lead the evaluation.

---

## Slide 5 — Optuna tuning and overfitting control

**Purpose.** Show disciplined optimisation.

- TPE sampler, seeded; 12 trials per model; 3-fold stratified CV **on training data only**.
- Objective: average precision (PR-AUC).
- Results table: train vs validation gap per model.
- The finding worth presenting: **Random Forest gap 0.524** — the tuned tree ensemble
  memorised the training data and lost to the regularised linear model. The dashboard
  displays this rather than hiding it.
- Selection rule declared in advance; champion chosen on validation only.

---

## Slide 6 — Results, calibration, thresholds, SHAP

**Purpose.** Present measured outcomes and the explainability story.

- Champion: Logistic Regression.
- Test: PR-AUC 0.3694 · ROC-AUC 0.6889 · recall 0.664 · precision 0.335 · F1 0.445.
- Calibration: isotonic fitted on validation; test Brier **0.2293 → 0.1624**.
- Threshold: at 0.50 an illustrative 1:5 cost ratio suggests ≈ 0.23; the tool makes the
  trade-off visible rather than asserting a policy number.
- SHAP: global mean|SHAP| ranks `pay_to_bill_mean` first; per-record waterfall shows the
  factors pushing one score up or down.
- Caveat to state aloud: SHAP is association, not causation.

---

## Slide 7 — Responsible lending & demo

**Purpose.** Close on governance and show the working product.

- Protected attributes excluded; never inferred; no group fairness claim made (no lawful
  labels in demo data).
- Proxy risk acknowledged: credit limit and interest rate encode lenders' past decisions.
- Human-review notice on every prediction surface; no approve/reject endpoint exists.
- Honest limitations: synthetic data, modest discrimination, no temporal validation,
  no drift monitoring, no regulatory compliance claimed.
- **Live demo path:** Dataset Studio → Training (live logs) → Comparison → Risk Assessment
  (score + SHAP) → Threshold slider → Responsible AI.
- Credits: **Made by Mohamid Kasmani** · Built for @GrowfinixTechnology.

---

## Anticipated questions

| Question | Answer |
|---|---|
| "Why did the simplest model win?" | Small synthetic dataset with a largely linear signal; tree ensembles overfit (gap 0.52) and the regularised linear model generalised better. |
| "Is 0.37 PR-AUC good?" | Against a 0.22 base rate it is ~1.7× lift — modest. It is honest for synthetic data and would need re-derivation on real data. |
| "How do you prevent leakage?" | Split first, fit preprocessing inside the pipeline per fold, tune on training-only CV, select on validation, open test once. Tests assert each property. |
| "Why SHAP on the base model?" | The calibrated wrapper is not directly explainable; the UI states that probabilities may differ slightly from explained log-odds. |
| "Would this be fair?" | Unknown — no fairness audit is possible with demo data. Excluding demographics is necessary but insufficient; proxies remain. |
| "Is it production-ready?" | No. No out-of-time validation, drift monitoring, governance, or legal review. |
