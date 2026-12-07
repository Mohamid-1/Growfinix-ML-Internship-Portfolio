# AI Collaboration Guide — Gemini & ChatGPT

The internship brief names **Gemini** (feature brainstorming, SHAP interpretation) and
**ChatGPT** (model behaviour review, custom transformers). This guide provides the exact
prompts, safe-input rules and evidence-log templates.

> ## Status: PARTIALLY COMPLETED — 7 December 2026
>
> **ChatGPT review: COMPLETED.** The review of model behaviour, SHAP outputs and custom
> transformer design is recorded in `docs/evidence/CHATGPT_REVIEW_2026-12-07.md`.
>
> **Gemini review: PENDING.** The ready-to-run prompt and genuine evidence log are in
> `docs/evidence/GEMINI_REVIEW_PROMPT_2026-12-07.md`. Gemini's response and screenshot must
> be captured before this contribution can be marked complete.
>
> No Gemini response is fabricated or claimed. The source code was not changed during the
> ChatGPT review; the review findings and limitations are recorded transparently.

---

## 1. Rules for safe use

**Never send:**

- raw borrower rows, names, account numbers, phone numbers, addresses, or any identifier
- the uploaded CSV, sample rows, or `data/sample/*.csv` contents
- screenshots containing personal data
- credentials, tokens, or `.env` contents

**Safe to send:**

- the column dictionary below (schema only, no values)
- feature formulas and business definitions
- exported SHAP plots that contain **no borrower identifiers** (the generated beeswarm and
  bar plots contain only feature names and aggregate distributions)
- aggregated metrics (PR-AUC, ROC-AUC, recall, confusion matrix)
- code snippets for transformers (source code is not personal data)
- sanitised log excerpts

**Before sharing a SHAP plot**, confirm: no record IDs, no borrower names, no account
numbers appear in titles, legends, or annotations.

---

## 2. Sanitised column dictionary (safe input)

```text
Dataset type: credit-card repayment history (synthetic demonstration data)
Row count: 3000
Target: binary default indicator (1 = default), rate ~22%
Predictors (schema only, no values):
  income                float, monthly income
  monthly_debt          float, recurring debt obligations
  credit_limit          float, available revolving credit
  revolving_balance     float, current outstanding balance
  delinq_0..6           int, 0..4 repayment status, 0 = on time, 6 = most recent
  bill_amt_1..6         float, monthly statement amounts, 1 = most recent
  pay_amt_1..6          float, monthly payments, 1 = most recent
Excluded by policy: sex, age, education, marriage, names, identifiers
Unavailable in this dataset: loan amount, term, interest rate, employment
```

---

## 3. Gemini prompts

### 3.1 Brainstorm high-signal financial features

> You are a credit-risk feature engineer. Below is the **schema** of a credit-card
> repayment dataset. No rows are provided and none are needed — reason only from the
> column definitions.
>
> [paste §2 sanitised column dictionary]
>
> Propose 10 additional domain-specific features that a lending risk team would consider
> predictive of default. For each: give the formula in terms of the listed columns, state
> the business meaning, state what decision-time it is available at, and state one way the
> feature could mislead. Do not assume columns outside the list exist. Do not claim that
> any feature is a proven predictor — describe hypotheses.

### 3.2 Interpret a SHAP summary plot

> You are reviewing a SHAP beeswarm plot for a binary credit-default model. I am providing
> the plot and the feature dictionary (no borrower data). Explain:
> 1. how to read the plot correctly;
> 2. the three features that most influence the model and what the direction implies;
> 3. at least three ways this plot could be **misinterpreted** (e.g. association vs
>    causation, correlated features, scale artefacts);
> 4. what you cannot conclude from it.
>
> Do not state or imply that a feature causes default, or that changing a feature would
> change a real borrower's outcome.

### 3.3 Review the feature set for leakage and responsible-lending risk

> Review this proposed credit-risk feature set for problems. For each feature say whether
> it is (a) available at the prediction decision point, (b) a possible proxy for a
> protected characteristic, (c) a possible post-outcome leak, or (d) safe.
>
> [paste the feature dictionary table]
>
> Also flag any feature whose business meaning is ambiguous enough that a reviewer could
> misunderstand it, and suggest how the documentation should phrase the caveat.

---

## 4. ChatGPT prompts

### 4.1 Reverse-engineer model behaviour from scores and logs

> I have a binary credit-default classifier. Below are aggregated results only — no
> borrower data:
>
> - Validation PR-AUC 0.4248, ROC-AUC 0.7058
> - Train PR-AUC 0.3506, Test PR-AUC 0.3694
> - Default recall 0.664, precision 0.335 at threshold 0.50
> - Class weights computed as balanced; XGBoost scale_pos_weight 3.571
> - Random Forest train→validation PR-AUC gap 0.524
>
> Hypothesise what is happening inside each model. Separate **evidence** (what the numbers
> directly show) from **hypothesis** (what they might mean). Propose specific diagnostic
> experiments to distinguish between competing explanations — for example, how to tell
> overfitting from under-regularisation or from an unstable validation split.

### 4.2 Review custom transformer design

> Review this scikit-learn custom transformer for correctness and production risk:
>
> [paste `FinancialFeatureTransformer` or `ColumnPruner` source]
>
> Specifically assess:
> 1. fit/transform semantics — is anything fitted on data that should be stateless?
> 2. train/inference consistency — can transform() receive a frame with different columns
>    than fit() saw, and does it fail safely?
> 3. serialisation — will joblib round-trip the fitted attributes?
> 4. leakage — could any statistic leak from validation or test into fit()?
> 5. testability — what unit tests would catch a regression here?
>
> For each risk, state whether it is a **confirmed defect**, a **plausible risk needing
> evidence**, or a **non-issue**, and justify.

---

## 5. Evidence log template — Gemini

Copy this into your submission when you actually run the review.

```markdown
### Gemini review — [feature brainstorming | SHAP interpretation | leakage review]

- **Date:** YYYY-MM-DD
- **Product / model:** Gemini [version shown in the UI]
- **Data shared:** [e.g. "sanitised column dictionary only — no rows"]
- **Screenshot / export:** [filename under docs/evidence/, or "not captured"]
- **Status:** COMPLETED / PARTIAL

**Prompt used:** [paste verbatim]

**Summary of genuine feedback:** [3–6 bullets, your own words]

**Changes accepted:**

| Suggestion | Accepted? | Rationale |
|---|---|---|
| | | |

**Changes rejected:**

| Suggestion | Reason rejected |
|---|---|
| | |

**Effect on the project:** [what changed in code/docs, or "none"]
```

## 6. Evidence log template — ChatGPT

```markdown
### ChatGPT review — [model behaviour | custom transformer]

- **Date:** YYYY-MM-DD
- **Product / model:** ChatGPT [version shown in the UI]
- **Data shared:** [e.g. "aggregated metrics + transformer source — no borrower data"]
- **Screenshot / export:** [filename or "not captured"]
- **Status:** COMPLETED / PARTIAL

**Prompt used:** [paste verbatim]

**Sanitised input context:** [metrics table, source file reference]

**Key findings:** [bullets — mark each as evidence or hypothesis]

**Recommendations accepted:**

| Recommendation | Change made | Commit/PR |
|---|---|---|
| | | |

**Recommendations rejected:**

| Recommendation | Reason rejected |
|---|---|
| | |

**Verification performed:** [tests run after the change and their result]
```

---

## 7. Capturing genuine evidence

1. Run the prompt in the named product.
2. Screenshot the **entire** response including the product name and date visible in the UI.
3. Save under `docs/evidence/gemini_<topic>_<YYYY-MM-DD>.png` or
   `docs/evidence/chatgpt_<topic>_<YYYY-MM-DD>.png`.
4. Redact anything personal before committing.
5. Fill in the log above and link the file.
6. If a suggestion was adopted, say so in the commit message and cite the log.

**Do not** paraphrase an AI response as if it were a citation from literature, and do not
present AI output as authoritative evidence of model quality. These reviews are
engineering support; correctness is established by tests and inspection.

---

## 8. What would change in this repository

If a genuine review is later completed:

- add the evidence log and screenshots,
- implement accepted changes with tests,
- update `docs/BUILD_STATUS.md` and the README's AI-collaboration section to state that
  the review was actually performed, on what date, with which product,
- keep rejected suggestions documented with reasons.
