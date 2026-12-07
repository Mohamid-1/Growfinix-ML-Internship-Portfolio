# LinkedIn Demo Script — FinTrust

**Target length:** 60–90 seconds · **Screen recording** of the running dashboard.
Mention **@GrowfinixTechnology** in the post text (required by the brief).

> Only claim what the recording actually shows. Two real executed runs are available to
> quote — pick one and say which it is:
>
> **Historical (recommended on camera):** `run_id 6f3679cd4b78` on the real UCI
> "Default of Credit Card Clients" dataset (30,000 records) — champion XGBoost,
> test PR-AUC 0.5504, ROC-AUC 0.7707, recall 0.628, calibrated Brier 0.1830 → 0.1363.
> Always add that this is credit-card repayment data, not loan origination.
>
> **Synthetic:** `run_id c50f4932f789` — PR-AUC 0.3697, ROC-AUC 0.6882. Say clearly
> that the data is synthetic demonstration data.
>
> Do not embellish these numbers, and never describe the synthetic demo data as real
> borrower data.

---

## Suggested screen sequence

| Time | Screen | On-screen action |
|---|---|---|
| 0:00–0:08 | **Overview** | Hold on the champion + test-metric KPI row |
| 0:08–0:20 | **Dataset Studio** | Show synthetic banner, then scroll the data profile table |
| 0:20–0:32 | **Model Training** | Show the live log console streaming real training lines |
| 0:32–0:48 | **Model Comparison** | Metrics table + ROC curves; pause on the overfitting diagnostics |
| 0:48–1:05 | **Risk Assessment** | Load `REC-001`, score, then open the SHAP waterfall |
| 1:05–1:15 | **Threshold & Calibration** | Move the cost-of-false-negative slider; point at the shifting optimal threshold |
| 1:15–1:30 | **Responsible AI** | Hold on the human-review notice, then end on the footer credit |

---

## Narration (≈ 230 words ≈ 85 seconds)

> "This is FinTrust — a credit-risk and loan-default prediction engine I built for my
> internship task at Growfinix.
>
> The goal was an end-to-end ML system, not a notebook. So it starts with data: I can
> upload a CSV and it maps columns automatically, or generate a labelled synthetic dataset.
> Every screen tells you when data is synthetic. No real borrower data is used anywhere.
>
> From those fields I engineer financial features — debt-to-income, credit utilisation,
> delinquency counts, streaks and trends, payment-to-bill ratios. Each formula is
> documented and unit-tested.
>
> Then three models are trained — logistic regression, random forest and XGBoost — with
> cost-sensitive learning for the imbalance, and Optuna tuning that only ever sees the
> training data. The test set is opened once, at the end.
>
> Here's what I think matters most: the dashboard doesn't hide the failures. Logistic
> regression won, and the random forest shows a half-point gap between train and validation
> — that's overfitting, surfaced honestly.
>
> For a single borrower, SHAP breaks the score into the factors that pushed risk up or
> down. And because 0.5 is rarely the right threshold, there's an interactive cost
> analysis — move the false-negative cost and watch the optimal threshold move with it.
>
> One thing FinTrust never does is decide. Every prediction carries a human-review notice.
> It estimates risk; a person decides.
>
> Built with Python, scikit-learn, XGBoost, Optuna, SHAP and React.
>
> Thanks to @GrowfinixTechnology for the brief."

---

## Post caption

> Built **FinTrust**, an end-to-end credit-risk ML engine, as Task 1 of my internship at
> **@GrowfinixTechnology**.
>
> What it does:
> → validates and maps any credit CSV automatically
> → engineers tested financial features: DTI, utilisation, delinquency streaks and trends
> → trains Logistic Regression, Random Forest and XGBoost with cost-sensitive learning
> → tunes with Optuna on training-only CV (PR-AUC objective)
> → explains every score with SHAP
> → exposes the threshold/cost trade-off instead of assuming 0.5
>
> Real result from the demo run: champion Logistic Regression, test PR-AUC 0.369,
> ROC-AUC 0.689, and isotonic calibration cut the Brier score from 0.229 to 0.162.
>
> The part I'm most proud of is the honesty layer: the random forest's overfitting gap is
> shown, not hidden; synthetic data is labelled everywhere; and every prediction carries a
> human-review notice. It estimates risk — it doesn't decide credit.
>
> Stack: Python · scikit-learn · XGBoost · Optuna · SHAP · FastAPI · React + TypeScript
>
> #MachineLearning #CreditRisk #FinTech #XGBoost #SHAP #Optuna #ScikitLearn #DataScience
> #MLOps #ExplainableAI #Growfinix #Internship

---

## Shot checklist before recording

- [ ] Backend running on `:8000`, frontend on `:5173`
- [ ] A completed training run is visible (Overview shows champion + metrics)
- [ ] Browser zoom at 100%, notifications off, bookmarks bar hidden
- [ ] Synthetic-data banner visible at least once on camera
- [ ] SHAP waterfall shows non-zero bars
- [ ] Footer "Made by Mohamid Kasmani" appears in the final frame
- [ ] No personal data, tokens or `.env` content on screen

## Honesty guardrails

- Say "synthetic demonstration data" if the data is synthetic. Never imply real borrowers.
- Quote metrics exactly; they belong to a specific run on a specific dataset.
- Don't call it production-ready, compliance-checked, or fair — it is none of those.
- Attribute the tooling (scikit-learn, XGBoost, Optuna, SHAP) without implying endorsement.
