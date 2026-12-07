# Feature Dictionary

Every engineered feature is computed inside `FinancialFeatureTransformer`
(`backend/app/ml/feature_engineering.py`), fitted on training data only and evaluated at
the prediction decision point. Features whose source columns are absent are emitted as
missing (`NaN`), imputed from training medians, and reported as unavailable — never
fabricated.

**Conventions**

- Division uses safe semantics: a zero or missing denominator yields `NaN`, never `inf`.
- `delinq_0` is the most recent delinquency period; `delinq_6` the oldest.
- Monetary features inherit the dataset's currency and scale.
- `NaN` handling: `ColumnPruner` drops columns that are entirely missing in training;
  `SimpleImputer(strategy='median', add_indicator=True)` imputes the rest and adds a
  `*__was_missing` flag so the model can use absence itself.

---

## 1. Affordability

### `dti` — Debt-to-income ratio
| | |
|---|---|
| **Formula** | `monthly_debt ÷ income` |
| **Unit** | ratio (0.36 = 36%) |
| **Source** | `monthly_debt`, `income` |
| **Timing** | Application / statement |
| **Zero/missing** | `NaN` when income ≤ 0 or missing |
| **Assumption** | `monthly_debt` is a recurring obligation figure, not total outstanding debt |
| **Caveat** | Omitted informal debt inflates apparent affordability; income may be self-reported |
| **Test** | `test_dti_hand_calculated`, `test_zero_income_gives_nan_not_inf` |

### `payment_to_income` — Repayment burden proxy
| | |
|---|---|
| **Formula** | `mean(pay_amt_1..6) ÷ income` |
| **Source** | `pay_amt_1..6`, `income` |
| **Timing** | Statement history |
| **Zero/missing** | `NaN` when income missing or any payment column absent |
| **Caveat** | Card payments ≠ a contractual loan instalment; high payments may reflect debt clearing |
| **Test** | `test_optional_income_features_nan_when_absent` |

### `loan_to_income`
| | |
|---|---|
| **Formula** | `loan_amount ÷ income` |
| **Source** | `loan_amount`, `income` |
| **Availability** | Only when the dataset carries loan amounts (not in UCI data) |
| **Zero/missing** | `NaN` |
| **Caveat** | Mixing a stock (loan) with a flow (income) requires a consistent annualisation choice |

---

## 2. Utilisation and exposure

### `utilization` — Revolving utilisation
| | |
|---|---|
| **Formula** | `revolving_balance ÷ credit_limit` |
| **Unit** | ratio; may exceed 1.0 with fees/over-limit |
| **Source** | `revolving_balance`, `credit_limit` |
| **Zero/missing** | `NaN` when limit = 0 (tested) |
| **Caveat** | High utilisation can mean strong credit demand *or* constrained access — direction is ambiguous |
| **Test** | `test_utilization_hand_calculated`, `test_zero_credit_limit_gives_nan` |

### `balance_to_limit`
Identical to `utilization`; retained explicitly so reports remain consistent when one is
renamed.

### `credit_limit_per_income`
| | |
|---|---|
| **Formula** | `credit_limit ÷ income` |
| **Source** | `credit_limit`, `income` |
| **Caveat** | Limits are set *by lenders*, so this encodes past underwriting judgements (proxy risk) |

---

## 3. Delinquency behaviour

### `delinq_max` — Maximum severity
`max(delinq_0..6)`. Captures the worst observed status.
*Caveat:* status codes are ordinal but not necessarily evenly spaced.

### `delinq_count_late` — Delinquency frequency
`Σ 1{delinq_i ≥ 1}` over i = 0..6. Counts periods with any late payment.
*Test:* `test_delinquency_aggregation`.

### `delinq_recent_count` — Recent delinquency
`Σ 1{delinq_i ≥ 1}` over i = 0..2. Recency-weighted frequency.

### `delinq_mean` — Average severity
`mean(delinq_0..6)`. Smooth measure that can dilute a single severe event.

### `delinq_trend` — Direction of behaviour
`mean(delinq_0..2) − mean(delinq_3..6)`; **positive = worsening**.
*Test:* `test_delinquency_trend_direction`.

### `delinq_streak` — Persistence
Count of consecutive late periods starting at `delinq_0`.
*Test:* `test_delinquency_streak_zero_when_current_clean`.
*Caveat:* assumes the period ordering is reliable; a single clean month resets the streak.

---

## 4. Payment behaviour

### `pay_to_bill_mean` — Repayment ratio
| | |
|---|---|
| **Formula** | `mean(pay_amt_i ÷ bill_amt_i)` for i = 1..6 |
| **Zero/missing** | per-period `NaN` when bill = 0; row-level `NaN` if all periods are NaN |
| **Caveat** | A ratio > 1 means the borrower paid more than that statement (arrears clearing) |
| **Test** | `test_pay_to_bill_ratio_is_positional_not_name_aligned`, `test_zero_bill_gives_nan_ratio` |

> **Implementation note.** Bill and payment frames have *different column names*, so a
> naive DataFrame division aligns by name and yields all-NaN. The implementation uses
> positional NumPy arithmetic; a regression test enforces this.

### `pay_to_bill_min` — Worst period
`min(pay_amt_i ÷ bill_amt_i)`. Captures the single weakest month.
*Caveat:* sensitive to one-off events; read with the mean.

### `pay_shortfall_mean` — Unpaid exposure
`mean(max(bill_amt_i − pay_amt_i, 0))`. Currency units; the average unpaid amount.
*Test:* `test_pay_to_bill_ratio_is_positional_not_name_aligned` (expects 500).

### `bill_mean` — Exposure magnitude
`mean(bill_amt_1..6)`. Scale-dependent; may act as a wealth/spending proxy.

### `bill_trend` — Balance direction
`mean(bill_amt_1..3) − mean(bill_amt_4..6)`; positive = growing balances.
*Test:* `test_bill_trend_direction`.

### `bill_volatility` — Statement variability
`std(bill_amt_1..6)`. Volatility is not inherently risky; context matters.

### `pay_mean` — Payment depth
`mean(pay_amt_1..6)`. Large payments may indicate clearing activity rather than stability.

---

## 5. Pass-through fields

| Feature | Source | Notes |
|---|---|---|
| `loan_amount` | direct | principal; not present in UCI credit-card data |
| `loan_term_months` | direct | longer terms raise total interest exposure |
| `interest_rate` | direct | lender-priced risk — strong proxy risk, treat with care |

---

## 6. Excluded from predictors — always

| Column | Reason |
|---|---|
| `target` | the label itself |
| `record_id` | identifier; unique values would memorise records |
| `sex`, `gender`, `age`, `education`, `marriage` | protected/sensitive; excluded by policy |
| `race`, `ethnicity`, `religion`, `caste` | protected; never used |
| `name`, `email`, `phone`, `address`, `ssn`, `dob` | personal identifiers |

Enforced by `EXCLUDED_DEMOGRAPHIC` in `validation.py` and verified by
`test_demographic_columns_excluded` and `test_target_and_id_never_engineered_into_features`.

---

## 7. Post-preprocessing representation

After `FinancialFeatureTransformer`, the pipeline emits 19 engineered columns plus
persisted raw fields, then:

1. **`ColumnPruner`** — drops columns entirely missing in the training fold.
2. **`SimpleImputer(median, add_indicator=True)`** — imputes and adds one
   `*__was_missing` indicator per imputed column.
3. **`StandardScaler`** — applied only for Logistic Regression.

The resulting names are exposed by `get_feature_names()` and used verbatim as SHAP
feature labels, so the explanation table always matches the model's actual inputs.

---

## 8. Feature availability

`FinancialFeatureTransformer.feature_availability_` records which features were
computable for the fitted dataset. A dataset without income silently produces a model
without DTI — and the UI, model card and manifest report that rather than implying the
feature exists.

**Made by Mohamid Kasmani**
