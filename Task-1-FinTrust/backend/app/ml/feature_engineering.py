"""Domain-specific financial feature engineering.

Implements sklearn-compatible custom transformers that compute credit-risk
features from canonical mapped columns. All transformers:

- Are fitted on training data only (standard sklearn fit/transform semantics).
- Gracefully handle missing optional source columns (feature is emitted as
  NaN so downstream imputation can handle it, and availability is reported).
- Use safe division (zero / missing denominators -> NaN, never inf).
- Never use the target, record ID, or any post-outcome field as a predictor.

Canonical input columns (after column mapping in validation.py):
    income, monthly_debt, credit_limit, revolving_balance,
    bill_amt_1..bill_amt_6, pay_amt_1..pay_amt_6,
    delinq_0..delinq_6 (repayment-status history, higher = more severe),
    loan_amount, loan_term_months, interest_rate, age_years (optional, excluded
    by default from the predictive set — see RESPONSIBLE_LENDING.md).

Engineered features (see docs/FEATURE_DICTIONARY.md for full definitions):
    dti, payment_to_income, utilization, balance_to_limit,
    delinq_max, delinq_count_late, delinq_recent_count, delinq_mean,
    delinq_trend, delinq_streak, pay_to_bill_mean, pay_to_bill_min,
    pay_shortfall_mean, bill_mean, bill_trend, bill_volatility,
    pay_mean, loan_to_income, credit_limit_per_income
Plus passthrough numeric/categorical fields that were mapped but not consumed
above (e.g. loan_amount, loan_term_months, interest_rate).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Canonical columns recognised by the feature engineer.
CANONICAL_NUMERIC = [
    "income", "monthly_debt", "credit_limit", "revolving_balance",
    "loan_amount", "loan_term_months", "interest_rate",
    *[f"bill_amt_{i}" for i in range(1, 7)],
    *[f"pay_amt_{i}" for i in range(1, 7)],
    *[f"delinq_{i}" for i in range(0, 7)],
]
CANONICAL_CATEGORICAL: list[str] = []

# Columns that must NEVER be used as predictors.
FORBIDDEN_PREDICTORS = {"target", "record_id", "default", "label", "y"}

# Engineered feature names in deterministic output order.
ENGINEERED_FEATURES = [
    "dti", "payment_to_income", "utilization", "balance_to_limit",
    "delinq_max", "delinq_count_late", "delinq_recent_count", "delinq_mean",
    "delinq_trend", "delinq_streak", "pay_to_bill_mean", "pay_to_bill_min",
    "pay_shortfall_mean", "bill_mean", "bill_trend", "bill_volatility",
    "pay_mean", "loan_to_income", "credit_limit_per_income",
]

PASSTHROUGH_NUMERIC = ["loan_amount", "loan_term_months", "interest_rate"]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division returning NaN for zero/missing denominators."""
    denom = pd.to_numeric(denominator, errors="coerce")
    numer = pd.to_numeric(numerator, errors="coerce")
    result = numer / denom.where(denom != 0)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def compute_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute engineered financial features from canonical columns.

    Pure function (no fitting) — safe to unit-test with hand-calculated
    examples. Returns a DataFrame with ENGINEERED_FEATURES + passthrough
    columns, indexed like the input.
    """
    out = pd.DataFrame(index=df.index)
    income = _col(df, "income")
    monthly_debt = _col(df, "monthly_debt")
    credit_limit = _col(df, "credit_limit")
    revolving = _col(df, "revolving_balance")

    # --- Income / affordability ---
    out["dti"] = _safe_divide(monthly_debt, income)
    # Payment-to-income uses mean monthly payment as the obligation proxy.
    pay_cols = [f"pay_amt_{i}" for i in range(1, 7)]
    avail_pay = [c for c in pay_cols if c in df.columns]
    pay_mean = (
        df[avail_pay].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        if len(avail_pay) >= 2
        else pd.Series(np.nan, index=df.index)
    )
    out["payment_to_income"] = _safe_divide(pay_mean, income)

    # --- Utilization / exposure ---
    out["utilization"] = _safe_divide(revolving, credit_limit)
    out["balance_to_limit"] = out["utilization"]
    out["credit_limit_per_income"] = _safe_divide(credit_limit, income)
    out["loan_to_income"] = _safe_divide(_col(df, "loan_amount"), income)

    # --- Delinquency behaviour (delinq_0 = most recent period) ---
    delinq_cols = [f"delinq_{i}" for i in range(0, 7)]
    bill_cols = [f"bill_amt_{i}" for i in range(1, 7)]
    # Datasets expose different history lengths (e.g. UCI has 6 status periods).
    # Use whatever periods exist rather than requiring all seven, and report the
    # count used. Recency/trend/streak split at the midpoint of available periods.
    avail_delinq = [c for c in delinq_cols if c in df.columns]
    if len(avail_delinq) >= 2:
        d = df[avail_delinq].apply(pd.to_numeric, errors="coerce")
        ordered = sorted(d.columns, key=lambda c: int(c.split("_")[1]))
        d = d[ordered]
        n_per = len(ordered)
        mid = max(1, n_per // 2)
        recent_cols = ordered[:mid]
        earlier_cols = ordered[mid:]
        out["delinq_max"] = d.max(axis=1)
        out["delinq_count_late"] = (d >= 1).sum(axis=1).astype(float)
        out["delinq_recent_count"] = (d[recent_cols] >= 1).sum(axis=1).astype(float)
        out["delinq_mean"] = d.mean(axis=1)
        # Trend: recent minus earlier; positive = worsening.
        if earlier_cols:
            out["delinq_trend"] = (
                d[recent_cols].mean(axis=1) - d[earlier_cols].mean(axis=1)
            )
        else:
            out["delinq_trend"] = np.nan
        # Streak: consecutive late periods starting from the most recent.
        streak = pd.Series(0.0, index=df.index)
        active = pd.Series(True, index=df.index)
        for c in ordered:
            late = d[c] >= 1
            streak = streak + (active & late).astype(float)
            active = active & late
        out["delinq_streak"] = streak
    else:
        for f in ["delinq_max", "delinq_count_late", "delinq_recent_count",
                  "delinq_mean", "delinq_trend", "delinq_streak"]:
            out[f] = np.nan

    # --- Bill / payment behaviour ---
    # Pair bill_amt_i with pay_amt_i using whatever periods are available.
    avail_bills = sorted(
        [c for c in bill_cols if c in df.columns], key=lambda c: int(c.split("_")[2])
    )
    avail_pays = sorted(
        [c for c in pay_cols if c in df.columns], key=lambda c: int(c.split("_")[2])
    )
    paired = [i for i in range(1, len(avail_bills) + 1)
              if f"bill_amt_{i}" in avail_bills and f"pay_amt_{i}" in avail_pays]
    if len(paired) >= 2:
        b_cols = [f"bill_amt_{i}" for i in paired]
        p_cols = [f"pay_amt_{i}" for i in paired]
        b = df[b_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        p = df[p_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        # NOTE: positional numpy arithmetic — pandas DataFrame/DataFrame division
        # would align by column *name* (bill_amt_* vs pay_amt_*) and produce all-NaN.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(b != 0, p / b, np.nan)
        ratio = np.where(np.isfinite(ratio), ratio, np.nan)
        idx = df.index
        with warnings.catch_warnings():
            # All-NaN rows legitimately yield NaN; suppress numpy's notice.
            warnings.simplefilter("ignore", RuntimeWarning)
            out["pay_to_bill_mean"] = pd.Series(np.nanmean(ratio, axis=1), index=idx)
            out["pay_to_bill_min"] = pd.Series(np.nanmin(ratio, axis=1), index=idx)
        out["pay_shortfall_mean"] = pd.Series(
            np.clip(b - p, 0, None).mean(axis=1), index=idx)
        out["bill_mean"] = pd.Series(b.mean(axis=1), index=idx)
        out["bill_volatility"] = pd.Series(b.std(axis=1, ddof=1), index=idx)
        # Trend: recent half minus earlier half.
        half = max(1, len(paired) // 2)
        out["bill_trend"] = pd.Series(
            b[:, :half].mean(axis=1) - b[:, half:].mean(axis=1), index=idx)
        out["pay_mean"] = pd.Series(p.mean(axis=1), index=idx)
    else:
        for f in ["pay_to_bill_mean", "pay_to_bill_min", "pay_shortfall_mean",
                  "bill_mean", "bill_trend", "bill_volatility", "pay_mean"]:
            out[f] = np.nan

    # --- Passthrough raw numeric fields ---
    for c in PASSTHROUGH_NUMERIC:
        out[c] = _col(df, c)
    return out


class FinancialFeatureTransformer(BaseEstimator, TransformerMixin):
    """sklearn transformer wrapping compute_financial_features.

    Stateless w.r.t. data values (no fitted statistics), but records which
    canonical source columns were present at fit time so the pipeline can
    report feature availability. Output column order is deterministic.
    """

    def fit(self, X, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.input_columns_ = list(df.columns)
        self.output_columns_ = ENGINEERED_FEATURES + PASSTHROUGH_NUMERIC
        # Availability report: which engineered features are computable.
        self.feature_availability_ = {
            f: self._is_computable(f, set(df.columns)) for f in ENGINEERED_FEATURES
        }
        return self

    @staticmethod
    def _is_computable(feature: str, cols: set[str]) -> bool:
        needs = {
            "dti": {"income", "monthly_debt"},
            "payment_to_income": {"income"},
            "utilization": {"revolving_balance", "credit_limit"},
            "balance_to_limit": {"revolving_balance", "credit_limit"},
            "credit_limit_per_income": {"credit_limit", "income"},
            "loan_to_income": {"loan_amount", "income"},
        }
        if feature == "payment_to_income":
            return "income" in cols and sum(
                1 for i in range(1, 7) if f"pay_amt_{i}" in cols
            ) >= 2
        if feature in needs:
            return needs[feature].issubset(cols)
        if feature.startswith("delinq_"):
            n = sum(1 for i in range(0, 7) if f"delinq_{i}" in cols)
            return n >= 2
        if feature.startswith(("pay_to_bill", "pay_shortfall", "bill_", "pay_mean")):
            n = sum(
                1 for i in range(1, 7)
                if f"bill_amt_{i}" in cols and f"pay_amt_{i}" in cols
            )
            return n >= 2
        return True

    def transform(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.input_columns_)
        feats = compute_financial_features(df)
        return feats[self.output_columns_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.output_columns_)


class SafeRatioTransformer(BaseEstimator, TransformerMixin):
    """Generic safe-division transformer for a single numerator/denominator pair.

    Demonstrates the custom-transformer pattern required by the internship
    brief (ChatGPT review workflow documented in docs/AI_COLLABORATION_GUIDE.md).
    """

    def __init__(self, numerator: str, denominator: str, output_name: str):
        self.numerator = numerator
        self.denominator = denominator
        self.output_name = output_name

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        result = _safe_divide(_col(df, self.numerator), _col(df, self.denominator))
        return pd.DataFrame({self.output_name: result}, index=df.index)

    def get_feature_names_out(self, input_features=None):
        return np.array([self.output_name])
