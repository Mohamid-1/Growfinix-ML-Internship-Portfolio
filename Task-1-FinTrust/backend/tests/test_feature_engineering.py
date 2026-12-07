"""Unit tests for financial feature engineering (hand-calculated examples)."""
import numpy as np
import pandas as pd
import pytest

from app.ml.feature_engineering import (
    FinancialFeatureTransformer, compute_financial_features,
)


def _base_row(**overrides):
    row = {
        "income": 60000.0, "monthly_debt": 15000.0,
        "credit_limit": 100000.0, "revolving_balance": 40000.0,
    }
    row.update(overrides)
    return row


def test_dti_hand_calculated():
    df = pd.DataFrame([_base_row()])
    f = compute_financial_features(df)
    assert f.loc[0, "dti"] == pytest.approx(15000 / 60000)


def test_utilization_hand_calculated():
    df = pd.DataFrame([_base_row()])
    f = compute_financial_features(df)
    assert f.loc[0, "utilization"] == pytest.approx(0.4)
    assert f.loc[0, "balance_to_limit"] == pytest.approx(0.4)


def test_zero_income_gives_nan_not_inf():
    df = pd.DataFrame([_base_row(income=0.0)])
    f = compute_financial_features(df)
    assert np.isnan(f.loc[0, "dti"])


def test_missing_income_gives_nan():
    df = pd.DataFrame([_base_row(income=np.nan)])
    f = compute_financial_features(df)
    assert np.isnan(f.loc[0, "dti"])


def test_zero_credit_limit_gives_nan():
    df = pd.DataFrame([_base_row(credit_limit=0.0)])
    f = compute_financial_features(df)
    assert np.isnan(f.loc[0, "utilization"])


def test_delinquency_aggregation():
    df = pd.DataFrame([{
        **_base_row(),
        "delinq_0": 2, "delinq_1": 1, "delinq_2": 0,
        "delinq_3": 3, "delinq_4": 0, "delinq_5": 0, "delinq_6": 0,
    }])
    f = compute_financial_features(df)
    assert f.loc[0, "delinq_max"] == 3
    assert f.loc[0, "delinq_count_late"] == 3      # 2,1,3 are >= 1
    assert f.loc[0, "delinq_recent_count"] == 2    # delinq_0, delinq_1
    assert f.loc[0, "delinq_streak"] == 2          # leading run: 2,1 then 0 stops


def test_delinquency_trend_direction():
    worse = pd.DataFrame([{**_base_row(),
        "delinq_0": 3, "delinq_1": 3, "delinq_2": 3,
        "delinq_3": 0, "delinq_4": 0, "delinq_5": 0, "delinq_6": 0}])
    f = compute_financial_features(worse)
    assert f.loc[0, "delinq_trend"] > 0  # recent worse than earlier


def test_delinquency_streak_zero_when_current_clean():
    df = pd.DataFrame([{**_base_row(),
        "delinq_0": 0, "delinq_1": 2, "delinq_2": 2,
        "delinq_3": 0, "delinq_4": 0, "delinq_5": 0, "delinq_6": 0}])
    f = compute_financial_features(df)
    assert f.loc[0, "delinq_streak"] == 0


def test_pay_to_bill_ratio_is_positional_not_name_aligned():
    """Regression test: bill/pay columns have different names; a pandas
    DataFrame/DataFrame division would align by name and yield all-NaN."""
    df = pd.DataFrame([{
        **_base_row(),
        **{f"bill_amt_{i}": 1000.0 for i in range(1, 7)},
        **{f"pay_amt_{i}": 500.0 for i in range(1, 7)},
    }])
    f = compute_financial_features(df)
    assert f.loc[0, "pay_to_bill_mean"] == pytest.approx(0.5)
    assert f.loc[0, "pay_to_bill_min"] == pytest.approx(0.5)
    assert f.loc[0, "pay_shortfall_mean"] == pytest.approx(500.0)


def test_zero_bill_gives_nan_ratio():
    df = pd.DataFrame([{
        **_base_row(),
        **{f"bill_amt_{i}": 0.0 for i in range(1, 7)},
        **{f"pay_amt_{i}": 500.0 for i in range(1, 7)},
    }])
    f = compute_financial_features(df)
    assert np.isnan(f.loc[0, "pay_to_bill_mean"])


def test_bill_trend_direction():
    df = pd.DataFrame([{
        **_base_row(),
        "bill_amt_1": 900, "bill_amt_2": 900, "bill_amt_3": 900,
        "bill_amt_4": 100, "bill_amt_5": 100, "bill_amt_6": 100,
        **{f"pay_amt_{i}": 100.0 for i in range(1, 7)},
    }])
    f = compute_financial_features(df)
    assert f.loc[0, "bill_trend"] == pytest.approx(800.0)


def test_optional_income_features_nan_when_absent():
    df = pd.DataFrame([{
        "credit_limit": 1000.0, "revolving_balance": 500.0,
        **{f"delinq_{i}": 0 for i in range(7)},
    }])
    f = compute_financial_features(df)
    assert np.isnan(f.loc[0, "dti"])
    assert np.isnan(f.loc[0, "loan_to_income"])
    assert f.loc[0, "utilization"] == pytest.approx(0.5)


def test_transformer_output_shape_and_availability():
    df = pd.DataFrame([_base_row()])
    t = FinancialFeatureTransformer().fit(df)
    out = t.transform(df)
    assert out.shape[0] == 1
    assert t.feature_availability_["dti"] is True
    assert t.feature_availability_["loan_to_income"] is False


def test_target_and_id_never_engineered_into_features():
    df = pd.DataFrame([_base_row(target=1, record_id="X1")])
    out = FinancialFeatureTransformer().fit_transform(df)
    assert "target" not in out.columns
    assert "record_id" not in out.columns


def test_partial_delinquency_history_is_used():
    """Regression test: a dataset with only 6 delinquency periods (UCI style)
    must still produce delinquency features rather than silently dropping them."""
    df = pd.DataFrame([{
        **_base_row(),
        **{f"delinq_{i}": v for i, v in enumerate([2, 1, 0, 3, 0, 0])},
        **{f"bill_amt_{i}": 1000.0 for i in range(1, 7)},
        **{f"pay_amt_{i}": 500.0 for i in range(1, 7)},
    }])
    f = compute_financial_features(df)
    assert not np.isnan(f.loc[0, "delinq_max"])
    assert f.loc[0, "delinq_max"] == 3
    assert f.loc[0, "delinq_count_late"] == 3
    assert f.loc[0, "delinq_streak"] == 2   # 2, 1 then 0 stops the streak
    assert not np.isnan(f.loc[0, "delinq_trend"])
    t = FinancialFeatureTransformer().fit(df)
    assert t.feature_availability_["delinq_max"] is True


def test_partial_bill_history_is_used():
    df = pd.DataFrame([{
        **_base_row(),
        **{f"bill_amt_{i}": 1000.0 for i in range(1, 5)},   # only 4 periods
        **{f"pay_amt_{i}": 250.0 for i in range(1, 5)},
    }])
    f = compute_financial_features(df)
    assert f.loc[0, "pay_to_bill_mean"] == pytest.approx(0.25)
    assert f.loc[0, "bill_mean"] == pytest.approx(1000.0)
    t = FinancialFeatureTransformer().fit(df)
    assert t.feature_availability_["pay_to_bill_mean"] is True


def test_single_period_history_is_unavailable():
    df = pd.DataFrame([{
        **_base_row(), "delinq_0": 2,
        "bill_amt_1": 100.0, "pay_amt_1": 50.0,
    }])
    f = compute_financial_features(df)
    assert np.isnan(f.loc[0, "delinq_max"])       # needs >= 2 periods
    assert np.isnan(f.loc[0, "pay_to_bill_mean"])
