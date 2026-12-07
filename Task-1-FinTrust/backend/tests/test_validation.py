"""Tests for CSV validation and column mapping."""
import numpy as np
import pandas as pd

from app.ml.data_ingestion import generate_synthetic_credit_data
from app.ml.validation import (
    map_columns, to_canonical_frame, validate_dataframe,
)


def test_valid_synthetic_dataset_passes():
    df = generate_synthetic_credit_data(200, seed=1)
    rep = validate_dataframe(df)
    assert rep.is_valid, rep.errors
    assert rep.target_present
    assert 0 < rep.target_default_rate < 1


def test_missing_target_fails():
    df = pd.DataFrame({"income": [1, 2, 3], "credit_limit": [10, 20, 30]})
    rep = validate_dataframe(df)
    assert not rep.is_valid
    assert any("target" in e.lower() for e in rep.errors)


def test_non_binary_target_fails():
    df = generate_synthetic_credit_data(100, seed=1)
    df["target"] = df["target"].map({0: 0, 1: 2})
    rep = validate_dataframe(df)
    assert not rep.is_valid


def test_single_class_target_fails():
    df = generate_synthetic_credit_data(100, seed=1)
    df["target"] = 0
    rep = validate_dataframe(df)
    assert not rep.is_valid


def test_duplicate_columns_detected():
    df = generate_synthetic_credit_data(100, seed=1)
    df.columns = list(df.columns[:-1]) + [df.columns[-2]]
    rep = validate_dataframe(df)
    assert not rep.is_valid
    assert any("duplicate column" in e.lower() for e in rep.errors)


def test_demographic_columns_excluded():
    df = generate_synthetic_credit_data(150, seed=1)
    df["sex"] = 1
    df["age"] = 35
    mapping, unmapped, excluded = map_columns(df)
    assert "sex" in excluded
    assert "age" in excluded
    assert "sex" not in [c for c in mapping]


def test_record_id_is_dropped_entirely():
    """Identifiers must not survive into the canonical frame at all.

    Earlier versions retained record_id "for reference"; privacy policy now
    requires that no identifier is carried forward, so this asserts the stronger
    guarantee.
    """
    df = generate_synthetic_credit_data(100, seed=1)
    assert "record_id" in df.columns  # present in the synthetic source
    rep = validate_dataframe(df)
    canon = to_canonical_frame(df, rep.column_mapping)
    assert "record_id" not in canon.columns
    from app.ml.feature_engineering import FinancialFeatureTransformer
    out = FinancialFeatureTransformer().fit_transform(canon.drop(columns=["target"]))
    assert "record_id" not in out.columns
    assert "target" not in out.columns


def test_uci_style_column_names_map():
    df = pd.DataFrame({
        "ID": [1, 2], "LIMIT_BAL": [1000, 2000],
        "PAY_0": [0, 1], "PAY_2": [0, 0], "BILL_AMT1": [100, 200],
        "PAY_AMT1": [50, 100],
        "default payment next month": [0, 1],
    })
    mapping, unmapped, excluded = map_columns(df)
    canon = set(mapping.values())
    assert "credit_limit" in canon
    assert "target" in canon
    # ID is a personal identifier: recognised and excluded, never a model field.
    assert "ID" in excluded
    assert "record_id" not in canon


def test_alias_coverage_for_engineered_columns():
    """Regression test: every canonical engineered source column has an alias."""
    from app.ml.validation import COLUMN_ALIASES
    canonicals = set(COLUMN_ALIASES.values())
    required = (
        ["income", "monthly_debt", "credit_limit", "revolving_balance"]
        + [f"delinq_{i}" for i in range(7)]
        + [f"bill_amt_{i}" for i in range(1, 7)]
        + [f"pay_amt_{i}" for i in range(1, 7)]
    )
    missing = [c for c in required if c not in canonicals]
    assert not missing, f"missing aliases: {missing}"


def test_excessive_missingness_warns():
    df = generate_synthetic_credit_data(200, seed=1)
    df.loc[:150, "income"] = np.nan
    rep = validate_dataframe(df)
    assert any("income" in w and "missing" in w for w in rep.warnings)
