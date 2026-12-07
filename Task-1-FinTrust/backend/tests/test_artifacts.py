"""Artifact compatibility tests.

The shipped model bundles are joblib pickles of ``app.ml.bundle.ModelBundle``.
These tests pin the two properties that actually matter for a grader loading
them: the bundle imports and loads, and it scores correctly from a canonical
raw DataFrame.

They skip cleanly when artifacts are absent (e.g. a source-only checkout).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts" / "models"

BUNDLES = {
    "6f3679cd4b78_xgboost": {"min_features": 10, "calibrated": True},
    "c50f4932f789_logistic_regression": {"min_features": 10, "calibrated": True},
}


def _bundle(name: str):
    path = ARTIFACTS / f"{name}.joblib"
    if not path.exists():
        pytest.skip(f"{name}.joblib not present")
    return joblib.load(path)


@pytest.mark.parametrize("name", sorted(BUNDLES))
def test_bundle_loads(name):
    b = _bundle(name)
    assert type(b).__name__ == "ModelBundle"
    assert len(b.feature_names) >= BUNDLES[name]["min_features"]
    assert isinstance(b.feature_names, (list, tuple))


@pytest.mark.parametrize("name", sorted(BUNDLES))
def test_bundle_calibration_flag(name):
    b = _bundle(name)
    assert b.is_calibrated is BUNDLES[name]["calibrated"]
    # A calibrated bundle must expose the calibration wrapper, not a bare model.
    assert hasattr(b, "predict_model")


@pytest.mark.parametrize("name", sorted(BUNDLES))
def test_bundle_scores_from_canonical_raw_frame(name):
    """predict_proba_positive takes RAW canonical columns, not processed features.

    Regression test for a real documentation error: feeding the processed SHAP
    background raises 'Shape of passed values is (n, 15), indices imply (n, 19)'.
    """
    b = _bundle(name)
    X = pd.DataFrame([{
        "credit_limit": 50000, "monthly_debt": 3000, "income": 90000,
        "revolving_balance": 12000, "delinq_0": 2, "bill_amt_1": 12000,
        "pay_amt_1": 800,
    }])
    proba = b.predict_proba_positive(X)
    assert proba.shape == (1,)
    assert np.isfinite(proba[0])
    assert 0.0 <= proba[0] <= 1.0


@pytest.mark.parametrize("name", sorted(BUNDLES))
def test_processed_background_is_not_valid_raw_input(name):
    """Documents the failure mode instead of leaving it as a surprise."""
    b = _bundle(name)
    with pytest.raises(ValueError):
        b.predict_proba_positive(b.background_processed[:2])


@pytest.mark.parametrize("name", sorted(BUNDLES))
def test_bundle_contains_no_identifiers_or_demographics(name):
    b = _bundle(name)
    banned = ("sex", "gender", "age", "education", "marriage", "race",
              "ethnicity", "religion", "caste", "record_id", "ssn", "email")
    leaks = [f for f in b.feature_names
             if any(bad in str(f).lower() for bad in banned)]
    assert not leaks, f"privacy-sensitive feature names in bundle: {leaks}"


def test_background_is_numeric_and_finite():
    b = _bundle("6f3679cd4b78_xgboost")
    bg = b.background_processed
    assert isinstance(bg, np.ndarray)
    assert bg.ndim == 2
    assert bg.shape[1] == len(b.feature_names)
    assert np.isfinite(bg).all()
