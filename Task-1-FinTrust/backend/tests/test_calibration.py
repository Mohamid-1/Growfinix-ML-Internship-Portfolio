"""Calibration tests: success path, honest failure paths, no deprecation warnings."""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml.calibrate import (
    MIN_CALIBRATION_POSITIVES, MIN_CALIBRATION_ROWS, assess_calibration,
    calibrate_estimator,
)
from app.ml.data_ingestion import generate_synthetic_credit_data
from app.ml.preprocessing import build_preprocessor
from app.ml.validation import to_canonical_frame, validate_dataframe


@pytest.fixture(scope="module")
def fitted_with_validation():
    df = generate_synthetic_credit_data(1500, seed=3)
    rep = validate_dataframe(df)
    canon = to_canonical_frame(df, rep.column_mapping)
    train = canon.sample(frac=0.7, random_state=0)
    val = canon.drop(train.index)
    pipe = Pipeline([
        ("prep", build_preprocessor(scale=True)),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
    ]).fit(train.drop(columns=["target"]), train["target"])
    return pipe, val.drop(columns=["target"]), val["target"]


def test_calibration_succeeds_with_sufficient_samples(fitted_with_validation):
    pipe, X_val, y_val = fitted_with_validation
    assert len(y_val) >= MIN_CALIBRATION_ROWS
    assert int((y_val == 1).sum()) >= MIN_CALIBRATION_POSITIVES

    calibrated, info = calibrate_estimator(pipe, X_val, y_val)

    assert info["calibrated"] is True
    assert info["method"] == "isotonic"
    assert info["strategy"] in {"frozen_estimator", "cv_prefit"}
    assert isinstance(calibrated, CalibratedClassifierCV)

    proba = calibrated.predict_proba(X_val)[:, 1]
    assert proba.shape == (len(X_val),)
    assert np.all(np.isfinite(proba))
    assert proba.min() >= 0.0 and proba.max() <= 1.0


def test_calibration_uses_frozen_estimator_on_modern_sklearn(fitted_with_validation):
    """scikit-learn >= 1.6 must go through FrozenEstimator, not cv='prefit'."""
    import sklearn

    pipe, X_val, y_val = fitted_with_validation
    _, info = calibrate_estimator(pipe, X_val, y_val)
    if tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 6):
        assert info["strategy"] == "frozen_estimator"
    else:  # pragma: no cover
        assert info["strategy"] == "cv_prefit"


def test_calibration_emits_no_deprecation_warning(fitted_with_validation):
    pipe, X_val, y_val = fitted_with_validation
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibrate_estimator(pipe, X_val, y_val)
    messages = " ".join(str(w.message) for w in caught)
    assert "cv='prefit'" not in messages, "deprecated cv='prefit' path was used"
    assert "deprecated" not in messages.lower(), f"deprecation emitted: {messages}"


def test_calibration_falls_back_when_validation_too_small(fitted_with_validation):
    pipe, X_val, y_val = fitted_with_validation
    tiny = X_val.head(20)
    tiny_y = y_val.head(20)

    calibrated, info = calibrate_estimator(pipe, tiny, tiny_y)

    assert info["calibrated"] is False
    assert "too small" in info["reason"].lower()
    assert info["required"]["min_rows"] == MIN_CALIBRATION_ROWS
    # the original estimator is returned unchanged and still works
    assert calibrated is pipe
    assert calibrated.predict_proba(tiny).shape == (20, 2)


def test_calibration_falls_back_with_too_few_positives(fitted_with_validation):
    pipe, X_val, y_val = fitted_with_validation
    negatives = y_val[y_val == 0]
    positives = y_val[y_val == 1].head(3)
    idx = list(negatives.index) + list(positives.index)
    sub_y = y_val.loc[idx]
    sub_X = X_val.loc[idx]
    assert int((sub_y == 1).sum()) < MIN_CALIBRATION_POSITIVES

    _, info = calibrate_estimator(pipe, sub_X, sub_y)
    assert info["calibrated"] is False
    assert "positives" in info["reason"].lower()


def test_calibration_reports_failure_when_fit_raises(fitted_with_validation, monkeypatch):
    """A fit-time exception must be reported as failure, never as success."""
    import app.ml.calibrate as cal_mod

    pipe, X_val, y_val = fitted_with_validation

    class BoomCalibrator:
        def __init__(self, *a, **k):
            pass

        def fit(self, X, y):
            raise RuntimeError("simulated calibration failure")

    monkeypatch.setattr(cal_mod, "CalibratedClassifierCV", BoomCalibrator)
    calibrated, info = calibrate_estimator(pipe, X_val, y_val)

    assert info["calibrated"] is False
    assert "simulated calibration failure" in info["reason"]
    assert calibrated is pipe


def test_calibration_improves_or_reports_brier(fitted_with_validation):
    """Brier scores must be computed from real probabilities on both paths."""
    from sklearn.metrics import brier_score_loss

    pipe, X_val, y_val = fitted_with_validation
    base_brier = brier_score_loss(y_val, pipe.predict_proba(X_val)[:, 1])
    assert 0.0 <= base_brier <= 1.0

    calibrated, info = calibrate_estimator(pipe, X_val, y_val)
    assert info["calibrated"] is True
    cal_brier = brier_score_loss(y_val, calibrated.predict_proba(X_val)[:, 1])
    assert 0.0 <= cal_brier <= 1.0


def test_assess_calibration_handles_single_class():
    df = generate_synthetic_credit_data(200, seed=2)
    rep = validate_dataframe(df)
    canon = to_canonical_frame(df, rep.column_mapping)
    X = canon.drop(columns=["target"])
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=200)),
    ]).fit(X, canon["target"])
    single = pd.Series(np.zeros(50, dtype=int))
    result = assess_calibration(pipe, X.head(50), single)
    assert result["assessed"] is False
    assert "single class" in result["reason"].lower()
