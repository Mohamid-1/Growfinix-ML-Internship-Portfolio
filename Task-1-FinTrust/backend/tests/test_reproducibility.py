"""Tests for reproducibility, persistence and reproducibility of artifacts."""
import numpy as np
import pandas as pd
import pytest

from app.ml.data_ingestion import dataset_fingerprint, generate_synthetic_credit_data
from app.ml.validation import to_canonical_frame, validate_dataframe


def test_synthetic_generation_is_deterministic():
    a = generate_synthetic_credit_data(200, seed=11)
    b = generate_synthetic_credit_data(200, seed=11)
    assert a.equals(b)


def test_different_seeds_differ():
    a = generate_synthetic_credit_data(200, seed=1)
    b = generate_synthetic_credit_data(200, seed=2)
    assert not a.equals(b)


def test_fingerprint_is_stable():
    df = generate_synthetic_credit_data(100, seed=1)
    assert dataset_fingerprint(df) == dataset_fingerprint(df)


def test_saved_pipeline_reloads_equivalent(tmp_path):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from app.ml.preprocessing import build_preprocessor

    df = generate_synthetic_credit_data(400, seed=2)
    rep = validate_dataframe(df)
    canon = to_canonical_frame(df, rep.column_mapping)
    X, y = canon.drop(columns=["target"]), canon["target"]
    pipe = Pipeline([("prep", build_preprocessor(scale=True)),
                     ("clf", LogisticRegression(max_iter=500))]).fit(X, y)
    path = tmp_path / "m.joblib"
    joblib.dump(pipe, path)
    loaded = joblib.load(path)
    a = pipe.predict_proba(X.head(20))[:, 1]
    b = loaded.predict_proba(X.head(20))[:, 1]
    assert np.allclose(a, b)


def test_splitting_is_deterministic():
    from app.ml.splitting import split_data
    df = generate_synthetic_credit_data(300, seed=4)
    rep = validate_dataframe(df)
    canon = to_canonical_frame(df, rep.column_mapping)
    tr1, va1, te1, _ = split_data(canon, seed=7)
    tr2, va2, te2, _ = split_data(canon, seed=7)
    assert tr1.index.equals(tr2.index)
    assert te1.index.equals(te2.index)
