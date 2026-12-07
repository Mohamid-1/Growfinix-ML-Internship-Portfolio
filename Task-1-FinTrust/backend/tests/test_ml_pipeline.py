"""Tests for splitting, imbalance weights, model fitting, evaluation, SHAP."""
import numpy as np
import pandas as pd
import pytest

from app.ml.data_ingestion import generate_synthetic_credit_data
from app.ml.evaluate import compute_metrics, threshold_analysis
from app.ml.preprocessing import build_preprocessor, get_feature_names
from app.ml.splitting import (
    compute_class_weights, compute_scale_pos_weight, split_data,
)
from app.ml.validation import to_canonical_frame, validate_dataframe


@pytest.fixture(scope="module")
def canon_df():
    df = generate_synthetic_credit_data(600, seed=3)
    rep = validate_dataframe(df)
    return to_canonical_frame(df, rep.column_mapping)


@pytest.fixture(scope="module")
def splits(canon_df):
    return split_data(canon_df, seed=42)


def test_splits_are_disjoint(splits):
    train, val, test, info = splits
    assert len(train) + len(val) + len(test) == 600
    assert info["train"]["rows"] == len(train)
    idx = set(train.index) | set(val.index) | set(test.index)
    assert len(idx) == 600  # no overlap


def test_split_preserves_target_separation(splits):
    train, val, test, _ = splits
    assert "target" in train.columns and "target" in test.columns


def test_class_weights_balanced():
    y = pd.Series([0] * 90 + [1] * 10)
    w = compute_class_weights(y)
    assert w[1] > w[0]
    assert w[1] == pytest.approx(5.0)


def test_scale_pos_weight():
    y = pd.Series([0] * 80 + [1] * 20)
    assert compute_scale_pos_weight(y) == pytest.approx(4.0)


def test_all_models_fit_and_predict_proba(canon_df):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier

    train, val, _, _ = split_data(canon_df, seed=42)
    X_tr = train.drop(columns=["target"])
    y_tr = train["target"]
    X_va = val.drop(columns=["target"])
    spw = compute_scale_pos_weight(y_tr)
    estimators = {
        "logistic_regression": (LogisticRegression(class_weight="balanced", max_iter=500), True),
        "random_forest": (RandomForestClassifier(n_estimators=30, max_depth=4, class_weight="balanced_subsample", random_state=1), False),
        "xgboost": (XGBClassifier(n_estimators=30, max_depth=3, scale_pos_weight=spw, random_state=1, eval_metric="logloss"), False),
    }
    for name, (est, scale) in estimators.items():
        pipe = Pipeline([("prep", build_preprocessor(scale=scale)), ("clf", est)])
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_va)[:, 1]
        assert proba.shape[0] == len(X_va)
        assert proba.min() >= 0 and proba.max() <= 1


def test_preprocessing_not_fitted_on_full_data(canon_df):
    """Imputer statistics must come from the training fold only."""
    train, val, _, _ = split_data(canon_df, seed=42)
    X_tr = train.drop(columns=["target"])
    X_va = val.drop(columns=["target"]).copy()
    X_va.loc[:, "income"] = np.nan  # val has no income at all
    prep = build_preprocessor().fit(X_tr, train["target"])
    out = prep.transform(X_va)  # should not crash: training stats impute
    assert not np.isnan(out).all()


def test_metrics_handles_single_class_safely():
    y = np.zeros(20)
    p = np.random.default_rng(0).random(20)
    m = compute_metrics(y, p)
    assert m["recall"] == 0.0
    assert m["roc_auc"] is None  # undefined with one class


def test_threshold_analysis_cost_monotonicity():
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.3).astype(int)
    p = np.clip(y * 0.4 + rng.random(200) * 0.6, 0, 1)
    res = threshold_analysis(y, p, cost_fp=1.0, cost_fn=5.0)
    recalls = [pt["recall"] for pt in res["points"]]
    # recall must be non-increasing as threshold rises
    assert all(recalls[i] >= recalls[i + 1] - 1e-9 for i in range(len(recalls) - 1))
    assert res["best_threshold_by_cost"] is not None


def test_shap_global_and_local(canon_df):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from app.ml.explain import global_importance, local_explanation

    train, val, _, _ = split_data(canon_df, seed=42)
    X_tr = train.drop(columns=["target"])
    y_tr = train["target"]
    pipe = Pipeline([("prep", build_preprocessor()), ("clf",
        RandomForestClassifier(n_estimators=40, max_depth=5, class_weight="balanced_subsample", random_state=1))])
    pipe.fit(X_tr, y_tr)
    X_small = val.drop(columns=["target"]).head(40)

    gi = global_importance(pipe, X_small)
    assert len(gi["features"]) == len(gi["mean_abs_shap"])
    assert all(np.isfinite(v) for v in gi["mean_abs_shap"])
    # named features, not placeholders
    assert not all(f.startswith("feature_") for f in gi["features"])

    loc = local_explanation(pipe, X_small, record_index=0)
    assert 0 <= loc["probability"] <= 1
    contribs = loc["top_contributions"]
    assert len(contribs) > 0
    assert all(np.isfinite(c["shap"]) for c in contribs)
    assert all("feature" in c and "value" in c for c in contribs)


def test_shap_local_out_of_range(canon_df):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from app.ml.explain import ExplainabilityError, local_explanation

    train, _, _, _ = split_data(canon_df, seed=42)
    X_tr = train.drop(columns=["target"])
    pipe = Pipeline([("prep", build_preprocessor(scale=True)),
                     ("clf", LogisticRegression(max_iter=300))]).fit(X_tr, train["target"])
    with pytest.raises(ExplainabilityError):
        local_explanation(pipe, X_tr.head(5), record_index=99)


def test_feature_names_are_named(canon_df):
    prep = build_preprocessor(scale=True).fit(canon_df.drop(columns=["target"]), canon_df["target"])
    names = get_feature_names(prep)
    assert "dti" in names and "utilization" in names
    assert "target" not in names and "record_id" not in names


def test_local_explanation_requires_real_background(canon_df):
    """Regression test: explaining a single record against itself produces
    all-zero SHAP contributions. A real background sample must be used."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from app.ml.explain import _preprocess, local_explanation

    train, val, _, _ = split_data(canon_df, seed=42)
    X_tr = train.drop(columns=["target"])
    pipe = Pipeline([("prep", build_preprocessor(scale=True)),
                     ("clf", LogisticRegression(max_iter=500))]).fit(X_tr, train["target"])
    X_val = val.drop(columns=["target"]).head(60)
    background = _preprocess(pipe, X_val)

    loc = local_explanation(pipe, X_val, record_index=0, background=background)
    total_abs = sum(abs(c["shap"]) for c in loc["all_contributions"])
    assert total_abs > 1e-6, "SHAP contributions were all zero — background was degenerate"
    assert loc["base_value"] is not None


def test_local_explanation_rejects_tiny_background(canon_df):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from app.ml.explain import ExplainabilityError, _preprocess, local_explanation

    train, val, _, _ = split_data(canon_df, seed=42)
    X_tr = train.drop(columns=["target"])
    pipe = Pipeline([("prep", build_preprocessor(scale=True)),
                     ("clf", LogisticRegression(max_iter=300))]).fit(X_tr, train["target"])
    X_val = val.drop(columns=["target"]).head(20)
    tiny_bg = _preprocess(pipe, X_val.head(2))
    with pytest.raises(ExplainabilityError):
        local_explanation(pipe, X_val, record_index=0, background=tiny_bg)
