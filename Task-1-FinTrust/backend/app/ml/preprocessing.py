"""Preprocessing pipelines: feature engineering + constant-column drop +
imputation + optional scaling.

All preprocessing statistics (dropped columns, imputation values, scaling)
are learned on training folds only, inside sklearn Pipelines, so
cross-validation and the held-out test set are never leaked into.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.feature_engineering import FinancialFeatureTransformer


class ColumnPruner(BaseEstimator, TransformerMixin):
    """Drop columns that were entirely missing in the training fold.

    Optional source fields (e.g. loan_amount) that a dataset does not contain
    would otherwise be constant-NaN columns. Pruning is fitted on training
    data only. Imputation indicators on remaining columns are retained.
    """

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        # keep columns that have at least one non-NaN value in training data
        self.kept_indices_ = [i for i in range(arr.shape[1]) if not np.isnan(arr[:, i]).all()]
        self.dropped_indices_ = [i for i in range(arr.shape[1]) if i not in set(self.kept_indices_)]
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr[:, self.kept_indices_]

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"feature_{i}" for i in self.kept_indices_])
        return np.array([input_features[i] for i in self.kept_indices_])


def build_preprocessor(scale: bool = False) -> Pipeline:
    """Build the full preprocessing pipeline.

    Steps: FinancialFeatureTransformer -> training-fold constant-column prune
    -> median imputation (with missingness indicators) -> optional scaling.
    """
    steps: list[tuple[str, object]] = [
        ("features", FinancialFeatureTransformer()),
        ("prune", ColumnPruner()),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Feature names after preprocessing (for SHAP / reporting).

    Accepts either the standalone preprocessing pipeline or a full
    Pipeline(prep -> clf); in the latter case it recurses into the "prep" step.
    """
    try:
        if "features" not in pipeline.named_steps and "prep" in pipeline.named_steps:
            return get_feature_names(pipeline.named_steps["prep"])
        names = list(pipeline.named_steps["features"].get_feature_names_out())
        kept = pipeline.named_steps["prune"].kept_indices_
        base = [names[i] for i in kept]
        imputer = pipeline.named_steps["impute"]
        if getattr(imputer, "add_indicator", False) and imputer.indicator_ is not None:
            for i in imputer.indicator_.features_:
                base.append(f"{base[int(i)]}__was_missing")
        return base
    except Exception:
        return []
