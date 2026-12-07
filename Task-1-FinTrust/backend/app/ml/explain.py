"""SHAP explainability: global importance and per-record local explanations.

Uses the appropriate explainer for the model family:
- TreeExplainer for Random Forest / XGBoost (positive class output).
- LinearExplainer for Logistic Regression (coefficients in log-odds space).

All explanations correspond to the exact fitted pipeline used for inference:
we explain the *preprocessed feature representation* that the estimator sees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.ml.preprocessing import get_feature_names


class ExplainabilityError(RuntimeError):
    """Raised when SHAP explanations cannot be produced for the given model."""


def _preprocess(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Apply the pipeline's preprocessing to get the estimator input matrix."""
    prep = pipeline[:-1] if hasattr(pipeline, "__getitem__") else pipeline
    transformed = prep.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return np.asarray(transformed, dtype=float)


def _feature_names(pipeline: Pipeline, n_features: int | None = None) -> list[str]:
    names = get_feature_names(pipeline)
    if names:
        return names
    return [f"feature_{i}" for i in range(n_features or 0)]


#: Upper bound on background rows handed to SHAP. TreeExplainer's masker
#: subsamples to 100 by default; matching it here avoids SHAP's warning about
#: a larger background being silently reduced.
SHAP_BACKGROUND_MAX = 100


def _build_explainer(pipeline: Pipeline, background: np.ndarray):
    import shap

    estimator = pipeline.steps[-1][1]
    class_name = type(estimator).__name__
    bg = np.asarray(background, dtype=float)[:SHAP_BACKGROUND_MAX]
    if class_name in {"RandomForestClassifier", "XGBClassifier"}:
        # max_samples matches the provided background so SHAP does not warn and
        # the explanation baseline is deterministic.
        masker = shap.maskers.Independent(bg, max_samples=len(bg))
        return shap.TreeExplainer(estimator, data=masker), class_name
    if class_name == "LogisticRegression":
        # LinearExplainer in log-odds space around the background mean.
        return shap.LinearExplainer(estimator, bg), class_name
    raise ExplainabilityError(f"No SHAP explainer configured for {class_name}.")


def _extract_positive_class(values: np.ndarray) -> np.ndarray:
    """Normalise SHAP output to a 2-D array (n_samples, n_features) for class 1."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 3:
        # shap returns (n_samples, n_features, n_classes) for some tree models
        if arr.shape[2] == 2:
            arr = arr[:, :, 1]
        else:
            arr = arr[:, :, -1]
    if arr.ndim == 2:
        return arr
    raise ExplainabilityError(f"Unsupported SHAP output shape: {arr.shape}")


def global_importance(model, X: pd.DataFrame, background=None) -> dict:
    """Mean absolute SHAP value per feature, ranked. Returns chart-ready dict.

    `background` is an optional preprocessed reference sample (e.g. from the
    stored model bundle); when omitted it is derived from X.
    """
    pipeline = model.pipeline if hasattr(model, "pipeline") else model
    estimator = pipeline.steps[-1][1]
    class_name = type(estimator).__name__
    try:
        if background is not None:
            bg = np.asarray(background, dtype=float)
        else:
            bg = _preprocess(pipeline, X.head(min(200, len(X))))
        explainer, kind = _build_explainer(pipeline, bg)
    except ExplainabilityError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ExplainabilityError(f"Could not build SHAP explainer: {exc}") from exc

    X_sample = X.sample(min(200, len(X)), random_state=42) if len(X) > 200 else X
    # For TreeExplainer with XGBoost we can pass the estimator-input matrix;
    # with sklearn RF TreeExplainer works on the estimator-input matrix too.
    try:
        shap_values = explainer.shap_values(_preprocess(pipeline, X_sample))
        vals = _extract_positive_class(shap_values)
    except Exception as exc:  # noqa: BLE001
        raise ExplainabilityError(f"SHAP computation failed: {exc}") from exc

    names = _feature_names(pipeline, vals.shape[1])
    if len(names) < vals.shape[1]:
        names += [f"feature_{i}" for i in range(len(names), vals.shape[1])]
    names = names[: vals.shape[1]]
    importance = pd.DataFrame({
        "feature": names,
        "mean_abs_shap": np.abs(vals).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return {
        "method": f"SHAP {kind}",
        "n_samples_explained": int(len(X_sample)),
        "features": importance["feature"].tolist(),
        "mean_abs_shap": [float(v) for v in importance["mean_abs_shap"]],
        "top_feature": importance["feature"].iloc[0] if len(importance) else None,
    }


def local_explanation(
    model, X: pd.DataFrame, record_index: int | None = None, background=None
) -> dict:
    """SHAP explanation for a single record (by positional index into X).

    `background` must be a preprocessed reference sample from the training or
    held-out data. Explaining a record against itself yields all-zero
    contributions, so a real background distribution is required for a
    meaningful local explanation.
    """
    pipeline = model.pipeline if hasattr(model, "pipeline") else model
    if record_index is None:
        record_index = 0
    if record_index < 0 or record_index >= len(X):
        raise ExplainabilityError("record_index out of range.")
    row = X.iloc[[record_index]]
    preprocessed = _preprocess(pipeline, row)

    proba = float(pipeline.predict_proba(row)[0, 1])
    estimator = pipeline.steps[-1][1]
    class_name = type(estimator).__name__

    try:
        if background is not None:
            bg = np.asarray(background, dtype=float)
        else:
            bg = _preprocess(pipeline, X.sample(min(200, len(X)), random_state=42))
        if bg.shape[0] < 5:
            raise ExplainabilityError(
                "Insufficient SHAP background data: at least 5 reference records are "
                "required for a meaningful local explanation."
            )
        explainer, kind = _build_explainer(pipeline, bg)
        shap_values = explainer.shap_values(preprocessed)
        vals = _extract_positive_class(shap_values)[0]
    except ExplainabilityError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ExplainabilityError(f"SHAP computation failed: {exc}") from exc

    names = _feature_names(pipeline, len(vals))
    if len(names) < len(vals):
        names += [f"feature_{i}" for i in range(len(names), len(vals))]
    names = names[: len(vals)]

    base_value = None
    try:
        base_arr = np.asarray(explainer.expected_value, dtype=float).ravel()
        base_value = float(base_arr[1] if base_arr.size > 1 else base_arr[0])
    except Exception:  # noqa: BLE001
        base_value = None

    contributions = sorted(
        (
            {"feature": n, "value": float(preprocessed[0, i]), "shap": float(vals[i])}
            for i, n in enumerate(names)
        ),
        key=lambda r: abs(r["shap"]),
        reverse=True,
    )
    return {
        "method": f"SHAP {kind}",
        "model_class": class_name,
        "probability": proba,
        "base_value": base_value,
        "top_contributions": contributions[:15],
        "all_contributions": contributions,
    }
