"""Probability calibration fitted on the validation split only.

Compatibility
-------------
scikit-learn 1.6 deprecated ``CalibratedClassifierCV(cv="prefit")``; it is
scheduled for removal in 1.8. The supported replacement is to wrap the fitted
estimator in :class:`sklearn.frozen.FrozenEstimator`. This module prefers
FrozenEstimator and falls back to the legacy ``cv="prefit"`` form only on older
scikit-learn releases that do not provide it.

Honesty
-------
Calibration failure is reported as failure. ``calibrated`` is only ever True
after a calibration object has been *fitted* and can produce probabilities;
every failure path returns the uncalibrated model plus an explicit reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

from app.core.logging_config import get_logger

logger = get_logger(__name__)

#: Minimum validation rows / positives required to attempt calibration.
MIN_CALIBRATION_ROWS = 100
MIN_CALIBRATION_POSITIVES = 20


def _frozen_estimator(estimator):
    """Return a FrozenEstimator wrapper if this scikit-learn provides one."""
    try:
        from sklearn.frozen import FrozenEstimator  # sklearn >= 1.6

        return FrozenEstimator(estimator), "frozen_estimator"
    except Exception:  # noqa: BLE001 - older sklearn
        return None, "cv_prefit"


def assess_calibration(model_pipeline: Pipeline, X_val: pd.DataFrame, y_val: pd.Series) -> dict:
    """Report the base model's Brier score on the validation split."""
    if len(np.unique(y_val)) < 2:
        return {"assessed": False, "reason": "Validation split has a single class."}
    proba = model_pipeline.predict_proba(X_val)[:, 1]
    return {"assessed": True, "validation_brier": float(brier_score_loss(y_val, proba))}


def calibrate_estimator(
    model_pipeline: Pipeline, X_val: pd.DataFrame, y_val: pd.Series, method: str = "isotonic"
) -> tuple[object, dict]:
    """Fit a calibrated wrapper using validation data only.

    Returns ``(estimator, info)`` where ``info["calibrated"]`` is True only when
    calibration actually succeeded and the wrapper produces valid probabilities.
    On any failure the original pipeline is returned unchanged together with a
    machine-readable reason.
    """
    n_rows = int(len(y_val))
    n_pos = int((y_val == 1).sum())
    if n_pos < MIN_CALIBRATION_POSITIVES or n_rows < MIN_CALIBRATION_ROWS:
        return model_pipeline, {
            "calibrated": False,
            "reason": (
                f"Validation split too small for reliable calibration "
                f"({n_rows} rows, {n_pos} positives; need >= {MIN_CALIBRATION_ROWS} "
                f"rows and >= {MIN_CALIBRATION_POSITIVES} positives)."
            ),
            "required": {
                "min_rows": MIN_CALIBRATION_ROWS,
                "min_positives": MIN_CALIBRATION_POSITIVES,
            },
        }

    frozen, strategy = _frozen_estimator(model_pipeline)
    try:
        if frozen is not None:
            calibrated = CalibratedClassifierCV(
                estimator=frozen, method=method, cv=None
            )
        else:  # pragma: no cover - only on scikit-learn < 1.6
            calibrated = CalibratedClassifierCV(
                estimator=model_pipeline, method=method, cv="prefit"
            )
        calibrated.fit(X_val, y_val)
    except Exception as exc:  # noqa: BLE001 - report, never fake success
        logger.warning("Calibration failed (%s): %s", strategy, exc)
        return model_pipeline, {
            "calibrated": False,
            "reason": f"Calibration fit failed ({type(exc).__name__}): {exc}",
            "strategy": strategy,
        }

    # Verify the wrapper actually produces sane probabilities before claiming success.
    try:
        proba = calibrated.predict_proba(X_val[: min(32, n_rows)])[:, 1]
        if not np.all(np.isfinite(proba)) or proba.min() < 0 or proba.max() > 1:
            raise ValueError("calibrated probabilities outside [0, 1]")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Calibrated model failed validation checks: %s", exc)
        return model_pipeline, {
            "calibrated": False,
            "reason": f"Calibrated model failed probability sanity checks: {exc}",
            "strategy": strategy,
        }

    return calibrated, {
        "calibrated": True,
        "method": method,
        "strategy": strategy,
        "fit_rows": n_rows,
        "fit_positives": n_pos,
        "note": "Calibrated on the validation split only; test data never touched.",
    }
