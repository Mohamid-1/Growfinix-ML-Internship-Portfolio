"""Prediction utilities: single/batch inference with a fitted pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd


def risk_band(probability: float) -> str:
    """Human-readable risk band (decision-support signal, not a decision)."""
    if probability < 0.15:
        return "Low"
    if probability < 0.30:
        return "Moderate"
    if probability < 0.50:
        return "Elevated"
    return "High"


def predict_probabilities(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities for canonical input rows."""
    return np.asarray(pipeline.predict_proba(X)[:, 1], dtype=float)


def predict_records(
    pipeline, X: pd.DataFrame, threshold: float = 0.5
) -> list[dict]:
    """Predict a batch of canonical rows. Returns per-record dicts."""
    # Probabilities are clipped to [0.001, 0.999]: an exact 0 or 1 would overstate
    # certainty and is not meaningful for a probabilistic risk estimate.
    probas = np.clip(predict_probabilities(pipeline, X), 0.001, 0.999)
    out = []
    for i, p in enumerate(probas):
        out.append({
            "row_index": int(i),
            "probability": float(p),
            "above_threshold": bool(p >= threshold),
            "risk_band": risk_band(float(p)),
        })
    return out
