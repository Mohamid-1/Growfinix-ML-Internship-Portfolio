"""Serialisable model bundle: base pipeline + optional calibrated wrapper.

SHAP explanations are computed on the *base* estimator (the calibrated wrapper
is not directly explainable by SHAP). The calibrated wrapper, when present,
is used only for probability output. This relationship is documented in the
model card and explained in the API responses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelBundle:
    run_id: str
    champion: str
    champion_label: str
    base_pipeline: Any            # fitted sklearn Pipeline (explainable)
    predict_model: Any            # base pipeline or calibrated wrapper
    is_calibrated: bool = False
    calibration_method: str | None = None
    feature_names: list[str] = field(default_factory=list)
    seed: int = 42
    # Preprocessed sample of held-out records used as the SHAP background
    # distribution. Required for meaningful local explanations: explaining a
    # record against itself yields all-zero contributions.
    background_processed: Any = None

    def predict_proba_positive(self, X):
        return self.predict_model.predict_proba(X)[:, 1]
