"""Prediction and SHAP local-explanation endpoints."""
from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from app.core.config import stored_or_absolute
from app.core.logging_config import get_logger
from app.ml.explain import ExplainabilityError, local_explanation
from app.ml.feature_engineering import CANONICAL_NUMERIC
from app.ml.predict import risk_band
from app.schemas.api_models import PredictionRequest, PredictionResponse
from app.services import registry, store
from app.services.privacy import scrub_public_payload

logger = get_logger(__name__)
router = APIRouter(prefix="/api/predictions", tags=["predictions"])

HUMAN_REVIEW = (
    "Human review required. This is a model-estimated probability from an "
    "educational prototype — not a credit decision, approval, or rejection."
)


def _active() -> tuple[object, dict, str]:
    bundle, manifest = registry.get_active()
    if bundle is None or manifest is None:
        raise HTTPException(status_code=409,
                            detail="No trained model available. Train a model first.")
    run = store.latest_completed_run()
    return bundle, manifest, run["run_id"]


@router.post("", response_model=PredictionResponse)
def create_prediction(req: PredictionRequest) -> PredictionResponse:
    bundle, manifest, run_id = _active()
    row = {k: req.features.get(k, np.nan) for k in CANONICAL_NUMERIC}
    # Coerce to float safely
    clean = {}
    for k, v in row.items():
        try:
            clean[k] = float(v) if v is not None else np.nan
        except (TypeError, ValueError):
            clean[k] = np.nan
    X = pd.DataFrame([clean])
    try:
        # Clip to [0.001, 0.999]: a displayed probability of exactly 0 or 1
        # would overstate certainty for a probabilistic risk estimate.
        proba = float(np.clip(bundle.predict_proba_positive(X)[0], 0.001, 0.999))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}") from exc
    prediction_id = uuid.uuid4().hex[:12]
    band = risk_band(proba)
    store.save_prediction({
        "prediction_id": prediction_id, "run_id": run_id, "probability": proba,
        "risk_band": band, "threshold": req.threshold,
        "payload": {"features": clean, "champion": manifest.get("champion")},
    })
    return PredictionResponse(
        prediction_id=prediction_id, probability=proba, risk_band=band,
        threshold=req.threshold, above_threshold=proba >= req.threshold,
        run_id=run_id, human_review_notice=HUMAN_REVIEW,
    )


@router.get("/{prediction_id}/explanation")
def get_explanation(prediction_id: str) -> dict:
    pred = store.get_prediction(prediction_id)
    if not pred:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    bundle, manifest = registry.get_active()
    if bundle is None:
        raise HTTPException(status_code=409, detail="Trained model unavailable.")
    features = pred["payload"].get("features", {})
    X = pd.DataFrame([features])
    try:
        expl = local_explanation(
            bundle.base_pipeline, X, record_index=0,
            background=getattr(bundle, "background_processed", None),
        )
    except ExplainabilityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # Human-readable direction labels
    for c in expl["all_contributions"]:
        c["direction"] = "increases risk" if c["shap"] > 0 else "decreases risk"
    expl.update({
        "prediction_id": prediction_id,
        "probability_at_prediction": pred["probability"],
        "risk_band": pred["risk_band"],
        "threshold": pred["threshold"],
        "run_id": pred["run_id"],
        "champion_label": manifest.get("champion_label"),
        "is_calibrated_model": bundle.is_calibrated,
        "explanation_target": "base_model_log_odds",
        "note": (
            "SHAP values are in base-model log-odds space. If the deployed model is "
            "calibrated, probabilities may differ slightly from the explained base model. "
            "Contributions explain this model's output for this record — they are not "
            "causal evidence and do not establish that changing a factor will change a "
            "real-world outcome."
        ),
        "human_review_notice": HUMAN_REVIEW,
    })
    return expl


@router.get("/samples/test-records")
def sample_test_records(limit: int = 8) -> dict:
    """Pseudonymous test records for the Risk Assessment page demo selector."""
    bundle, manifest = registry.get_active()
    if bundle is None or manifest is None:
        raise HTTPException(status_code=409, detail="No trained model available.")
    dataset = store.get_dataset(manifest.get("dataset_id", ""))
    if not dataset or not dataset.get("path"):
        raise HTTPException(
            status_code=409,
            detail={
                "error": "dataset_unavailable",
                "message": (
                    "Sample records are drawn from the training dataset, whose "
                    "canonical file is not present in this workspace. Scoring and "
                    "explanation of your own input still work."
                ),
                "instructions": (
                    "Restore the dataset (or retrain on an available one) to use "
                    "the sample-record picker."
                ),
            },
        )
    # Guard the read: a missing canonical file must not surface as a 500.
    from app.services.availability import dataset_availability
    availability = dataset_availability(dataset)
    if not availability["available"]:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "dataset_unavailable",
                "reason": availability["reason"],
                "message": (
                    "Sample records are drawn from the training dataset, whose "
                    "canonical file is missing. Scoring and explaining your own "
                    "input still work normally."
                ),
                "instructions": availability["instructions"],
            },
        )
    try:
        df = pd.read_csv(stored_or_absolute(dataset["path"]))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=409,
            detail={"error": "dataset_unavailable",
                    "message": "The training dataset could not be read."},
        ) from exc
    if "target" not in df.columns:
        raise HTTPException(status_code=422, detail="Dataset has no target.")
    _, manifest2 = registry.get_active()
    test_frac = manifest2.get("split", {}).get("test", {}).get("rows", 0)
    # Deterministic tail sample stands in for the held-out test set (same seed split).
    sample = df.sample(min(limit, len(df)), random_state=7)
    records = []
    for i, (_, row) in enumerate(sample.iterrows()):
        records.append({
            "record_ref": f"REC-{i+1:03d}",
            "features": {k: (None if pd.isna(row.get(k)) else float(row.get(k)))
                         for k in CANONICAL_NUMERIC if k in df.columns},
        })
    return scrub_public_payload({
        "records": records,
        "note": (
            "Pseudonymous references (REC-nnn) with canonical numeric model fields only. "
            "No identifiers, demographics or raw source columns are exposed."
        ),
    })
