"""Training endpoints."""
from __future__ import annotations

import uuid

import pandas as pd
from fastapi import APIRouter, HTTPException

from app.core.config import settings, stored_or_absolute
from app.schemas.api_models import TrainOptions, TrainStartResponse
from app.services import store
from app.services.availability import dataset_availability
from app.services.privacy import scrub_public_payload
from app.services.training_service import start_training_run

router = APIRouter(prefix="/api/training", tags=["training"])


@router.post("/run", response_model=TrainStartResponse, status_code=202)
def start_run(options: TrainOptions) -> TrainStartResponse:
    rec = store.get_dataset(options.dataset_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found. Upload or create a demo dataset first.")
    # Availability gate. A dataset record can exist while its canonical training
    # file is absent (the historical UCI frame is deliberately not redistributed).
    # Refuse to start rather than failing deep inside the training job.
    availability = dataset_availability(rec)
    if not availability["available"]:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "dataset_unavailable",
                "reason": availability["reason"],
                "dataset_id": options.dataset_id,
                "message": availability["message"],
                "instructions": availability["instructions"],
                "required_path": availability["required_path"],
                "note": (
                    "Existing model artifacts and evaluation results for this "
                    "dataset remain available for scoring and comparison."
                ),
            },
        )

    path = rec.get("path")
    try:
        canon = pd.read_csv(stored_or_absolute(path))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=409,
            detail={
                "error": "dataset_unavailable",
                "reason": "unreadable_canonical_file",
                "dataset_id": options.dataset_id,
                "message": "The canonical training file exists but could not be parsed.",
                "instructions": availability["instructions"],
            },
        ) from exc
    if "target" not in canon.columns:
        raise HTTPException(status_code=422, detail="Dataset has no target column; supervised training cannot run.")

    run_id = uuid.uuid4().hex[:12]
    opts = options.model_dump()
    # Resolve provenance from the dataset record so manifests cannot mislabel data.
    origin = "synthetic" if rec.get("is_synthetic") else "user_upload"
    if str(rec.get("source", "")).startswith("uci"):
        origin = "historical_public"
    opts["dataset_origin"] = origin
    opts["dataset_provenance"] = rec.get("provenance") or {}
    store.create_run(run_id, options.dataset_id, opts)
    start_training_run(run_id, canon, options.dataset_id, rec["name"], opts)
    return TrainStartResponse(run_id=run_id, status="queued")


@router.get("")
def list_runs() -> list[dict]:
    return scrub_public_payload(store.list_runs())


@router.get("/{run_id}")
def get_run(run_id: str) -> dict:
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    manifest = run.get("manifest")
    if manifest and isinstance(manifest, dict) and "curves" in manifest:
        # Omit heavy curve arrays from the polling payload; available via /metrics.
        manifest = {k: v for k, v in manifest.items() if k != "curves"}
        manifest["curves_available"] = True
    return scrub_public_payload({
        "run_id": run["run_id"], "status": run["status"], "log": run["log"],
        "manifest": manifest, "error": run.get("error"),
        "created_at": run["created_at"], "updated_at": run["updated_at"],
    })
