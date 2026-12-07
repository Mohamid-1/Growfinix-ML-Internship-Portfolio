"""Dataset endpoints: synthetic demo, CSV upload, profile, value-free preview.

Privacy guarantees enforced here
--------------------------------
* Raw uploaded rows are never persisted to the metadata store.
* Preview responses contain no row-level values and no personal identifiers.
* Public payloads never include stored filesystem paths.
"""
from __future__ import annotations

import uuid

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import MAX_UPLOAD_BYTES, settings, to_stored_path
from app.ml.data_ingestion import (
    dataset_fingerprint, generate_synthetic_credit_data, load_csv_bytes,
)
from app.ml.profiling import profile_dataframe
from app.ml.validation import to_canonical_frame, validate_dataframe
from app.services import store
from app.services.availability import dataset_availability
from app.services.privacy import (
    DISCARDED_IMMEDIATELY, RETAINED_ARTIFACTS, build_safe_preview,
    scrub_public_payload,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

SYNTHETIC_LABEL = "SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA"


def _public_dataset(rec: dict) -> dict:
    """Shape a stored dataset record for public consumption (no paths, no values)."""
    payload = {
        "dataset_id": rec["dataset_id"],
        "name": rec["name"],
        "source": rec.get("source", ""),
        "created_at": rec.get("created_at"),
        "n_rows": rec.get("n_rows", 0),
        "n_cols": rec.get("n_cols", 0),
        "is_synthetic": bool(rec.get("is_synthetic")),
        "target_default_rate": rec.get("target_default_rate"),
        "column_mapping": rec.get("column_mapping", {}),
        "profile": rec.get("profile", {}),
        "preview": rec.get("preview", {}),
        "n_sensitive_dropped": rec.get("n_sensitive_dropped", 0),
        "fingerprint": rec.get("fingerprint", ""),
    }
    if rec.get("is_synthetic"):
        payload["synthetic_label"] = SYNTHETIC_LABEL
    # Availability is surfaced on every dataset representation so the UI can never
    # present an untrainable dataset as ready. Only the reason and message are
    # public; the required path is reported separately on demand.
    availability = dataset_availability(rec)
    payload["available_for_training"] = availability["available"]
    payload["availability_reason"] = availability["reason"]
    if not availability["available"]:
        payload["availability_message"] = availability["message"]
    return scrub_public_payload(payload)


def _register_dataset(df_raw: pd.DataFrame, name: str, source: str, is_synthetic: bool) -> dict:
    report = validate_dataframe(df_raw)
    if not report.is_valid:
        raise HTTPException(status_code=422, detail={
            "message": "Dataset validation failed.", "report": report.to_dict(),
        })
    canon = to_canonical_frame(df_raw, report.column_mapping)
    profile = profile_dataframe(canon)
    dataset_id = uuid.uuid4().hex[:10]

    # Canonical numeric frame only — no identifiers, no demographics, no raw text.
    data_path = settings.artifacts_dir / "logs" / f"dataset_{dataset_id}.csv"
    canon.to_csv(data_path, index=False)

    # Value-free preview: column names, types and aggregates. Never rows.
    excluded = set(report.excluded_columns)
    preview = build_safe_preview(df_raw, excluded=excluded)

    store.save_dataset({
        "dataset_id": dataset_id, "name": name, "source": source,
        "n_rows": len(df_raw), "n_cols": df_raw.shape[1],
        "fingerprint": dataset_fingerprint(df_raw),
        "target_default_rate": report.target_default_rate,
        "is_synthetic": is_synthetic,
        "column_mapping": report.column_mapping,
        "profile": profile,
        "preview": preview,
        "path": to_stored_path(data_path),
        "n_sensitive_dropped": len(report.excluded_columns),
    })

    return scrub_public_payload({
        "dataset_id": dataset_id,
        "name": name,
        "is_synthetic": is_synthetic,
        "validation": report.to_dict(),
        "profile": profile,
        "preview": preview,
        "n_sensitive_dropped": len(report.excluded_columns),
        "synthetic_label": SYNTHETIC_LABEL if is_synthetic else None,
    })


@router.post("/demo", status_code=201)
def create_demo_dataset(n_rows: int = 3000, seed: int = 42) -> dict:
    """Create the deterministic synthetic demonstration dataset."""
    df = generate_synthetic_credit_data(n_rows=n_rows, seed=seed)
    return _register_dataset(df, "Synthetic credit demo", "synthetic_generator_v1", True)


@router.post("/upload", status_code=201)
async def upload_dataset(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413,
                            detail=f"File exceeds {settings.max_upload_mb} MB limit.")
    try:
        df = load_csv_bytes(raw, file.filename or "upload.csv")
    except ValueError as exc:
        # The raw bytes go out of scope here and are never written to disk.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _register_dataset(df, file.filename or "uploaded.csv", "user_upload", False)


@router.get("")
def list_all() -> list[dict]:
    """List datasets — aggregates only, never previews or paths.

    Each entry carries ``available_for_training`` so a client cannot present an
    untrainable dataset as ready. Details (profile, preview) are omitted here to
    keep the list light; the availability flag is computed from the record.
    """
    out = []
    for row in store.list_datasets():
        rec = store.get_dataset(row["dataset_id"]) or row
        availability = dataset_availability(rec)
        entry = {
            "dataset_id": row["dataset_id"],
            "name": row["name"],
            "source": row.get("source", ""),
            "created_at": row.get("created_at"),
            "n_rows": row.get("n_rows", 0),
            "n_cols": row.get("n_cols", 0),
            "is_synthetic": bool(row.get("is_synthetic")),
            "target_default_rate": row.get("target_default_rate"),
            "available_for_training": availability["available"],
            "availability_reason": availability["reason"],
        }
        if not availability["available"]:
            entry["availability_message"] = availability["message"]
        out.append(scrub_public_payload(entry))
    return out


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str) -> dict:
    rec = store.get_dataset(dataset_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return _public_dataset(rec)


@router.get("/{dataset_id}/profile")
def get_profile(dataset_id: str) -> dict:
    rec = store.get_dataset(dataset_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return scrub_public_payload({
        "dataset_id": dataset_id,
        "name": rec["name"],
        "profile": rec["profile"],
        "column_mapping": rec["column_mapping"],
        "is_synthetic": rec["is_synthetic"],
        "n_rows": rec["n_rows"],
        "target_default_rate": rec["target_default_rate"],
        "n_sensitive_dropped": rec.get("n_sensitive_dropped", 0),
        "synthetic_label": SYNTHETIC_LABEL if rec["is_synthetic"] else None,
    })


@router.get("/{dataset_id}/preview")
def get_preview(dataset_id: str) -> dict:
    """Schema preview with **no row-level values**.

    Personal identifiers and demographic columns appear by name only. This is a
    deliberate privacy constraint: there is no endpoint that returns raw rows.
    """
    rec = store.get_dataset(dataset_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    preview = rec.get("preview") or {}
    return scrub_public_payload({
        "dataset_id": dataset_id,
        "is_synthetic": rec["is_synthetic"],
        "synthetic_label": SYNTHETIC_LABEL if rec["is_synthetic"] else None,
        **preview,
    })


@router.get("/{dataset_id}/retention")
def get_retention(dataset_id: str) -> dict:
    """Document exactly what is retained for this dataset and what is discarded."""
    rec = store.get_dataset(dataset_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return scrub_public_payload({
        "dataset_id": dataset_id,
        "retained": RETAINED_ARTIFACTS,
        "discarded_immediately": list(DISCARDED_IMMEDIATELY),
        "sensitive_columns_dropped": rec.get("n_sensitive_dropped", 0),
        "note": (
            "Raw uploaded rows are never stored in the metadata database. Only the "
            "canonical numeric model frame (mapped fields, sensitive columns removed) "
            "is kept so the model can be retrained and audited."
        ),
    })


@router.get("/{dataset_id}/availability")
def get_availability(dataset_id: str) -> dict:
    """Whether this dataset can be trained on right now, and what to do if not."""
    rec = store.get_dataset(dataset_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return scrub_public_payload(dataset_availability(rec))


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict:
    """Purge a dataset record and its retained canonical file."""
    rec = store.get_dataset(dataset_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    removed_file = store.purge_dataset(dataset_id)
    return {"dataset_id": dataset_id, "deleted": True, "file_removed": removed_file}
