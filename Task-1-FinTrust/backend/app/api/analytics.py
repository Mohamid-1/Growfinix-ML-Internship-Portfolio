"""Portfolio analytics endpoints.

Two endpoints back the redesigned dashboard:

``GET /api/analytics/{dataset_id}``
    Full aggregate payload for one dataset scored by the active (or a named) run.

``GET /api/analytics/{dataset_id}/borrowers``
    A page of the *scored* borrower table. This is the only place individual
    records are exposed, and it deliberately never returns raw model inputs: the
    payload carries a pseudonymous reference, the derived band, the model's
    probability and the aggregate metrics the table displays — never names,
    identifiers, or free-text columns. Rows are generated on demand rather than
    stored, so no new copy of borrower data is persisted.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.api.predictions import HUMAN_REVIEW
from app.core.config import stored_or_absolute
from app.core.logging_config import get_logger
from app.ml.analytics import build_analytics, derive_metrics, risk_band_of
from app.ml.feature_engineering import CANONICAL_NUMERIC
from app.services import registry, store
from app.services.availability import dataset_availability

logger = get_logger(__name__)
router = APIRouter(prefix="/api/analytics", tags=["analytics"])

BAND_ORDER = ["Low", "Moderate", "Elevated", "High"]

#: Guard against a pathological page request.
MAX_PAGE_SIZE = 500


def _resolve_run(run_id: str | None) -> tuple[object, dict, str]:
    """Return (bundle, manifest, run_id) for an explicit or active run."""
    if run_id:
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail=f"Run {run_id} not found.")
        if run.get("status") != "completed" or not run.get("manifest"):
            raise HTTPException(
                status_code=409,
                detail=f"Run {run_id} is {run.get('status')} and has no completed manifest.",
            )
        bundle = registry.load_bundle(run_id)
        if bundle is None:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "bundle_unavailable",
                    "message": (
                        f"Run {run_id} completed, but its model artifact is not present "
                        "in this workspace, so records cannot be rescored with it."
                    ),
                },
            )
        return bundle, run["manifest"], run_id

    bundle, manifest = registry.get_active()
    if bundle is None or manifest is None:
        raise HTTPException(
            status_code=409,
            detail="No trained model available. Train a model before opening the dashboard.",
        )
    active = store.latest_completed_run()
    return bundle, manifest, active["run_id"]


def _load_dataset(dataset_id: str) -> tuple[dict, pd.DataFrame]:
    dataset = store.get_dataset(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail=f"Dataset {dataset_id} not found.")
    availability = dataset_availability(dataset)
    if not availability["available"]:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "dataset_unavailable",
                "reason": availability["reason"],
                "dataset_id": dataset_id,
                "message": availability["message"],
                "instructions": availability["instructions"],
                "required_path": availability["required_path"],
            },
        )
    try:
        df = pd.read_csv(stored_or_absolute(dataset["path"]))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=409,
            detail={
                "error": "dataset_unavailable",
                "reason": "unreadable_canonical_file",
                "message": "The canonical training file could not be parsed.",
                "instructions": availability["instructions"],
            },
        ) from exc
    return dataset, df


def _score(df: pd.DataFrame, bundle) -> np.ndarray:
    cols = [c for c in CANONICAL_NUMERIC if c in df.columns]
    if not cols:
        raise HTTPException(
            status_code=422,
            detail=(
                "This dataset has none of the model's canonical feature columns, so it "
                "cannot be scored by the selected run."
            ),
        )
    X = df[cols]
    return np.asarray(bundle.predict_proba_positive(X), dtype=float)


def _prepare(dataset_id: str, run_id: str | None) -> tuple[dict, pd.DataFrame, np.ndarray, str, dict]:
    dataset, df = _load_dataset(dataset_id)
    bundle, manifest, resolved_run = _resolve_run(run_id)
    probs = _score(df, bundle)
    return dataset, df, probs, resolved_run, manifest


@router.get("/{dataset_id}")
def dataset_analytics(dataset_id: str, run_id: str | None = Query(default=None)) -> dict:
    """Aggregate portfolio analytics for a dataset under one model run."""
    dataset, df, probs, resolved_run, manifest = _prepare(dataset_id, run_id)

    threshold = 0.5
    calibration = manifest.get("calibration") or {}
    if isinstance(calibration, dict) and calibration.get("threshold"):
        threshold = float(calibration["threshold"])

    payload = build_analytics(
        df,
        probs,
        dataset_id=dataset_id,
        dataset_name=dataset.get("name", dataset_id),
        run_id=resolved_run,
        champion_label=manifest.get("champion_label") or manifest.get("champion") or "—",
        threshold=threshold,
    )

    # Provenance the UI must be able to show next to every number.
    #
    # IMPORTANT: this describes the *dataset being analysed*, not the run that
    # happens to be active. Reading is_synthetic off the run manifest mislabels a
    # synthetic dataset as "observed public data" whenever the active run was
    # trained elsewhere — found exactly that way.
    payload["is_synthetic"] = bool(dataset.get("is_synthetic"))
    payload["dataset_origin"] = (
        "synthetic" if dataset.get("is_synthetic")
        else "user_upload" if dataset.get("source") == "upload"
        else "historical_public"
    )
    payload["dataset_source"] = dataset.get("source")
    # Distinguish "this run was trained on this dataset" from "this run is being
    # used to rescore a different dataset" — both are legitimate, but the UI must
    # not imply the model was fitted on the data it is scoring.
    payload["run_trained_on_this_dataset"] = (
        manifest.get("dataset_id") == dataset_id
    )
    payload["run_training_dataset"] = manifest.get("dataset_name")
    payload["model_test_metrics"] = manifest.get("test_metrics") or {}
    payload["model_split"] = manifest.get("split") or {}
    payload["human_review_notice"] = HUMAN_REVIEW
    payload["scored_by"] = {
        "run_id": resolved_run,
        "champion": manifest.get("champion"),
        "champion_label": manifest.get("champion_label"),
        "calibration": manifest.get("calibration", {}).get("method")
        if isinstance(manifest.get("calibration"), dict) else None,
        "note": (
            "Records are scored by this run's saved champion bundle. Each run persists "
            "only its champion artifact, so non-champion models cannot rescore records; "
            "their metrics are shown from the evaluation report instead."
        ),
    }
    return payload


@router.get("/{dataset_id}/borrowers")
def borrower_page(
    dataset_id: str,
    run_id: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=MAX_PAGE_SIZE),
    search: str | None = Query(default=None, max_length=64),
    band: str | None = Query(default=None),
    outcome: str | None = Query(default=None, pattern="^(default|repaid|all)$"),
    sort: str = Query(default="probability"),
    direction: str = Query(default="desc", pattern="^(asc|desc)$"),
) -> dict:
    """One page of the scored borrower table.

    Only derived, non-identifying fields are returned. There is intentionally no
    column carrying a name, account number, or any raw uploaded free text.
    """
    _, df, probs, resolved_run, manifest = _prepare(dataset_id, run_id)
    derived = derive_metrics(df)

    # Same display clipping as the aggregate payload, so a table row can never
    # show 100% certainty while the KPI row discloses the clip.
    probs = np.clip(np.asarray(probs, dtype=float), 0.001, 0.999)
    work = pd.DataFrame({
        "record_index": np.arange(len(df)),
        "probability": probs,
    })
    work["risk_band"] = [risk_band_of(float(p)) for p in probs]
    for col in ("utilization", "dti", "outstanding_balance", "delinq_max"):
        if col in derived.columns:
            work[col] = derived[col].to_numpy()
    if "target" in df.columns:
        work["target"] = pd.to_numeric(df["target"], errors="coerce")

    work["borrower_ref"] = work["record_index"].map(lambda i: f"FT-{i + 1:06d}")

    total_unfiltered = int(len(work))

    # ---- filters ----------------------------------------------------------
    if band:
        wanted = {b.strip() for b in band.split(",") if b.strip()}
        unknown = wanted - set(BAND_ORDER)
        if unknown:
            raise HTTPException(400, detail=f"Unknown risk band(s): {sorted(unknown)}")
        work = work[work["risk_band"].isin(wanted)]
    if outcome and outcome != "all" and "target" in work.columns:
        work = work[work["target"] == (1 if outcome == "default" else 0)]
    if search:
        q = search.strip().upper()
        if q:
            work = work[work["borrower_ref"].str.contains(q, na=False)]

    # ---- sort -------------------------------------------------------------
    sort_map = {
        "probability": "probability",
        "borrower_ref": "borrower_ref",
        "utilization": "utilization",
        "dti": "dti",
        "outstanding_balance": "outstanding_balance",
        "delinq_max": "delinq_max",
        "risk_band": "risk_band",
    }
    sort_col = sort_map.get(sort, "probability")
    if sort_col not in work.columns:
        sort_col = "probability"
    if sort_col == "risk_band":
        work["__band_rank"] = work["risk_band"].map({b: i for i, b in enumerate(BAND_ORDER)})
        sort_col = "__band_rank"
    work = work.sort_values(sort_col, ascending=(direction == "asc"), kind="mergesort")
    work = work.drop(columns=[c for c in ("__band_rank",) if c in work.columns])

    total = int(len(work))
    pages = max(1, math.ceil(total / page_size))
    page = min(page, pages)
    start = (page - 1) * page_size
    chunk = work.iloc[start:start + page_size]

    def _r(value):
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return None
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        return None if not np.isfinite(f) else round(f, 4)

    rows = []
    for _, r in chunk.iterrows():
        rows.append({
            "borrower_ref": r["borrower_ref"],
            "probability": _r(r["probability"]),
            "risk_band": r["risk_band"],
            "actual_outcome": (
                None if "target" not in chunk.columns or pd.isna(r.get("target"))
                else ("Default" if float(r["target"]) == 1 else "Repaid")
            ),
            "utilization": _r(r.get("utilization")),
            "dti": _r(r.get("dti")),
            "outstanding_balance": _r(r.get("outstanding_balance")),
            "delinq_max": _r(r.get("delinq_max")),
        })

    return {
        "dataset_id": dataset_id,
        "run_id": resolved_run,
        "page": page,
        "page_size": page_size,
        "pages": pages,
        "total": total,
        "total_unfiltered": total_unfiltered,
        "columns": [
            {"key": "borrower_ref", "label": "Borrower ref", "type": "text"},
            {"key": "actual_outcome", "label": "Actual outcome", "type": "text"},
            {"key": "probability", "label": "Predicted PD", "type": "pct"},
            {"key": "risk_band", "label": "Risk band", "type": "band"},
            {"key": "utilization", "label": "Utilization", "type": "pct"},
            {"key": "dti", "label": "DTI", "type": "pct"},
            {"key": "outstanding_balance", "label": "Balance", "type": "num"},
            {"key": "delinq_max", "label": "Worst delinquency", "type": "num"},
        ],
        "rows": rows,
        "privacy": {
            "pseudonymous": True,
            "note": (
                "References are derived from row position (FT-000123). No name, account "
                "number, contact detail or government identifier is stored or returned."
            ),
            "human_review_notice": HUMAN_REVIEW,
        },
    }
