"""Model registry, metrics, plots and SHAP global endpoints."""
from __future__ import annotations

import json

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core.config import settings, stored_or_absolute
from app.ml.explain import ExplainabilityError, global_importance
from app.services import store
from app.services.privacy import scrub_public_payload

router = APIRouter(prefix="/api/models", tags=["models"])


def _manifest_for(run_id: str | None) -> tuple[str, dict]:
    if run_id:
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found.")
        if not run.get("manifest"):
            raise HTTPException(status_code=409, detail="Run has no manifest yet.")
        return run_id, run["manifest"]
    run = store.latest_completed_run()
    if not run or not run.get("manifest"):
        raise HTTPException(status_code=404, detail="No completed training run available.")
    return run["run_id"], run["manifest"]


@router.get("/plots/{plot_path:path}")
def get_plot(plot_path: str) -> FileResponse:
    """Serve a generated plot. Paths are relative to the artifacts directory."""
    base = settings.artifacts_dir.resolve()
    safe = (base / plot_path).resolve()
    if not safe.is_relative_to(base) or not safe.exists() or safe.suffix != ".png":
        raise HTTPException(status_code=404, detail="Plot not found.")
    return FileResponse(safe, media_type="image/png")


@router.get("")
def list_models() -> dict:
    run = store.latest_completed_run()
    if not run or not run.get("manifest"):
        return {"available": False, "models": [], "champion": None,
                "message": "No trained model yet. Start a training run from the Training page."}
    m = run["manifest"]
    models = []
    for name, info in m.get("models", {}).items():
        models.append({
            "name": name, "label": info.get("label"), "params": info.get("params"),
            "imbalance_handling": info.get("imbalance_handling"),
            "optuna_best_cv_pr_auc": info.get("optuna_best_cv_pr_auc"),
            "validation_metrics": info.get("validation_metrics"),
            "train_metrics": info.get("train_metrics"),
            "test_metrics": info.get("test_metrics"),
            "generalization_gap_pr_auc": info.get("generalization_gap_pr_auc"),
            "is_champion": name == m.get("champion"),
        })
    return scrub_public_payload({
        "available": True, "run_id": run["run_id"], "champion": m.get("champion"),
        "champion_label": m.get("champion_label"),
        "selection_rationale": m.get("selection_rationale"),
        "created_at": m.get("created_at"), "models": models,
        "calibration": m.get("calibration"), "split": m.get("split"),
        "shap": m.get("shap"), "optuna": {k: {"best_params": v.get("best_params"),
        "best_value": v.get("best_value"), "n_trials": v.get("n_trials"),
        "history": v.get("history")} for k, v in m.get("optuna", {}).items()},
        "plots": m.get("plots"), "duration_seconds": m.get("duration_seconds"),
        # Data provenance of THIS run, so the dashboard can label it correctly
        # instead of guessing from whatever datasets happen to be registered.
        "dataset_origin": m.get("dataset_origin", "unknown"),
        "dataset_name": m.get("dataset_name"),
        "is_synthetic": m.get("is_synthetic"),
    })


@router.get("/{run_id}/metrics")
def get_metrics(run_id: str) -> dict:
    rid, manifest = _manifest_for(run_id if run_id != "latest" else None)
    return scrub_public_payload({
        "run_id": rid,
        "models": manifest.get("models"),
        "champion": manifest.get("champion"),
        "champion_test_metrics": manifest.get("champion_test_metrics"),
        "deployed_test_metrics": manifest.get("deployed_test_metrics"),
        "curves": manifest.get("curves"),
        "calibration": manifest.get("calibration"),
        "split": manifest.get("split"),
        "shap": manifest.get("shap"),
        "plots": manifest.get("plots"),
        "selection_rationale": manifest.get("selection_rationale"),
        "dataset_origin": manifest.get("dataset_origin"),
        "is_synthetic": manifest.get("is_synthetic"),
    })


@router.get("/{run_id}/shap/global")
def shap_global(run_id: str) -> dict:
    from app.services.registry import load_bundle
    rid, manifest = _manifest_for(run_id if run_id != "latest" else None)
    bundle = load_bundle(rid)
    if bundle is None:
        raise HTTPException(status_code=404, detail="Model bundle unavailable.")
    # Global SHAP is already computed at training time and stored in the run
    # manifest. Reading the source dataset again is unnecessary and makes this
    # endpoint fail when the canonical file is absent (the historical UCI frame is
    # deliberately not redistributed). Serve the stored values; only recompute as
    # a fallback when the manifest predates that caching.
    stored_shap = manifest.get("shap") or {}
    if stored_shap.get("features") and stored_shap.get("mean_abs_shap"):
        result = {
            "method": stored_shap.get("method"),
            "n_samples_explained": stored_shap.get("n_samples_explained"),
            "features": stored_shap["features"],
            "mean_abs_shap": stored_shap["mean_abs_shap"],
            "top_feature": stored_shap.get("top_feature"),
            "beeswarm_plot": stored_shap.get("beeswarm_plot"),
            "source": "manifest",
        }
    else:  # pragma: no cover - only for manifests written before caching
        dataset = store.get_dataset(manifest.get("dataset_id", ""))
        if not dataset or not dataset.get("path"):
            raise HTTPException(status_code=404, detail="Source dataset unavailable.")
        from app.services.availability import dataset_availability
        if not dataset_availability(dataset)["available"]:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": "dataset_unavailable",
                    "message": (
                        "Global SHAP values are not stored for this run and the "
                        "source dataset is missing, so they cannot be recomputed. "
                        "Retrain to regenerate them."
                    ),
                },
            )
        import pandas as _pd
        df = _pd.read_csv(stored_or_absolute(dataset["path"])).drop(
            columns=["target"], errors="ignore")
        try:
            result = global_importance(
                bundle.base_pipeline, df,
                background=getattr(bundle, "background_processed", None),
            )
        except ExplainabilityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["run_id"] = rid
    result["champion_label"] = manifest.get("champion_label")
    result["caveat"] = (
        "SHAP values explain this model's output on this data. They do not prove "
        "causation and are not evidence that changing a feature changes a real "
        "borrower's outcome."
    )
    return scrub_public_payload(result)


@router.get("/{run_id}/report")
def get_report(run_id: str) -> dict:
    rid, manifest = _manifest_for(run_id if run_id != "latest" else None)
    return scrub_public_payload(manifest)
