"""Model registry: load/refresh the active model bundle and expose SHAP."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import joblib

from app.core.config import settings
from app.core.logging_config import get_logger
from app.ml.bundle import ModelBundle

logger = get_logger(__name__)
_lock = threading.Lock()
_cache: dict[str, object] = {"bundle": None, "run_id": None}


def load_bundle(run_id: str) -> ModelBundle | None:
    manifest_path = settings.artifacts_dir / "reports" / f"{run_id}_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    model_rel = manifest.get("model_path")
    if not model_rel:
        return None
    model_path = settings.artifacts_dir / model_rel
    if not model_path.exists():
        return None
    with _lock:
        if _cache["run_id"] == run_id and _cache["bundle"] is not None:
            return _cache["bundle"]  # type: ignore[return-value]
        try:
            bundle = joblib.load(model_path)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to load model bundle %s: %s", model_path, exc)
            return None
        _cache["bundle"] = bundle
        _cache["run_id"] = run_id
    return bundle


def get_active() -> tuple[ModelBundle | None, dict | None]:
    """Return (bundle, manifest) for the most recent completed run in the store."""
    from app.services import store

    run = store.latest_completed_run()
    if not run or not run.get("manifest"):
        return None, None
    manifest = run["manifest"]
    bundle = load_bundle(run["run_id"])
    return bundle, manifest


def model_ready() -> bool:
    bundle, _ = get_active()
    return bundle is not None
