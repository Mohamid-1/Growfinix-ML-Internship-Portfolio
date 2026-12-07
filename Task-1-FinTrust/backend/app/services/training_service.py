"""Background training job management."""
from __future__ import annotations

import threading
import traceback

from app.core.logging_config import get_logger
from app.ml.train import run_training
from app.services import store

logger = get_logger(__name__)
_active_jobs: dict[str, threading.Thread] = {}


def start_training_run(
    run_id: str,
    canonical_df,
    dataset_id: str,
    dataset_name: str,
    options: dict,
) -> None:
    """Launch training in a background thread; status is tracked in SQLite."""

    def _progress(msg: str) -> None:
        store.append_run_log(run_id, msg)
        logger.info("[run %s] %s", run_id, msg)

    def _work() -> None:
        try:
            store.update_run(run_id, status="running")
            _progress("Training job started.")
            manifest = run_training(
                canonical_df=canonical_df,
                dataset_id=dataset_id,
                dataset_name=dataset_name,
                models=options.get("models"),
                n_trials=int(options.get("n_trials", 10)),
                seed=int(options.get("seed", 42)),
                test_size=float(options.get("test_size", 0.2)),
                val_size=float(options.get("val_size", 0.2)),
                calibrate=bool(options.get("calibrate", True)),
                progress=_progress,
                run_id=run_id,
                dataset_origin=options.get("dataset_origin", "unknown"),
                dataset_provenance=options.get("dataset_provenance", {}),
            )
            # Strip heavy curve arrays from the DB copy; manifest file has full.
            store.update_run(run_id, status="completed", manifest=manifest)
            # A newly completed run becomes the served model. Making this explicit
            # keeps "active model" deterministic instead of depending on the
            # created_at of every run in the table.
            store.set_active_run(run_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Training run %s failed", run_id)
            _progress(f"ERROR: {exc}")
            store.update_run(
                run_id, status="failed",
                error=f"{type(exc).__name__}: {exc}",
                manifest={"trace": traceback.format_exc(limit=3)},
            )
        finally:
            _active_jobs.pop(run_id, None)

    thread = threading.Thread(target=_work, name=f"train-{run_id}", daemon=True)
    _active_jobs[run_id] = thread
    thread.start()
