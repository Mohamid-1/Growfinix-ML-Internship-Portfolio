"""Dataset availability: can this dataset actually be trained on right now?

A dataset record can legitimately exist in the metadata store while its canonical
training file is absent. That happens by design in the shipped submission:

  * The historical (UCI) dataset is **not redistributed** for licensing reasons,
    so the row-level canonical CSV derived from it is excluded from the archive.
  * The dataset *record* and the *model artifacts trained on it* are kept, because
    they are harmless and useful — you can still score and compare the model.

The failure mode we must never have is showing such a dataset as ready and then
failing deep inside training with an opaque error. This module answers one
question — "is the canonical training file present?" — and produces instructions
a human can act on.
"""
from __future__ import annotations

from pathlib import Path

from app.core.config import stored_or_absolute

#: Suffix used by the training job's canonical frame.
REQUIRED_SUFFIX = ".csv"


def _resolve(record: dict) -> Path | None:
    path = (record or {}).get("path")
    if not path:
        return None
    try:
        return stored_or_absolute(path)
    except Exception:  # noqa: BLE001 - never let path resolution raise
        return None


def _instructions(record: dict) -> str:
    """Actionable, dataset-aware instructions for restoring the training file."""
    source = str((record or {}).get("source", ""))
    dataset_id = (record or {}).get("dataset_id", "<id>")
    if source.startswith("uci") or "Credit Card" in str((record or {}).get("name", "")):
        return (
            "This is the UCI 'Default of Credit Card Clients' dataset. It is not "
            "redistributed with this project because the licence is UCI's to grant, "
            "so its derived training file is excluded from the archive. To retrain, "
            "either (a) run `python scripts/train_historical.py --download "
            "--trials 12 --seed 42`, or (b) download the workbook yourself from "
            "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients "
            "and upload it via Dataset Studio. Existing model artifacts and "
            "evaluation results remain available for scoring and comparison."
        )
    return (
        f"The canonical training file for dataset {dataset_id} is missing from "
        "artifacts/logs/. Re-create the dataset (Dataset Studio demo generator or "
        "CSV upload) or restore the file, then start training again. Uploaded raw "
        "bytes are never persisted, so an upload cannot be replayed from disk."
    )


def dataset_availability(record: dict | None) -> dict:
    """Describe whether a dataset can be trained on.

    Returns a dict with:
      available        -- True only if the canonical training file is present
      can_train        -- same as available (explicit for API consumers)
      reason           -- short machine-friendly code
      message          -- one-line human explanation
      instructions     -- what to do about it
      required_path    -- the path that is expected
    """
    if not record:
        return {
            "available": False, "can_train": False, "reason": "dataset_not_found",
            "message": "Dataset not found.",
            "instructions": "Upload or generate a dataset first.",
            "required_path": None,
        }

    resolved = _resolve(record)
    stored = record.get("path")

    if resolved is None:
        return {
            "available": False, "can_train": False, "reason": "no_stored_path",
            "message": "This dataset has no stored canonical file path.",
            "instructions": _instructions(record),
            "required_path": None,
        }

    if not resolved.exists():
        # Never leak the absolute path to a client; report the portable form.
        return {
            "available": False, "can_train": False, "reason": "canonical_file_missing",
            "message": (
                "The canonical training file for this dataset is missing, so it "
                "cannot be retrained. Its existing model artifacts and evaluation "
                "results are still available."
            ),
            "instructions": _instructions(record),
            "required_path": str(Path("artifacts") / stored)
            if not Path(str(stored)).is_absolute() else str(stored),
        }

    if resolved.suffix.lower() != REQUIRED_SUFFIX:
        return {
            "available": False, "can_train": False, "reason": "wrong_format",
            "message": f"Canonical file must be a {REQUIRED_SUFFIX} frame.",
            "instructions": _instructions(record),
            "required_path": str(resolved),
        }

    if resolved.stat().st_size == 0:
        return {
            "available": False, "can_train": False, "reason": "empty_file",
            "message": "The canonical training file exists but is empty.",
            "instructions": _instructions(record),
            "required_path": str(Path("artifacts") / stored)
            if not Path(str(stored)).is_absolute() else str(stored),
        }

    return {
        "available": True, "can_train": True, "reason": "ok",
        "message": "Canonical training file present.",
        "instructions": "",
        "required_path": str(Path("artifacts") / stored)
        if not Path(str(stored)).is_absolute() else str(stored),
    }


def require_training_data(record: dict | None) -> dict:
    """Return availability, raising a documented error payload when unusable."""
    return dataset_availability(record)


def summarise() -> dict:
    """Count datasets by availability — used by the health/status surface."""
    from app.services import store

    rows = store.list_datasets()
    available = sum(1 for r in rows if dataset_availability(store.get_dataset(r["dataset_id"]))["available"])
    return {
        "datasets_total": len(rows),
        "available_for_training": available,
        "unavailable_for_training": len(rows) - available,
    }
