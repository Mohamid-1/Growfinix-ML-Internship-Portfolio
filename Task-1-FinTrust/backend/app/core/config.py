"""Central configuration for FinTrust backend."""
from __future__ import annotations

import os
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "FinTrust"
    app_version: str = "1.0.0"
    debug: bool = False
    random_seed: int = 42
    # Paths resolved relative to backend/ directory
    backend_dir: Path = Path(__file__).resolve().parents[2]
    project_dir: Path = Path(__file__).resolve().parents[3]
    artifacts_dir: Path = project_dir / "artifacts"
    data_dir: Path = project_dir / "data"
    max_upload_mb: int = 25
    default_n_trials: int = 10
    default_test_size: float = 0.20
    default_val_size: float = 0.20  # fraction of remaining after test split

    model_config = {"env_prefix": "FINTRUST_"}


settings = Settings()

# Ensure artifact directories exist
for _d in [
    settings.artifacts_dir / "models",
    settings.artifacts_dir / "reports",
    settings.artifacts_dir / "plots",
    settings.artifacts_dir / "optuna",
    settings.artifacts_dir / "logs",
    settings.data_dir / "sample",
]:
    _d.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = settings.max_upload_mb * 1024 * 1024


def stored_or_absolute(path_str: str) -> Path:
    """Resolve a dataset path that may be stored as absolute or repo-relative.

    Paths are persisted relative to the artifacts directory so the project
    remains portable when moved or unzipped on another machine. Older records
    holding absolute paths are still honored if the file exists there.
    """
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate
    return settings.artifacts_dir / candidate


def to_stored_path(path: Path) -> str:
    """Convert an absolute path under artifacts into a portable relative string."""
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(settings.artifacts_dir.resolve()))
    except ValueError:
        return str(resolved)
