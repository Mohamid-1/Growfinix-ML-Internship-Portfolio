"""FastAPI application entrypoint."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.core.config import settings
from app.core.logging_config import get_logger
from app.services import registry
from app.api import analytics, datasets, models, predictions, training

logger = get_logger(__name__)

app = FastAPI(
    title="FinTrust — Credit Risk & Loan Default Prediction API",
    version=settings.app_version,
    description=(
        "Educational credit-risk decision-support API. Estimates default "
        "probabilities and explains them with SHAP. Not validated for real "
        "lending decisions or regulatory use."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets.router)
app.include_router(training.router)
app.include_router(models.router)
app.include_router(predictions.router)
app.include_router(analytics.router)


@app.get("/health", tags=["system"])
def health() -> dict:
    bundle, manifest = registry.get_active()
    return {
        "status": "ok",
        "model_ready": bundle is not None,
        "active_run_id": (manifest or {}).get("run_id"),
        "champion": (manifest or {}).get("champion"),
        "version": settings.app_version,
        "disclaimer": (
            "Educational prototype. Model outputs are decision-support signals, "
            "not credit decisions. Human review required."
        ),
    }


@app.get("/api-info", tags=["system"])
def api_info() -> dict:
    return {"name": "FinTrust API", "docs": "/docs", "health": "/health"}


# Serve the built dashboard from the same origin in production mode.
# This MUST be registered after every API router: FastAPI matches routes in
# declaration order, so the catch-all below would otherwise shadow /health and
# the whole /api surface. (In development the Vite dev server proxies /api here.)
_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    from fastapi.staticfiles import StaticFiles

    # Hashed JS/CSS bundles emitted by Vite.
    app.mount("/assets", StaticFiles(directory=_FRONTEND_DIST / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(_FRONTEND_DIST / "index.html")

    @app.get("/{spa_path:path}", include_in_schema=False)
    def serve_spa(spa_path: str) -> FileResponse:
        """SPA fallback so client-side routes survive a hard refresh.

        Real files (favicon, robots.txt) are served directly; everything else
        returns index.html so React Router can resolve the route.
        """
        root = _FRONTEND_DIST.resolve()
        candidate = (root / spa_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:  # path traversal attempt -> serve the app shell
            return FileResponse(root / "index.html")
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(root / "index.html")
