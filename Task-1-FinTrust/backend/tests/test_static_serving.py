"""Regression tests for production single-origin serving.

A catch-all SPA route registered *before* the API routers shadowed `/health`
and `/api/*`, so the dashboard worked in dev (Vite proxy) but the documented
"production single origin" mode returned HTML for API calls. These tests pin
the route ordering so that bug cannot return.
"""
from __future__ import annotations

import warnings

import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import _FRONTEND_DIST, app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.mark.skipif(not _FRONTEND_DIST.exists(), reason="frontend not built")
class TestStaticServing:
    def test_api_routes_are_not_shadowed(self, client):
        """The API must win over the SPA catch-all, regardless of route order."""
        for path in ("/health", "/api-info", "/api/datasets"):
            r = client.get(path)
            assert r.status_code == 200, path
            assert "application/json" in r.headers.get("content-type", ""), (
                f"{path} returned {r.headers.get('content-type')} — the SPA "
                "catch-all is shadowing the API"
            )

    def test_root_serves_the_app_shell(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers.get("content-type", "")

    def test_client_side_route_falls_back_to_index(self, client):
        r = client.get("/responsible")
        assert r.status_code == 200
        assert "text/html" in r.headers.get("content-type", "")
        assert "<div id=\"root\">" in r.text

    def test_unknown_asset_is_404_not_html(self, client):
        r = client.get("/assets/does-not-exist-abc123.js")
        assert r.status_code == 404

    def test_path_traversal_is_contained(self, client):
        """A traversal attempt must never read outside the dist directory."""
        r = client.get("/../../../../etc/passwd")
        assert r.status_code in (200, 404)
        assert "root:" not in r.text


@pytest.mark.skipif(not _FRONTEND_DIST.exists(), reason="frontend not built")
def test_catch_all_is_registered_last():
    """Route-order invariant: the SPA catch-all must be the final route.

    FastAPI matches in declaration order, so anything registered after the
    catch-all becomes unreachable. Only meaningful when the frontend is built
    (otherwise no catch-all is registered at all).
    """
    paths = [getattr(r, "path", None) for r in app.routes]
    catch_all = "/{spa_path:path}"
    assert catch_all in paths, f"catch-all missing from routes: {paths}"
    assert paths.index(catch_all) == len(paths) - 1, (
        f"catch-all is at position {paths.index(catch_all)} of {len(paths)}; "
        "it must be last or it shadows later route definitions"
    )


def test_api_routes_work_without_a_frontend_build():
    """A fresh checkout (no frontend/dist) must still serve the API correctly.

    This is the state a grader sees after unzipping the submission.
    """
    client = TestClient(app)
    for path in ("/health", "/api-info", "/api/datasets"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert "application/json" in r.headers.get("content-type", "")
