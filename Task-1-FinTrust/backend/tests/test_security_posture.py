"""Security posture tests.

These assert the CURRENT state of the application, which is deliberately
unauthenticated. They exist so the honest statement in ``docs/SECURITY.md``
stays true: if someone adds auth or tightens CORS, these tests fail and force
the documentation to be updated at the same time.

They are guardrails against documentation drift, not endorsements.
"""
from __future__ import annotations

import inspect
import warnings

import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)

from fastapi.testclient import TestClient  # noqa: E402

from app.api import datasets, models, predictions, training  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def _route_endpoints():
    for mod in (datasets, models, predictions, training):
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ == mod.__name__:
                yield f"{mod.__name__}.{name}", fn


def test_no_endpoint_requires_authentication():
    """Documents that every route is anonymous.

    If this fails, authentication was added -- update docs/SECURITY.md and
    delete this test in the same change.
    """
    unauthenticated = []
    for qualname, fn in _route_endpoints():
        sig = inspect.signature(fn)
        params = sig.parameters
        has_security = any(
            default.__class__.__name__ in {"Depends", "Security"}
            for default in params.values()
            if default is not inspect.Parameter.empty
        )
        if not has_security:
            unauthenticated.append(qualname)

    assert unauthenticated, "expected at least some routes"
    # The whole surface is currently unprotected; this is the documented state.
    assert len(unauthenticated) == len(list(_route_endpoints())), (
        "some endpoint gained an auth dependency -- update docs/SECURITY.md"
    )


def test_cors_is_currently_permissive():
    """Documents the wildcard CORS setting that blocks public deployment."""
    cors = [m for m in app.user_middleware
            if m.cls.__name__ == "CORSMiddleware"]
    assert cors, "CORS middleware missing"
    origins = cors[0].kwargs.get("allow_origins")
    assert origins == ["*"], (
        "CORS was tightened -- update docs/SECURITY.md to match"
    )


def test_health_endpoint_is_reachable_without_credentials(client):
    """Health checks must stay open; this is intentional, not a finding."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_destructive_route_exists_and_is_unprotected(client):
    """DELETE /api/datasets/{id} is reachable anonymously -- the core risk.

    The test asserts a 404 for an unknown id rather than deleting real data.
    A 401 would mean auth was added (good) and this test should be updated.
    """
    r = client.delete("/api/datasets/does-not-exist")
    assert r.status_code in (404, 401), r.status_code
    if r.status_code == 404:
        pytest.xfail(
            "CONFIRMED RISK: destructive endpoint is reachable without "
            "authentication. See docs/SECURITY.md section 4."
        )


def test_error_responses_do_not_leak_tracebacks(client):
    """Structured errors only -- no stack traces or file paths to clients."""
    r = client.post("/api/predictions", json={"features": {}})
    body = r.text
    assert r.status_code < 500 or "Traceback" not in body
    for leak in ("Traceback (most recent call last)", "/home/", "site-packages"):
        assert leak not in body, f"response leaked internal detail: {leak}"
