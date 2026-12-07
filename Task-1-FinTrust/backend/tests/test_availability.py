"""Dataset availability tests.

The shipped submission contains a historical dataset *record* whose canonical
training file is deliberately not redistributed. Training on it must fail with a
clear 409, never a silent attempt that dies inside the job.

Regression context: an over-broad packaging rule excluded the historical
canonical CSV while keeping the dataset row, so the dashboard offered a dataset
that could not be trained.
"""
from __future__ import annotations

import warnings

import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.services import store  # noqa: E402
from app.services.availability import dataset_availability  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def demo_dataset(client):
    """Create a demo dataset in the isolated test DB and return its record."""
    r = client.post("/api/datasets/demo", json={"n_rows": 300, "seed": 11})
    assert r.status_code == 201, r.text
    return r.json()


@pytest.fixture()
def restorable(client):
    """Yield a helper that can temporarily break a dataset's path, then restore."""
    created: list[tuple[str, dict]] = []

    def _break(dataset_id: str, bad_path: str) -> None:
        rec = store.get_dataset(dataset_id)
        created.append((dataset_id, rec))
        store.save_dataset({**rec, "path": bad_path})

    yield _break
    for dataset_id, rec in created:
        store.save_dataset(rec)


# --------------------------------------------------------------------------
# Unit level
# --------------------------------------------------------------------------
def test_available_dataset_reports_ok(demo_dataset):
    rec = store.get_dataset(demo_dataset["dataset_id"])
    a = dataset_availability(rec)
    assert a["available"] is True
    assert a["reason"] == "ok"
    assert a["can_train"] is True
    assert a["instructions"] == ""


def test_missing_record_is_unavailable():
    a = dataset_availability(None)
    assert a["available"] is False
    assert a["reason"] == "dataset_not_found"


def test_missing_canonical_file_is_detected(tmp_path):
    rec = {
        "dataset_id": "deadbeef00",
        "name": "Synthetic credit demo",
        "source": "synthetic_generator_v1",
        "path": str(tmp_path / "nope.csv"),
    }
    a = dataset_availability(rec)
    assert a["available"] is False
    assert a["can_train"] is False
    assert a["reason"] == "canonical_file_missing"
    assert a["instructions"], "must tell the user what to do"


def test_empty_file_is_not_available(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    a = dataset_availability({
        "dataset_id": "x", "name": "n", "source": "s", "path": str(empty),
    })
    assert a["available"] is False
    assert a["reason"] == "empty_file"


def test_uci_record_gets_licensing_aware_instructions(tmp_path):
    """A missing UCI frame must explain the licensing reason, not just 're-upload'."""
    a = dataset_availability({
        "dataset_id": "1214cdfec8",
        "name": "Default of Credit Card Clients",
        "source": "workbook:uci_credit_default.xls",
        "path": str(tmp_path / "missing.csv"),
    })
    assert a["available"] is False
    text = a["instructions"].lower()
    assert "uci" in text
    assert "train_historical.py" in text or "archive.ics.uci.edu" in text
    assert "licence" in text or "license" in text


def test_instructions_never_leak_absolute_server_paths(tmp_path):
    """Clients see the portable path, not the sandbox filesystem layout."""
    a = dataset_availability({
        "dataset_id": "x", "name": "Synthetic credit demo", "source": "s",
        "path": str(tmp_path / "gone.csv"),
    })
    assert str(tmp_path) not in a["message"]
    assert str(tmp_path) not in a["instructions"]


# --------------------------------------------------------------------------
# API level
# --------------------------------------------------------------------------
def test_dataset_list_exposes_availability(client):
    r = client.get("/api/datasets")
    assert r.status_code == 200
    for d in r.json():
        assert "available_for_training" in d, "UI needs this to avoid offering unusable data"
        assert isinstance(d["available_for_training"], bool)


def test_availability_endpoint(client, demo_dataset):
    r = client.get(f"/api/datasets/{demo_dataset['dataset_id']}/availability")
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"available", "can_train", "reason", "message"}
    assert "/home/" not in r.text, "public response must not leak server paths"


def test_training_on_missing_dataset_returns_409(client, demo_dataset, restorable):
    """The shipped case: record present, canonical training file absent."""
    dataset_id = demo_dataset["dataset_id"]
    restorable(dataset_id, "logs/definitely_not_here.csv")

    r = client.post("/api/training/run",
                    json={"dataset_id": dataset_id, "options": {"n_trials": 1}})
    assert r.status_code == 409, r.text
    detail = r.json()["detail"]
    assert detail["error"] == "dataset_unavailable"
    assert detail["reason"] == "canonical_file_missing"
    assert detail["message"]
    assert detail["instructions"], "409 must carry actionable instructions"
    assert detail["note"], "must state that artifacts remain available"


def test_missing_dataset_is_flagged_in_list(client, demo_dataset, restorable):
    dataset_id = demo_dataset["dataset_id"]
    restorable(dataset_id, "logs/gone_missing.csv")
    rows = {d["dataset_id"]: d for d in client.get("/api/datasets").json()}
    assert rows[dataset_id]["available_for_training"] is False
    assert rows[dataset_id]["availability_reason"] == "canonical_file_missing"
    assert "availability_message" in rows[dataset_id]


def test_training_still_allowed_when_dataset_present(client, demo_dataset):
    """Guard against the gate being over-eager: a valid dataset must pass."""
    a = dataset_availability(store.get_dataset(demo_dataset["dataset_id"]))
    assert a["available"] is True


def test_training_on_unknown_dataset_returns_404(client):
    r = client.post("/api/training/run",
                    json={"dataset_id": "nosuchdataset", "options": {"n_trials": 1}})
    assert r.status_code == 404


def test_availability_endpoint_404_for_unknown_dataset(client):
    r = client.get("/api/datasets/nosuchdataset/availability")
    assert r.status_code == 404


# --------------------------------------------------------------------------
# Artifacts must remain usable when the source dataset is gone
# --------------------------------------------------------------------------
def test_models_endpoint_works_without_source_data(client, demo_dataset):
    """Model registry and metrics must not depend on the canonical CSV."""
    assert client.get("/api/models").status_code == 200


def test_shap_global_served_from_manifest_without_source_data(client):
    """Global SHAP is cached in the run manifest at training time.

    Regression: this endpoint used to re-read the canonical CSV purely to obtain
    column names, so it raised FileNotFoundError (HTTP 500) whenever the source
    dataset had been removed — exactly the shipped historical-dataset case.
    """
    import json
    from app.core.config import settings

    reports = sorted((settings.artifacts_dir / "reports").glob("*_manifest.json"))
    if not reports:
        pytest.skip("no run manifests in this workspace")
    manifest = json.loads(reports[0].read_text())
    rid = manifest["run_id"]
    r = client.get(f"/api/models/{rid}/shap/global")
    if r.status_code == 404:
        pytest.skip("model bundle not present for this run")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["features"], "expected cached SHAP feature ranking"
    assert body.get("source") == "manifest"


def test_sample_records_returns_409_not_500_when_data_missing(
        client, demo_dataset, restorable):
    """Sample records need real rows, so they must degrade with 409."""
    dataset_id = demo_dataset["dataset_id"]
    restorable(dataset_id, "logs/missing_samples.csv")
    r = client.get("/api/predictions/samples/test-records?limit=4")
    # Either the active model's dataset is the broken one (409) or a different
    # dataset is active (200) — never an unhandled 500.
    assert r.status_code in (200, 409), r.text
    if r.status_code == 409:
        detail = r.json()["detail"]
        # Either "no trained model" (plain string) or the structured dataset error.
        if isinstance(detail, dict):
            assert detail["error"] == "dataset_unavailable"
        else:
            assert "model" in detail.lower()
