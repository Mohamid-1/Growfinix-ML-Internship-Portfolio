"""Privacy tests: sentinel personal information must never be returned or stored.

Every test injects unmistakable sentinel values (e.g. "SENTINEL-NAME-Jane-Doe")
through the public API and then asserts those strings appear nowhere in any
response body or in the metadata database.
"""
import io
import json
import sqlite3

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Sentinel personal information — deliberately unique so a substring search is
# conclusive. If any of these appear in a payload, privacy has failed.
# ---------------------------------------------------------------------------
SENTINELS = {
    "full_name": "SENTINEL-NAME-Jane-Q-Doe",
    "email": "sentinel.person@example-private-domain.test",
    "phone": "SENTINEL-PHONE-555-0100",
    "address": "SENTINEL-ADDRESS-42-Secret-Lane",
    "ssn": "SENTINEL-SSN-999-88-7777",
    "national_id": "SENTINEL-NATIONALID-AB1234567",
    "date_of_birth": "SENTINEL-DOB-1970-01-01",
}

SENTINEL_VALUES = list(SENTINELS.values())


def _sentinel_frame(n: int = 300, seed: int = 11) -> pd.DataFrame:
    """A valid credit dataframe carrying sentinel personal information."""
    from app.ml.data_ingestion import generate_synthetic_credit_data

    df = generate_synthetic_credit_data(n, seed=seed)
    k = len(df)
    df["customer_name"] = [f"{SENTINELS['full_name']}-{i}" for i in range(k)]
    df["email"] = [f"{SENTINELS['email']}" for _ in range(k)]
    df["phone"] = [f"{SENTINELS['phone']}" for _ in range(k)]
    df["address"] = [f"{SENTINELS['address']}" for _ in range(k)]
    df["ssn"] = [f"{SENTINELS['ssn']}" for _ in range(k)]
    df["national_id"] = [f"{SENTINELS['national_id']}" for _ in range(k)]
    df["date_of_birth"] = [f"{SENTINELS['date_of_birth']}" for _ in range(k)]
    return df


def _assert_no_sentinels(payload: object, where: str) -> None:
    text = json.dumps(payload, default=str)
    for value in SENTINEL_VALUES:
        assert value not in text, f"sentinel PII leaked in {where}: {value}"
    # column names themselves must not be echoed back as data-bearing fields
    for col in ("customer_name", "ssn", "national_id"):
        assert f'"{col}":' not in text or "excluded" in text, (
            f"identifier column '{col}' echoed without exclusion marker in {where}"
        )


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app

    return TestClient(app)


@pytest.fixture(scope="module")
def upload_with_pii(client):
    df = _sentinel_frame()
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    resp = client.post(
        "/api/datasets/upload",
        files={"file": ("pii_credit.csv", buf.getvalue().encode(), "text/csv")},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_upload_response_has_no_sentinel_values(client, upload_with_pii):
    _assert_no_sentinels(upload_with_pii, "POST /api/datasets/upload")


def test_upload_reports_sensitive_columns_by_name_only(client, upload_with_pii):
    report = upload_with_pii["validation"]
    assert set(report["excluded_pii_columns"]) >= {"customer_name", "ssn", "national_id"}
    assert upload_with_pii["n_sensitive_dropped"] >= 6


def test_dataset_detail_endpoint_has_no_sentinels(client, upload_with_pii):
    ds = client.get(f"/api/datasets/{upload_with_pii['dataset_id']}")
    assert ds.status_code == 200
    _assert_no_sentinels(ds.json(), "GET /api/datasets/{id}")


def test_preview_endpoint_returns_no_row_values(client, upload_with_pii):
    pv = client.get(f"/api/datasets/{upload_with_pii['dataset_id']}/preview")
    assert pv.status_code == 200
    body = pv.json()
    _assert_no_sentinels(body, "GET /api/datasets/{id}/preview")
    # every column entry must carry values=None; no row arrays anywhere
    for col in body["columns"]:
        assert col.get("values") is None, f"preview exposed values for {col['name']}"
        if col["type"] == "excluded":
            assert col["note"] and "hidden" in col["note"]
    assert "rows" not in body
    assert "sample_csv" not in body


def test_list_endpoint_has_no_sentinels(client, upload_with_pii):
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    _assert_no_sentinels(resp.json(), "GET /api/datasets")


def test_profile_endpoint_has_no_sentinels(client, upload_with_pii):
    resp = client.get(f"/api/datasets/{upload_with_pii['dataset_id']}/profile")
    assert resp.status_code == 200
    _assert_no_sentinels(resp.json(), "GET /api/datasets/{id}/profile")


def test_no_internal_paths_in_any_dataset_response(client, upload_with_pii):
    ds = upload_with_pii["dataset_id"]
    for path in (
        "/api/datasets",
        f"/api/datasets/{ds}",
        f"/api/datasets/{ds}/profile",
        f"/api/datasets/{ds}/preview",
        f"/api/datasets/{ds}/retention",
    ):
        text = json.dumps(client.get(path).json())
        assert "/home/" not in text, f"absolute path leaked via {path}"
        assert "/tmp/" not in text, f"tmp path leaked via {path}"
        assert '"path"' not in text, f"path key leaked via {path}"
        assert "sample_csv" not in text, f"sample_csv leaked via {path}"


def test_database_does_not_store_raw_rows(client, upload_with_pii):
    """The metadata DB must not contain sentinel values or a sample_csv column."""
    from app.services import store

    conn = sqlite3.connect(store.DB_PATH)
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(datasets)")]
        assert "sample_csv" not in cols, "sample_csv column still exists"
        rows = conn.execute("SELECT * FROM datasets").fetchall()
        blob = json.dumps([list(map(str, r)) for r in rows])
        for value in SENTINEL_VALUES:
            assert value not in blob, f"raw PII persisted in SQLite: {value}"
    finally:
        conn.close()


def test_retained_training_file_has_no_identifiers(client, upload_with_pii):
    """The canonical CSV kept for retraining must not contain identifiers."""
    import pathlib

    from app.core.config import settings, stored_or_absolute
    from app.services import store

    rec = store.get_dataset(upload_with_pii["dataset_id"])
    target = stored_or_absolute(rec["path"])
    assert target.exists()
    text = target.read_text()
    for value in SENTINEL_VALUES:
        assert value not in text, f"PII written to retained training file: {value}"
    header = text.splitlines()[0].split(",")
    for forbidden in ("customer_name", "email", "phone", "address", "ssn",
                      "national_id", "date_of_birth", "record_id"):
        assert forbidden not in header, f"'{forbidden}' retained in canonical frame"


def test_retention_endpoint_documents_behaviour(client, upload_with_pii):
    resp = client.get(f"/api/datasets/{upload_with_pii['dataset_id']}/retention")
    assert resp.status_code == 200
    body = resp.json()
    assert body["retained"], "retention policy must be documented"
    assert body["discarded_immediately"], "discarded data must be documented"
    assert body["sensitive_columns_dropped"] >= 6


def test_sentinel_columns_never_become_model_features():
    """Feature engineering must not see identifier columns at all."""
    from app.ml.feature_engineering import FinancialFeatureTransformer
    from app.ml.validation import to_canonical_frame, validate_dataframe

    df = _sentinel_frame(200)
    report = validate_dataframe(df)
    canon = to_canonical_frame(df, report.column_mapping)
    out = FinancialFeatureTransformer().fit_transform(canon.drop(columns=["target"]))
    for col in out.columns:
        assert "name" not in col and "ssn" not in col and "email" not in col


def test_error_messages_do_not_echo_pii(client):
    """A rejected upload must not echo the offending values back."""
    df = _sentinel_frame(60)
    df["target"] = df["target"].map({0: 0, 1: 7})  # invalid target -> 422
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    resp = client.post(
        "/api/datasets/upload",
        files={"file": ("bad.csv", buf.getvalue().encode(), "text/csv")},
    )
    assert resp.status_code == 422
    _assert_no_sentinels(resp.json(), "422 upload error")
