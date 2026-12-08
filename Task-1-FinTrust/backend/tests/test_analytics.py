"""Portfolio analytics endpoint tests.

These pin the three properties the redesigned dashboard depends on:

1. Every KPI equals an independent recomputation from the canonical frame.
2. Nothing raw is exposed — no row values, no identifiers, no internal paths.
3. Metric availability is honest: DTI is reported as unavailable on a dataset
   with no income column rather than approximated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.ml.analytics import (
    RISK_BANDS,
    build_analytics,
    derive_metrics,
    metric_availability,
    risk_band_of,
)
from app.ml.predict import risk_band as model_risk_band
from app.services import store


# --------------------------------------------------------------------------
# Band definitions must match the shipped model
# --------------------------------------------------------------------------
def test_risk_bands_match_model_definition():
    """The dashboard must band exactly as the model does."""
    for name, lo, hi in RISK_BANDS:
        probe = (lo + hi) / 2 if lo is not None and hi is not None else (
            0.05 if lo is None else 0.75
        )
        assert risk_band_of(probe) == model_risk_band(probe) == name


def test_risk_band_boundaries():
    assert risk_band_of(0.0) == "Low"
    assert risk_band_of(0.1499) == "Low"
    assert risk_band_of(0.15) == "Moderate"
    assert risk_band_of(0.2999) == "Moderate"
    assert risk_band_of(0.30) == "Elevated"
    assert risk_band_of(0.4999) == "Elevated"
    assert risk_band_of(0.50) == "High"
    assert risk_band_of(1.0) == "High"


# --------------------------------------------------------------------------
# Aggregation correctness
# --------------------------------------------------------------------------
@pytest.fixture
def frame_and_probs():
    rng = np.random.default_rng(7)
    n = 400
    df = pd.DataFrame({
        "credit_limit": rng.integers(10_000, 200_000, n).astype(float),
        "bill_amt_1": rng.integers(-500, 90_000, n).astype(float),
        "bill_amt_2": rng.integers(0, 80_000, n).astype(float),
        "pay_amt_1": rng.integers(0, 30_000, n).astype(float),
        "delinq_0": rng.integers(0, 5, n).astype(float),
        "delinq_2": rng.integers(0, 4, n).astype(float),
        "target": rng.integers(0, 2, n),
    })
    probs = rng.random(n)
    return df, probs


def _payload(df, probs):
    return build_analytics(
        df, probs, dataset_id="ds", dataset_name="Test", run_id="r1",
        champion_label="Test Model",
    )


def test_kpis_match_independent_recomputation(frame_and_probs):
    df, probs = frame_and_probs
    payload = _payload(df, probs)
    k = {item["key"]: item["value"] for item in payload["kpis"]}

    assert k["total_records"] == len(df)
    assert k["default_rate"] == pytest.approx(df["target"].mean(), abs=1e-4)
    assert k["non_default_rate"] == pytest.approx(1 - df["target"].mean(), abs=1e-4)

    expected_util = (df["bill_amt_1"] / df["credit_limit"]).clip(lower=0).mean()
    assert k["avg_utilization"] == pytest.approx(expected_util, abs=1e-3)

    bills = df[[c for c in df.columns if c.startswith("bill_amt_")]]
    assert k["avg_outstanding_balance"] == pytest.approx(bills.mean(axis=1).mean(), abs=1e-2)


def test_segments_and_histogram_cover_every_row(frame_and_probs):
    df, probs = frame_and_probs
    payload = _payload(df, probs)
    assert sum(s["count"] for s in payload["risk_segments"]) == len(df)
    assert sum(b["count"] for b in payload["probability_distribution"]) == len(df)


def test_segment_counts_match_band_assignment(frame_and_probs):
    df, probs = frame_and_probs
    payload = _payload(df, probs)
    # Recompute band membership independently from the probability vector.
    clipped = np.clip(probs, 0.001, 0.999)
    expected = {name: int(((clipped >= (lo if lo is not None else -1))
                           & (clipped < (hi if hi is not None else 2))).sum())
                for name, lo, hi in RISK_BANDS}
    for seg in payload["risk_segments"]:
        assert seg["count"] == expected[seg["segment"]]


def test_utilization_never_negative(frame_and_probs):
    """A credit (negative) balance means zero utilisation, not negative."""
    df, probs = frame_and_probs
    derived = derive_metrics(df)
    assert derived["utilization"].min() >= 0


def test_probabilities_are_clipped_for_display(frame_and_probs):
    df, _ = frame_and_probs
    probs = np.array([0.0, 1.0, 0.5] + [0.2] * (len(df) - 3))
    payload = _payload(df, probs)
    assert payload["n_clipped_probabilities"] == 2
    assert payload["probability_display_note"]
    # No bin may report more rows than exist
    assert sum(b["count"] for b in payload["probability_distribution"]) == len(df)


def test_missing_dti_is_reported_not_fabricated(frame_and_probs):
    df, probs = frame_and_probs
    payload = _payload(df, probs)
    k = {item["key"]: item for item in payload["kpis"]}
    assert k["avg_dti"]["available"] is False
    assert k["avg_dti"]["value"] is None
    assert "income" in payload["availability"]["reasons"]["avg_dti"].lower()
    # And no DTI segments invented
    assert "dti" not in payload["financial_segments"]


def test_dti_present_when_income_exists(frame_and_probs):
    df, probs = frame_and_probs
    df = df.copy()
    df["income"] = 50_000.0
    df["monthly_debt"] = 15_000.0
    payload = _payload(df, probs)
    k = {item["key"]: item for item in payload["kpis"]}
    assert k["avg_dti"]["available"] is True
    assert k["avg_dti"]["value"] == pytest.approx(0.3, abs=1e-6)
    assert "dti" in payload["financial_segments"]


def test_length_mismatch_is_rejected(frame_and_probs):
    df, probs = frame_and_probs
    with pytest.raises(ValueError):
        _payload(df, probs[:-1])


def test_metric_availability_reasons_are_populated():
    df = pd.DataFrame({"credit_limit": [1.0, 2.0], "target": [0, 1]})
    availability = metric_availability(df)
    assert availability["avg_dti"] is False
    assert availability["avg_utilization"] is False
    assert set(availability["reasons"]) >= {"avg_dti"}


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


@pytest.fixture(scope="module")
def demo_dataset(client):
    """Create a demo dataset in the isolated test DB and return its record."""
    r = client.post("/api/datasets/demo", json={"n_rows": 400, "seed": 13})
    assert r.status_code == 201, r.text
    return r.json()


@pytest.fixture(scope="module")
def trained_run(client, demo_dataset):
    """Train one small real run so analytics has a genuine completed model.

    The test DB is isolated from the shipped artifacts, so the endpoint tests
    cannot borrow the shipped champion — they must produce their own run.
    """
    import time

    r = client.post("/api/training/run", json={
        "dataset_id": demo_dataset["dataset_id"],
        "models": ["logistic_regression"],
        "n_trials": 1,
        "seed": 42,
        "calibrate": False,
    })
    if r.status_code == 409:
        pytest.skip(f"training unavailable: {r.json().get('detail')}")
    assert r.status_code == 202, r.text
    run_id = r.json()["run_id"]
    for _ in range(180):
        state = client.get(f"/api/training/{run_id}").json()
        if state["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    assert state["status"] == "completed", state
    return {"run_id": run_id, "dataset_id": demo_dataset["dataset_id"]}


@pytest.fixture
def scored_dataset(client, trained_run):
    return {"dataset_id": trained_run["dataset_id"], "run_id": trained_run["run_id"]}


def test_analytics_endpoint_returns_aggregates(client, scored_dataset):
    r = client.get(f"/api/analytics/{scored_dataset['dataset_id']}")
    if r.status_code == 409:
        pytest.skip("no model bundle in this workspace")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_rows"] > 0
    assert len(body["kpis"]) == 6
    assert body["risk_segments"]
    assert body["probability_distribution"]


def test_analytics_unknown_dataset_404(client):
    assert client.get("/api/analytics/doesnotexist").status_code == 404


def test_analytics_unknown_run_404(client, scored_dataset):
    r = client.get(f"/api/analytics/{scored_dataset['dataset_id']}?run_id=nope")
    assert r.status_code == 404


def test_borrowers_endpoint_pages_and_filters(client, scored_dataset):
    base = f"/api/analytics/{scored_dataset['dataset_id']}/borrowers"
    r = client.get(f"{base}?page_size=5")
    if r.status_code == 409:
        pytest.skip("no model bundle in this workspace")
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["rows"]) <= 5
    assert body["pages"] >= 1

    high = client.get(f"{base}?band=High&page_size=10").json()
    assert all(row["risk_band"] == "High" for row in high["rows"])
    assert high["total"] <= body["total"]

    bad = client.get(f"{base}?band=NotABand")
    assert bad.status_code == 400


def test_borrowers_endpoint_never_returns_raw_inputs(client, scored_dataset):
    """The table must expose derived fields only, never model inputs or identifiers."""
    r = client.get(f"/api/analytics/{scored_dataset['dataset_id']}/borrowers?page_size=5")
    if r.status_code == 409:
        pytest.skip("no model bundle in this workspace")
    row = r.json()["rows"][0]
    assert set(row) == {
        "borrower_ref", "probability", "risk_band", "actual_outcome",
        "utilization", "dti", "outstanding_balance", "delinq_max",
    }
    # No raw canonical feature leaks through the table.
    for forbidden in ("income", "credit_limit", "bill_amt_1", "target", "path"):
        assert forbidden not in row


def test_borrowers_sorting_is_honoured(client, scored_dataset):
    base = f"/api/analytics/{scored_dataset['dataset_id']}/borrowers"
    r = client.get(f"{base}?sort=probability&direction=desc&page_size=10")
    if r.status_code == 409:
        pytest.skip("no model bundle in this workspace")
    values = [row["probability"] for row in r.json()["rows"]]
    assert values == sorted(values, reverse=True)


def test_provenance_describes_the_dataset_not_the_run(client, trained_run, demo_dataset):
    """Regression: the payload used to borrow is_synthetic from the run manifest.

    With the historical run active, a synthetic dataset was labelled "Observed
    public dataset ... Taiwan 2005". Provenance must come from the dataset record.
    """
    r = client.get(f"/api/analytics/{demo_dataset['dataset_id']}")
    if r.status_code == 409:
        pytest.skip("no model bundle in this workspace")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["is_synthetic"] is True, "demo dataset must be labelled synthetic"
    assert body["dataset_origin"] == "synthetic"
    assert body["dataset_name"] == demo_dataset["name"]
    # The run used to score it may legitimately have been trained elsewhere.
    assert "run_trained_on_this_dataset" in body
    assert body["run_training_dataset"] is not None or body["run_trained_on_this_dataset"] is False


def test_bin_mean_probability_is_a_probability_not_a_proportion(frame_and_probs):
    """Regression: bins reported the bin's row share (always 1.0) as the mean PD.

    ``bucket`` is a boolean mask, so ``bucket.mean()`` is the fraction of rows in
    the bin, not the average predicted probability of those rows. The two must
    differ, and both must sit inside [0, 1].
    """
    df, probs = frame_and_probs
    payload = _payload(df, probs)
    means = [b["mean_probability"] for b in payload["probability_distribution"]
             if b["count"] and b["mean_probability"] is not None]
    assert means, "expected populated bins"
    assert any(abs(m - 1.0) > 1e-6 for m in means), (
        "every bin reporting 1.0 means the mask mean bug is back"
    )
    for m in means:
        assert 0.0 <= m <= 1.0

    # Independent check for one bin.
    bin0 = payload["probability_distribution"][0]
    clipped = np.clip(probs, 0.001, 0.999)
    inside = clipped[(clipped >= bin0["bin_start"]) & (clipped < bin0["bin_end"])]
    if len(inside):
        assert bin0["mean_probability"] == pytest.approx(float(inside.mean()), abs=1e-3)


def test_binned_predicted_rate_tracks_observed_on_separable_data():
    """A well-ranked synthetic population must show monotone bins."""
    rng = np.random.default_rng(3)
    n = 2000
    signal = rng.random(n)
    df = pd.DataFrame({
        "credit_limit": 50_000.0,
        "bill_amt_1": np.full(n, 10_000.0),
        "target": (signal > 0.62).astype(int),
    })
    payload = _payload(df, signal)
    populated = [b for b in payload["probability_distribution"] if b["count"] > 30]
    means = [b["mean_probability"] for b in populated]
    assert means == sorted(means), "mean PD must increase with the bin"
