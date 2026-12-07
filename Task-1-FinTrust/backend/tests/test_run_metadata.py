"""Run metadata consistency tests.

Regression context: the historical run had ``created_at`` (15:14:40) later than
``updated_at`` (14:28:11) — logically impossible, because a run cannot start
after it finished. The cause was a manual timestamp edit used to force a
particular run to be treated as "latest", rather than an explicit
active-run selection.

These tests pin the invariants that make the metadata trustworthy.
"""
from __future__ import annotations

import datetime as dt
import uuid

import pytest

from app.services import store

FMT = "%Y-%m-%dT%H:%M:%SZ"


def _parse(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, FMT).replace(tzinfo=dt.timezone.utc)


def _make_run(run_id: str | None = None, dataset_id: str = "testds") -> str:
    run_id = run_id or uuid.uuid4().hex[:12]
    store.create_run(run_id, dataset_id, {"n_trials": 1, "seed": 42})
    return run_id


# --------------------------------------------------------------------------
# Store-level invariants
# --------------------------------------------------------------------------
def test_new_run_has_matching_timestamps():
    rid = _make_run()
    run = next(r for r in store.list_runs() if r["run_id"] == rid)
    assert run["created_at"] == run["updated_at"]
    assert _parse(run["created_at"]) <= _parse(run["updated_at"])


def test_created_at_never_exceeds_updated_at_after_update():
    rid = _make_run()
    store.update_run(rid, status="running")
    run = next(r for r in store.list_runs() if r["run_id"] == rid)
    assert _parse(run["created_at"]) <= _parse(run["updated_at"])


def test_timestamps_are_utc_iso8601_with_z():
    rid = _make_run()
    run = next(r for r in store.list_runs() if r["run_id"] == rid)
    for field in ("created_at", "updated_at"):
        value = run[field]
        assert value.endswith("Z"), f"{field} must be UTC with a Z suffix"
        _parse(value)  # raises if the format is wrong


def test_every_stored_run_is_internally_consistent():
    """The invariant that was violated in the shipped database."""
    offenders = []
    for run in store.list_runs():
        c, u = run.get("created_at"), run.get("updated_at")
        if not c or not u:
            offenders.append((run["run_id"], "missing timestamp"))
            continue
        if _parse(c) > _parse(u):
            offenders.append((run["run_id"], f"created_at {c} > updated_at {u}"))
    assert not offenders, f"runs with impossible timestamps: {offenders}"


# --------------------------------------------------------------------------
# Active-run selection is explicit, not recency-dependent
# --------------------------------------------------------------------------
def test_active_run_can_be_selected_explicitly():
    older = _make_run(dataset_id="ds_old")
    newer = _make_run(dataset_id="ds_new")
    # Give both a completed status and a manifest so they are eligible.
    store.update_run(older, status="completed", manifest={"run_id": older})
    store.update_run(newer, status="completed", manifest={"run_id": newer})

    store.set_active_run(older)
    active = store.latest_completed_run()
    assert active["run_id"] == older, "explicit selection must beat recency"


def test_active_run_falls_back_to_most_recent_when_unset_or_invalid():
    store.set_setting("active_run_id", "doesnotexist")
    rid = _make_run()
    store.update_run(rid, status="completed", manifest={"run_id": rid})
    active = store.latest_completed_run()
    assert active is not None
    # A dangling selection must not break resolution.
    assert active["run_id"] != "doesnotexist"


def test_selecting_incomplete_run_is_ignored():
    rid = _make_run()
    store.set_active_run(rid)  # still 'queued'
    assert rid
    active = store.latest_completed_run()
    if active:
        assert active["run_id"] != rid, "a queued run must never be served as active"


def test_same_second_runs_are_deterministic():
    """Two runs created in the same second must still resolve consistently."""
    a = _make_run()
    b = _make_run()
    store.update_run(a, status="completed", manifest={"run_id": a})
    store.update_run(b, status="completed", manifest={"run_id": b})
    store.set_active_run(a)
    first = store.latest_completed_run()["run_id"]
    store.set_active_run(b)
    second = store.latest_completed_run()["run_id"]
    assert (first, second) == (a, b)
