"""SQLite metadata store for datasets, runs, predictions (no raw PII rows)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import settings

DB_PATH = settings.artifacts_dir / "fintrust.db"
_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


#: Columns added after the first release. ``CREATE TABLE IF NOT EXISTS`` never
#: alters an existing table, so pre-existing databases are migrated in place.
_MIGRATIONS: dict[str, dict[str, str]] = {
    "datasets": {
        "preview_json": "TEXT", "path": "TEXT",
        "n_sensitive_dropped": "INTEGER", "provenance_json": "TEXT",
    },
}


def _migrate(conn: sqlite3.Connection) -> None:
    """Add any missing columns and drop the legacy raw-sample column if present."""
    for table, cols in _MIGRATIONS.items():
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if not existing:
            continue  # table will be created by the script above
        for name, decl in cols.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
        # Privacy migration: raw uploaded rows must not persist. The old column is
        # dropped (SQLite >= 3.35 supports DROP COLUMN) and its values are gone.
        if table == "datasets" and "sample_csv" in existing:
            try:
                conn.execute("ALTER TABLE datasets DROP COLUMN sample_csv")
            except sqlite3.OperationalError:  # pragma: no cover - ancient sqlite
                conn.execute("UPDATE datasets SET sample_csv = NULL")


def init_db() -> None:
    with _lock, _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                dataset_id TEXT PRIMARY KEY,
                name TEXT, source TEXT, created_at TEXT,
                n_rows INTEGER, n_cols INTEGER,
                fingerprint TEXT, target_default_rate REAL,
                is_synthetic INTEGER, mapping_json TEXT, profile_json TEXT,
                preview_json TEXT, path TEXT, n_sensitive_dropped INTEGER,
                provenance_json TEXT
            );
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                dataset_id TEXT, status TEXT, created_at TEXT,
                updated_at TEXT, options_json TEXT,
                log_json TEXT, manifest_json TEXT, error TEXT
            );
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                run_id TEXT, created_at TEXT,
                probability REAL, risk_band TEXT, threshold REAL,
                payload_json TEXT
            );
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY, value TEXT
            );
            """
        )
        _migrate(conn)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ----------------------------- Datasets -----------------------------
def save_dataset(rec: dict[str, Any]) -> None:
    with _lock, _conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO datasets
               (dataset_id,name,source,created_at,n_rows,n_cols,fingerprint,
                target_default_rate,is_synthetic,mapping_json,profile_json,
                preview_json,path,n_sensitive_dropped,provenance_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rec["dataset_id"], rec["name"], rec.get("source", ""), _now(),
                rec.get("n_rows", 0), rec.get("n_cols", 0), rec.get("fingerprint", ""),
                rec.get("target_default_rate"), int(rec.get("is_synthetic", 0)),
                json.dumps(rec.get("column_mapping", {})),
                json.dumps(rec.get("profile", {})),
                json.dumps(rec.get("preview", {})),
                rec.get("path", ""),
                int(rec.get("n_sensitive_dropped", 0)),
                json.dumps(rec.get("provenance", {})),
            ),
        )


def get_dataset(dataset_id: str) -> dict | None:
    with _lock, _conn() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["column_mapping"] = json.loads(d.pop("mapping_json") or "{}")
    d["profile"] = json.loads(d.pop("profile_json") or "{}")
    d["preview"] = json.loads(d.pop("preview_json") or "{}")
    d["provenance"] = json.loads(d.pop("provenance_json", None) or "{}")
    d["is_synthetic"] = bool(d["is_synthetic"])
    return d


def purge_dataset(dataset_id: str) -> bool:
    """Delete a dataset record and any retained canonical file.

    Returns True when a retained file was removed from disk. Raw uploads were
    never stored, so there is nothing else to erase.
    """
    rec = get_dataset(dataset_id)
    if not rec:
        return False
    from app.core.config import stored_or_absolute

    file_removed = False
    rel = rec.get("path")
    if rel:
        try:
            target = stored_or_absolute(rel)
            if target.exists() and target.is_file():
                target.unlink()
                file_removed = True
        except Exception:  # noqa: BLE001 - never fail a purge on a path issue
            file_removed = False
    with _lock, _conn() as conn:
        conn.execute("DELETE FROM datasets WHERE dataset_id=?", (dataset_id,))
    return file_removed


def list_datasets() -> list[dict]:
    with _lock, _conn() as conn:
        rows = conn.execute(
            "SELECT dataset_id,name,source,created_at,n_rows,n_cols,is_synthetic,"
            "target_default_rate,fingerprint FROM datasets ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


# ------------------------------- Runs -------------------------------
def create_run(run_id: str, dataset_id: str, options: dict) -> None:
    with _lock, _conn() as conn:
        conn.execute(
            "INSERT INTO runs (run_id,dataset_id,status,created_at,updated_at,options_json,log_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (run_id, dataset_id, "queued", _now(), _now(), json.dumps(options), "[]"),
        )


def update_run(run_id: str, **fields: Any) -> None:
    sets, vals = [], []
    for key, value in fields.items():
        if key in {"options", "log", "manifest"}:
            key = {"options": "options_json", "log": "log_json", "manifest": "manifest_json"}[key]
            value = json.dumps(value, default=str)
        sets.append(f"{key}=?")
        vals.append(value)
    sets.append("updated_at=?")
    vals.extend([_now(), run_id])
    with _lock, _conn() as conn:
        conn.execute(f"UPDATE runs SET {', '.join(sets)} WHERE run_id=?", vals)


def append_run_log(run_id: str, message: str) -> None:
    with _lock, _conn() as conn:
        row = conn.execute("SELECT log_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        log = json.loads(row["log_json"]) if row and row["log_json"] else []
        log.append({"ts": _now(), "message": message})
        conn.execute("UPDATE runs SET log_json=?, updated_at=? WHERE run_id=?",
                     (json.dumps(log), _now(), run_id))


def get_run(run_id: str) -> dict | None:
    with _lock, _conn() as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["options"] = json.loads(d.pop("options_json") or "{}")
    d["log"] = json.loads(d.pop("log_json") or "[]")
    d["manifest"] = json.loads(d.pop("manifest_json") or "null")
    return d


def list_runs() -> list[dict]:
    with _lock, _conn() as conn:
        rows = conn.execute(
            "SELECT run_id,dataset_id,status,created_at,updated_at FROM runs ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


#: Setting key holding the explicitly selected active run.
ACTIVE_RUN_KEY = "active_run_id"


def set_active_run(run_id: str) -> None:
    """Explicitly select which completed run the app serves.

    Without this, "the active model" is whichever completed run has the most
    recent ``created_at``. That is fragile: two runs finishing in the same second
    are ambiguous, and a throwaway run silently displaces a curated one. An
    explicit selection makes the served model deterministic and auditable.
    """
    with _lock, _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
            (ACTIVE_RUN_KEY, run_id),
        )


def latest_completed_run() -> dict | None:
    """Return the active completed run: explicit selection, else most recent."""
    with _lock, _conn() as conn:
        selected = conn.execute(
            "SELECT value FROM settings WHERE key=?", (ACTIVE_RUN_KEY,)
        ).fetchone()
        row = None
        if selected:
            # Honour the explicit choice only if it is still a completed run.
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id=? AND status='completed' LIMIT 1",
                (selected[0],),
            ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT * FROM runs WHERE status='completed' "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
    if not row:
        return None
    d = dict(row)
    d["options"] = json.loads(d.pop("options_json") or "{}")
    d["log"] = json.loads(d.pop("log_json") or "[]")
    d["manifest"] = json.loads(d.pop("manifest_json") or "null")
    return d


# --------------------------- Predictions ---------------------------
def save_prediction(pred: dict[str, Any]) -> None:
    with _lock, _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO predictions "
            "(prediction_id,run_id,created_at,probability,risk_band,threshold,payload_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (pred["prediction_id"], pred["run_id"], _now(), pred["probability"],
             pred["risk_band"], pred["threshold"], json.dumps(pred["payload"], default=str)),
        )


def get_prediction(prediction_id: str) -> dict | None:
    with _lock, _conn() as conn:
        row = conn.execute("SELECT * FROM predictions WHERE prediction_id=?", (prediction_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["payload"] = json.loads(d.pop("payload_json") or "{}")
    return d


# ----------------------------- Settings -----------------------------
def set_setting(key: str, value: Any) -> None:
    with _lock, _conn() as conn:
        conn.execute("INSERT OR REPLACE INTO settings (key,value) VALUES (?,?)",
                     (key, json.dumps(value)))


def get_setting(key: str, default: Any = None) -> Any:
    with _lock, _conn() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(row["value"]) if row else default


init_db()
