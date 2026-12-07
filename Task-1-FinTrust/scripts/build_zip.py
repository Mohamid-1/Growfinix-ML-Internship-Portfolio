#!/usr/bin/env python3
"""Build the submission ZIP for FinTrust.

Excludes everything that must not ship: virtualenvs, node_modules, caches, .git,
.env files, and third-party datasets (the UCI workbook is redistributed by UCI,
so we do not re-bundle it — the downloader fetches it instead).

Usage:
    python scripts/build_zip.py
"""
from __future__ import annotations

import sys
import pathlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "FinTrust_Growfinix_Task1_Mohamid_Kasmani.zip"
OUT = ROOT.parent / NAME

EXCLUDE_DIRS = {
    "node_modules", ".venv", "venv", "__pycache__", ".git", ".pytest_cache",
    ".mypy_cache", "dist", "build", ".vite", ".next", "coverage", "htmlcov",
    ".ipynb_checkpoints",
}
EXCLUDE_FILE_SUFFIXES = {".pyc", ".pyo", ".tsbuildinfo", ".log"}
EXCLUDE_FILE_NAMES = {".DS_Store", "Thumbs.db", ".env", ".env.local"}
# Templates are documentation and must ship; real env files must not.
SHIP_TEMPLATES = {".env.example"}

# Third-party data we must not redistribute, plus row-level derivatives of it.
# The UCI licence is UCI's to grant; FinTrust ships the *code* that fetches and
# parses the workbook, never the data itself or a row-level copy of it.
EXCLUDE_RELATIVE_PATHS = {
    "data/historical/uci_credit_default.xls",
    "artifacts/logs/dataset_1214cdfec8.csv",  # canonical frame derived from UCI rows
}
# Any remaining UCI-derived canonical frame is matched by dataset id prefix below.
UCI_DATASET_ID = "1214cdfec8"


def _excluded(rel: Path) -> bool:
    parts = set(rel.parts)
    if parts & EXCLUDE_DIRS:
        return True
    if rel.as_posix() in EXCLUDE_RELATIVE_PATHS:
        return True
    # row-level copies of the third-party dataset under any path
    if UCI_DATASET_ID in rel.name:
        return True
    if rel.name in SHIP_TEMPLATES:
        return False
    if rel.name in EXCLUDE_FILE_NAMES:
        return True
    if rel.suffix.lower() in EXCLUDE_FILE_SUFFIXES:
        return True
    if rel.name.startswith(".env") and rel.name not in SHIP_TEMPLATES:
        return True
    return False


#: The two runs this project documents. The shipped metadata DB must contain
#: exactly these and nothing else, or the delivered artifacts would not match
#: the numbers in README / TEST_REPORT / MODEL_CARD.
DOCUMENTED_RUNS = {"6f3679cd4b78", "c50f4932f789"}

#: Datasets whose canonical frame is intentionally absent from the archive.
#: Their records stay (so the trained models remain usable) but the app must
#: report them as not trainable rather than failing obscurely.
LICENCE_EXCLUDED_DATASETS = {"1214cdfec8"}


def _check_artifact_state() -> list[str]:
    """Warn if the packaged metadata DB disagrees with the documented runs."""
    import sqlite3

    db = ROOT / "artifacts" / "fintrust.db"
    if not db.exists():
        return ["artifacts/fintrust.db is missing"]
    problems: list[str] = []
    with sqlite3.connect(db) as conn:
        runs = {r[0] for r in conn.execute("SELECT run_id FROM runs")}
        extra = runs - DOCUMENTED_RUNS
        missing = DOCUMENTED_RUNS - runs
        if extra:
            problems.append(f"undocumented runs present: {sorted(extra)}")
        if missing:
            problems.append(f"documented runs missing: {sorted(missing)}")
        preds = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        if preds:
            problems.append(f"{preds} QA prediction row(s) still stored")
        # The served model is the explicitly selected active run, falling back to
        # the most recent completion. Must match what the app would serve.
        selected = conn.execute(
            "SELECT value FROM settings WHERE key='active_run_id'"
        ).fetchone()
        active_id = None
        if selected:
            row = conn.execute(
                "SELECT run_id FROM runs WHERE run_id=? AND status='completed'",
                (selected[0],),
            ).fetchone()
            active_id = row[0] if row else None
        if active_id is None:
            row = conn.execute(
                "SELECT run_id FROM runs WHERE status='completed' "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            active_id = row[0] if row else None
        if active_id != "6f3679cd4b78":
            problems.append(
                f"active run is {active_id}, expected the historical run 6f3679cd4b78"
            )
        # Timestamp sanity: a run cannot start after it finished.
        for rid, created, updated in conn.execute(
            "SELECT run_id, created_at, updated_at FROM runs"
        ):
            if created and updated and created > updated:
                problems.append(
                    f"run {rid} has created_at > updated_at ({created} > {updated})"
                )
    # Licence-excluded datasets must remain registered but be reported absent.
    for did in LICENCE_EXCLUDED_DATASETS:
        frame = ROOT / "artifacts" / "logs" / f"dataset_{did}.csv"
        if frame.exists():
            print(
                f"  NOTE: {frame.name} exists locally but is excluded from the "
                "archive for licensing; the shipped app will report it as absent."
            )
    return problems


def main() -> int:
    problems = _check_artifact_state()
    for p in problems:
        print(f"  STATE WARNING: {p}")

    if OUT.exists():
        OUT.unlink()

    files = sorted(p for p in ROOT.rglob("*") if p.is_file()
                   and not _excluded(p.relative_to(ROOT)))

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in files:
            rel = path.relative_to(ROOT)
            zf.write(path, Path(ROOT.name) / rel)

    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"{NAME}")
    print(f"  files : {len(files)}")
    print(f"  size  : {size_mb:.2f} MB")
    print(f"  path  : {OUT}")

    # Guard the exclusion rules so a regulated dataset cannot slip in silently.
    with zipfile.ZipFile(OUT) as zf:
        names = zf.namelist()
    forbidden = [n for n in names if "/node_modules/" in n or "/.git/" in n
                 or (pathlib.PurePosixPath(n).name.startswith(".env")
                     and not n.endswith(".env.example"))
                 or "uci_credit_default.xls" in n
                 or UCI_DATASET_ID in n]
    if forbidden:
        print("ERROR: forbidden entries in archive:", forbidden[:5])
        return 1

    if not any(n.endswith("/.env.example") for n in names):
        print("ERROR: .env.example template is missing from the archive")
        return 1
    print("  guard : no node_modules / .git / real .env / third-party or UCI-derived data")
    print("  guard : .env.example template present")
    if problems:
        print("  guard : ARTIFACT STATE MISMATCH (see warnings above)")
    else:
        print("  guard : packaged DB matches the two documented runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
