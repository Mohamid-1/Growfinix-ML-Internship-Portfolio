"""Privacy controls: sensitive-column detection, safe previews, path redaction.

Design goals
------------
1. No raw uploaded row is ever persisted to the metadata database.
2. Public API responses never carry personal identifiers, demographic values or
   internal filesystem paths.
3. Previews are aggregate-derived synthetic rows (schema-typed, value-free) so a
   reviewer can inspect column names and types without seeing any real value.
4. Everything here is pure and unit-testable, and is exercised by tests that
   inject sentinel personal information and assert it never leaves the API.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Sensitive column detection
# ---------------------------------------------------------------------------

#: Direct personal identifiers — never predictors, never persisted, never shown.
PII_PATTERNS: tuple[str, ...] = (
    r"^id$", r"record_id", r"customer_?id", r"borrower_?id", r"account_?id",
    r"applicant_?id", r"client_?id", r"user_?id", r"member_?id",
    r"name", r"full_?name", r"first_?name", r"last_?name", r"surname",
    r"email", r"e_?mail", r"phone", r"mobile", r"telephone", r"contact_?number",
    r"address", r"street", r"postcode", r"zip_?code", r"city",
    r"ssn", r"social_?security", r"national_?id", r"passport", r"aadhaar",
    r"pan_?number", r"tax_?id", r"driver_?licen[cs]e", r"iban", r"card_?number",
    r"cvv", r"date_?of_?birth", r"dob", r"birth_?date",
)

#: Demographic / protected attributes — excluded from predictors by policy.
DEMOGRAPHIC_PATTERNS: tuple[str, ...] = (
    r"^sex$", r"gender", r"^age$", r"education", r"marriage", r"marital",
    r"race", r"ethnicity", r"religion", r"caste", r"nationality",
    r"disab", r"sexual_?orientation", r"veteran",
)

_PII_RE = re.compile("|".join(PII_PATTERNS), re.IGNORECASE)
_DEMO_RE = re.compile("|".join(DEMOGRAPHIC_PATTERNS), re.IGNORECASE)

#: Columns that carry information needed for training/evaluation and are safe to
#: retain in canonical form.
MODEL_SAFE_FIELDS: frozenset[str] = frozenset()


def is_pii_column(name: str) -> bool:
    """True when a column name matches a direct-identifier pattern."""
    norm = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    return bool(_PII_RE.search(norm))


def is_demographic_column(name: str) -> bool:
    """True when a column name matches a protected/demographic pattern."""
    norm = re.sub(r"[\s\-]+", "_", str(name).strip().lower())
    return bool(_DEMO_RE.search(norm))


def is_sensitive_column(name: str) -> bool:
    return is_pii_column(name) or is_demographic_column(name)


def find_sensitive_columns(columns) -> dict[str, list[str]]:
    """Split columns into PII and demographic buckets (names only, values untouched)."""
    pii, demo = [], []
    for c in columns:
        if is_pii_column(c):
            pii.append(str(c))
        elif is_demographic_column(c):
            demo.append(str(c))
    return {"pii": pii, "demographic": demo}


# ---------------------------------------------------------------------------
# Safe preview generation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PreviewSpec:
    """How a preview column should be represented without exposing real values."""

    name: str
    dtype: str          # "numeric" | "categorical" | "excluded"
    reason: str | None = None


def preview_specs(df: pd.DataFrame, excluded: set[str] | None = None) -> list[PreviewSpec]:
    """Describe each column for a value-free preview.

    Excluded (PII / demographic) columns are reported by *name only* with the
    reason, and never contribute a value to the preview.
    """
    excluded = excluded or set()
    specs: list[PreviewSpec] = []
    for c in df.columns:
        if c in excluded or is_sensitive_column(c):
            reason = "personal identifier" if is_pii_column(c) else "sensitive demographic"
            specs.append(PreviewSpec(str(c), "excluded", reason))
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            specs.append(PreviewSpec(str(c), "numeric"))
        else:
            specs.append(PreviewSpec(str(c), "categorical"))
    return specs


def build_safe_preview(
    df: pd.DataFrame, excluded: set[str] | None = None, n_rows: int = 5
) -> dict:
    """Build a preview with **no real values**.

    Numeric columns show type and range metadata only; categorical columns show
    the number of distinct values. Excluded columns appear as name + reason with
    an explicit placeholder. This lets the UI render a schema table without any
    borrower data ever leaving the backend.
    """
    excluded = excluded or set()
    columns = []
    for spec in preview_specs(df, excluded):
        entry: dict = {"name": spec.name, "type": spec.dtype}
        if spec.dtype == "excluded":
            entry.update({
                "values": None,
                "note": f"hidden — {spec.reason} (not used for modelling)",
            })
        elif spec.dtype == "numeric":
            s = pd.to_numeric(df[spec.name], errors="coerce")
            entry.update({
                "values": None,
                "note": "aggregate only",
                "min": None if s.dropna().empty else float(s.min()),
                "max": None if s.dropna().empty else float(s.max()),
                "distinct": int(s.nunique(dropna=True)),
            })
        else:
            entry.update({
                "values": None,
                "note": "aggregate only",
                "distinct": int(df[spec.name].nunique(dropna=True)),
            })
        columns.append(entry)
    return {
        "n_rows_requested": n_rows,
        "value_policy": (
            "No row-level values are returned. Personal identifiers and demographic "
            "attributes are listed by name only."
        ),
        "columns": columns,
    }


# ---------------------------------------------------------------------------
# Path redaction
# ---------------------------------------------------------------------------

_INTERNAL_PATH_RE = re.compile(r"(/(?:home|tmp|app|root|var|mnt|Users)[^\s\"',;]*)")
_WINDOWS_PATH_RE = re.compile(r"([A-Za-z]:\\[^\s\"',;]+)")


def redact_paths(value):
    """Strip internal filesystem paths from any nested structure.

    Applied to every public API payload so stored absolute paths can never leak
    through a manifest or error message.
    """
    if isinstance(value, str):
        if _INTERNAL_PATH_RE.search(value) or _WINDOWS_PATH_RE.search(value):
            return _INTERNAL_PATH_RE.sub("<path>", _WINDOWS_PATH_RE.sub("<path>", value))
        return value
    if isinstance(value, dict):
        return {k: redact_paths(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_paths(v) for v in value]
    return value


#: Keys that must never appear in a public payload regardless of value.
FORBIDDEN_PUBLIC_KEYS: frozenset[str] = frozenset(
    {"sample_csv", "path", "file_path", "internal_path", "absolute_path", "trace"}
)


def scrub_public_payload(obj):
    """Recursively remove forbidden keys and redact paths in a public response."""
    if isinstance(obj, dict):
        return {
            k: scrub_public_payload(v)
            for k, v in obj.items()
            if k not in FORBIDDEN_PUBLIC_KEYS
        }
    if isinstance(obj, (list, tuple)):
        return [scrub_public_payload(v) for v in obj]
    return redact_paths(obj)


# ---------------------------------------------------------------------------
# Retention bookkeeping
# ---------------------------------------------------------------------------

RETAINED_ARTIFACTS: dict[str, str] = {
    "artifacts/logs/dataset_<id>.csv": (
        "Canonical numeric model frame (mapped, PII/demographic columns removed). "
        "Required to retrain; deleted when the dataset is purged."
    ),
    "artifacts/models/<run>_<model>.joblib": (
        "Fitted pipeline bundle. Contains a 100-200 row SHAP background sample "
        "held as a preprocessed numeric matrix of engineered features only: no "
        "identifiers, no demographic columns and no raw source values. It is "
        "sampled from the canonical frame and is deleted along with it."
    ),
    "artifacts/reports/<run>_manifest.json": (
        "Run metrics, splits, parameters, dataset fingerprint. No borrower rows."
    ),
    "artifacts/plots/<run>/*.png": "Aggregate charts. No row-level data.",
    "artifacts/fintrust.db": (
        "Metadata only: dataset profile aggregates, run status/logs, prediction "
        "probabilities. Raw rows are never stored here."
    ),
}

DISCARDED_IMMEDIATELY: tuple[str, ...] = (
    "Raw uploaded bytes (parsed in memory, never written to disk)",
    "Original column names carrying PII (not persisted — only canonical mappings)",
    "Row-level previews or sample extracts",
    "Uploaded file path on the client machine",
)
