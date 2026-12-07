"""CSV schema validation and column mapping to canonical fields.

Maps arbitrary uploaded CSV columns to the canonical field names consumed by
feature_engineering.py. Detects missing/invalid targets, duplicate columns,
non-numeric values in numeric mappings, excessive missingness, and
ID/target leakage risks. Never silently drops large portions of data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Alias -> canonical field. Matching is case-insensitive on normalised names.
COLUMN_ALIASES: dict[str, str] = {
    # Target
    "default": "target", "default_payment": "target", "default.payment.next.month": "target",
    "default_payment_next_month": "target", "target": "target", "label": "target",
    "y": "target", "bad": "target", "is_default": "target", "defaulted": "target",
    # Record ID (never a predictor)
    "id": "record_id", "record_id": "record_id", "customer_id": "record_id",
    "borrower_id": "record_id", "account_id": "record_id", "row_id": "record_id",
    "index": "record_id", "unnamed: 0": "record_id",
    # Income / debt
    "income": "income", "annual_income": "income", "monthly_income": "income",
    "salary": "income", "gross_income": "income", "income_usd": "income",
    "monthly_debt": "monthly_debt", "total_debt": "monthly_debt",
    "debt_payments": "monthly_debt", "monthly_debt_payments": "monthly_debt",
    "total_monthly_debt": "monthly_debt", "debt_obligations": "monthly_debt",
    # Credit
    "credit_limit": "credit_limit", "limit_bal": "credit_limit",
    "total_credit_limit": "credit_limit", "available_credit": "credit_limit",
    "revolving_balance": "revolving_balance", "revolving_bal": "revolving_balance",
    "outstanding_balance": "revolving_balance", "current_balance": "revolving_balance",
    "balance": "revolving_balance",
    # Loan fields
    "loan_amount": "loan_amount", "loan_amt": "loan_amount", "principal": "loan_amount",
    "loan_term": "loan_term_months", "loan_term_months": "loan_term_months",
    "term_months": "loan_term_months", "duration_months": "loan_term_months",
    "interest_rate": "interest_rate", "apr": "interest_rate", "rate": "interest_rate",
    # UCI repayment status history (PAY_0 / PAY_2..PAY_6 -> delinq_0..delinq_6)
    "pay_0": "delinq_0", "pay_2": "delinq_1", "pay_3": "delinq_2",
    "pay_4": "delinq_3", "pay_5": "delinq_4", "pay_6": "delinq_5",
    "pay_amt_status_1": "delinq_6",
    # Delinquency / repayment-status history (most recent first)
    **{f"delinq_{i}": f"delinq_{i}" for i in range(0, 7)},
    **{f"delinq{i}": f"delinq_{i}" for i in range(0, 7)},
    **{f"pay_status_{i}": f"delinq_{i}" for i in range(0, 7)},
    **{f"repayment_status_{i}": f"delinq_{i}" for i in range(0, 7)},
    **{f"days_past_due_{i}": f"delinq_{i}" for i in range(0, 7)},
    # Bill / payment amounts (UCI BILL_AMT1..6, PAY_AMT1..6 and generic variants)
    **{f"bill_amt_{i}": f"bill_amt_{i}" for i in range(1, 7)},
    **{f"pay_amt_{i}": f"pay_amt_{i}" for i in range(1, 7)},
    **{f"bill_amt{i}": f"bill_amt_{i}" for i in range(1, 7)},
    **{f"pay_amt{i}": f"pay_amt_{i}" for i in range(1, 7)},
    **{f"bill_amount_{i}": f"bill_amt_{i}" for i in range(1, 7)},
    **{f"payment_amount_{i}": f"pay_amt_{i}" for i in range(1, 7)},
    **{f"bill_{i}": f"bill_amt_{i}" for i in range(1, 7)},
    **{f"payment_{i}": f"pay_amt_{i}" for i in range(1, 7)},
}

# Sensitive fields are detected centrally so the same policy governs ingestion,
# previews and persistence. See app/services/privacy.py.
from app.services.privacy import find_sensitive_columns, is_sensitive_column

# Retained for backwards compatibility with any external imports.
EXCLUDED_DEMOGRAPHIC = frozenset()  # detected dynamically via privacy module

# Canonical numeric fields that must parse as numeric.
CANONICAL_NUMERIC = [
    "income", "monthly_debt", "credit_limit", "revolving_balance",
    "loan_amount", "loan_term_months", "interest_rate",
    *[f"bill_amt_{i}" for i in range(1, 7)],
    *[f"pay_amt_{i}" for i in range(1, 7)],
    *[f"delinq_{i}" for i in range(0, 7)],
]


def _normalise(name: str) -> str:
    return re.sub(r"\s+", "_", str(name).strip().lower())


@dataclass
class ValidationReport:
    """Result of validating an uploaded dataframe."""
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    column_mapping: dict[str, str] = field(default_factory=dict)  # original -> canonical
    unmapped_columns: list[str] = field(default_factory=list)
    excluded_columns: list[str] = field(default_factory=list)
    excluded_pii_columns: list[str] = field(default_factory=list)
    excluded_demographic_columns: list[str] = field(default_factory=list)
    row_count: int = 0
    target_present: bool = False
    target_default_rate: float | None = None
    target_value_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "is_valid": self.is_valid, "errors": self.errors, "warnings": self.warnings,
            "column_mapping": self.column_mapping, "unmapped_columns": self.unmapped_columns,
            "excluded_columns": self.excluded_columns,
            "excluded_pii_columns": self.excluded_pii_columns,
            "excluded_demographic_columns": self.excluded_demographic_columns,
            "row_count": self.row_count,
            "target_present": self.target_present,
            "target_default_rate": self.target_default_rate,
            "target_value_counts": self.target_value_counts,
        }


def map_columns(df: pd.DataFrame) -> tuple[dict[str, str], list[str], list[str]]:
    """Return (mapping, unmapped, excluded) for a dataframe's columns.

    Columns matching personal-identifier or demographic patterns are excluded
    before alias resolution, so a column called ``name`` or ``email`` can never
    be mapped onto a model field even if an alias existed.
    """
    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    excluded: list[str] = []
    seen_canonical: dict[str, str] = {}
    for col in df.columns:
        norm = _normalise(col)
        if norm in EXCLUDED_DEMOGRAPHIC or is_sensitive_column(col):
            excluded.append(col)
            continue
        canonical = COLUMN_ALIASES.get(norm)
        if canonical is None:
            unmapped.append(col)
            continue
        if canonical in seen_canonical:
            # Duplicate mapping to same canonical field — keep first, warn.
            unmapped.append(col)
            continue
        seen_canonical[canonical] = col
        mapping[col] = canonical
    return mapping, unmapped, excluded


def validate_dataframe(df: pd.DataFrame, max_missing_fraction: float = 0.60) -> ValidationReport:
    """Validate a raw uploaded dataframe and produce a report."""
    report = ValidationReport(is_valid=True, row_count=len(df))
    if df.empty:
        report.is_valid = False
        report.errors.append("Uploaded file contains no data rows.")
        return report
    if len(df) < 50:
        report.warnings.append(
            f"Dataset is small ({len(df)} rows); train/validation/test splits may be unreliable."
        )
    # Duplicate columns
    if df.columns.duplicated().any():
        report.errors.append("Duplicate column names detected. Rename duplicates and re-upload.")
        report.is_valid = False
    mapping, unmapped, excluded = map_columns(df)
    report.column_mapping = mapping
    report.unmapped_columns = unmapped
    report.excluded_columns = excluded
    buckets = find_sensitive_columns(excluded)
    report.excluded_pii_columns = buckets["pii"]
    report.excluded_demographic_columns = buckets["demographic"]
    if buckets["pii"]:
        report.warnings.append(
            "Personal-identifier columns detected and discarded (never stored, never "
            f"used as predictors): {buckets['pii']}. Only column names are reported."
        )
    if buckets["demographic"]:
        report.warnings.append(
            "Demographic/protected columns detected and discarded (never used as "
            f"predictors): {buckets['demographic']}. See Responsible Lending policy."
        )
    if unmapped:
        report.warnings.append(
            f"Unmapped columns ignored for modelling: {unmapped}. "
            "Rename them to a recognised alias or extend the mapping."
        )
    canonical_cols = set(mapping.values())
    if "target" not in canonical_cols:
        report.is_valid = False
        report.errors.append(
            "No target/default column found. Supervised training requires a binary "
            "target column (recognised aliases: default, target, label, "
            "'default.payment.next.month', is_default). Data preview/validation only."
        )
        return report
    report.target_present = True
    # Build canonical frame for target checks
    canon = pd.DataFrame({mapping[c]: df[c] for c in mapping})
    target = pd.to_numeric(canon["target"], errors="coerce")
    if target.isna().all():
        report.is_valid = False
        report.errors.append("Target column contains no numeric values.")
        return report
    unique_vals = sorted(target.dropna().unique().tolist())
    if not set(unique_vals).issubset({0, 1, 0.0, 1.0}):
        report.is_valid = False
        report.errors.append(
            f"Target must be binary 0/1 (1 = default). Found values: {unique_vals[:10]}. "
            "Recode the target so 1 means default."
        )
        return report
    report.target_value_counts = {str(int(k)): int(v) for k, v in target.value_counts().items()}
    n_pos = int((target == 1).sum())
    report.target_default_rate = n_pos / len(target) if len(target) else None
    if n_pos == 0 or n_pos == len(target):
        report.is_valid = False
        report.errors.append("Target contains only one class; training is impossible.")
    if n_pos < 10:
        report.warnings.append(
            f"Only {n_pos} positive (default) examples; metrics will be unstable."
        )
    # Numeric parse checks + missingness
    for c in CANONICAL_NUMERIC:
        if c in canon.columns:
            parsed = pd.to_numeric(canon[c], errors="coerce")
            frac_missing = float(parsed.isna().mean())
            if frac_missing > max_missing_fraction:
                report.warnings.append(
                    f"Column '{c}' is {frac_missing:.0%} missing/non-numeric; "
                    "it will be imputed from training data or dropped if unusable."
                )
            elif frac_missing > 0:
                report.warnings.append(
                    f"Column '{c}' has {frac_missing:.0%} missing/non-numeric values "
                    "(will be imputed using training-fold statistics only)."
                )
    # Impossible values (warnings only — source values are never altered)
    if "income" in canon.columns:
        inc = pd.to_numeric(canon["income"], errors="coerce")
        if (inc < 0).any():
            report.warnings.append("Negative income values detected; flagged, not altered.")
    if "credit_limit" in canon.columns:
        cl = pd.to_numeric(canon["credit_limit"], errors="coerce")
        if (cl < 0).any():
            report.warnings.append("Negative credit-limit values detected; flagged, not altered.")
    # Duplicate rows
    n_dup = int(df.duplicated().sum())
    if n_dup:
        report.warnings.append(f"{n_dup} exact duplicate rows detected (kept; consider deduplication).")
    # ID leakage warning
    if "record_id" in canon.columns:
        rid = canon["record_id"]
        if rid.nunique() == len(rid) and len(rid) > 20:
            report.warnings.append(
                "Record ID looks like a unique identifier; it is excluded from predictors to prevent leakage."
            )
    return report


def to_canonical_frame(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Build a canonical-column dataframe from a raw dataframe + mapping.

    Only mapped canonical fields are carried forward; every unmapped, PII or
    demographic column is dropped. ``record_id`` is deliberately excluded: the
    model never needs it and retaining it would preserve an identifier across
    the training file boundary.
    """
    canon = pd.DataFrame(index=df.index)
    for orig, canonical in mapping.items():
        if canonical == "record_id" or is_sensitive_column(orig):
            continue
        canon[canonical] = df[orig]
    for c in CANONICAL_NUMERIC:
        if c in canon.columns:
            canon[c] = pd.to_numeric(canon[c], errors="coerce")
    if "target" in canon.columns:
        canon["target"] = pd.to_numeric(canon["target"], errors="coerce")
    return canon
