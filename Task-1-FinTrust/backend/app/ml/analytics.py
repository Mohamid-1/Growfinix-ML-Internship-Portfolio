"""Portfolio analytics: server-side aggregation of a scored dataset.

Design constraints this module exists to satisfy
------------------------------------------------
1. **No raw rows leave the backend.** The project's privacy posture
   (``app/services/privacy.py``) guarantees that individual borrower records are
   never returned by any endpoint. A portfolio dashboard could easily break that
   by shipping the frame to the browser, so every aggregation — KPIs, histogram
   bins, segment tables, distributions — is computed here and only summaries are
   serialised.
2. **Nothing is invented.** Each metric is either read from a column that exists
   in the canonical frame or is ``None`` with a stated reason. DTI needs an
   ``income`` column; the historical UCI frame has none, so DTI reports as
   unavailable there instead of being faked from a proxy.
3. **Definitions match the model.** Segments use the documented risk bands from
   ``app/ml/predict.risk_band`` (0.15 / 0.30 / 0.50) and the same
   ``_safe_divide`` semantics as ``compute_financial_features``, so the dashboard
   and the model describe the same population the same way.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.ml.feature_engineering import CANONICAL_NUMERIC

#: Risk-band cut points, mirroring ``app.ml.predict.risk_band``. Kept in one
#: place and asserted equal by a test so the dashboard cannot drift from the API.
RISK_BANDS: tuple[tuple[str, float | None, float | None], ...] = (
    ("Low", None, 0.15),
    ("Moderate", 0.15, 0.30),
    ("Elevated", 0.30, 0.50),
    ("High", 0.50, None),
)

#: Delinquency severity buckets (max days-past-due status across periods).
#: UCI encodes -2/-1/0 = no delinquency; 1..9 = months late.
DELINQ_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("No delinquency", -np.inf, 0.5),
    ("1 month late", 0.5, 1.5),
    ("2 months late", 1.5, 2.5),
    ("3+ months late", 2.5, np.inf),
)

#: Ordering used for quantile segments. Labels are interval-free because the
#: underlying currency is dataset-specific (NT dollars in the UCI frame, which
#: the project does not relabel as another currency).
QUANTILE_LABELS = ("Q1 (lowest)", "Q2", "Q3", "Q4 (highest)")


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = pd.to_numeric(denominator, errors="coerce")
    numer = pd.to_numeric(numerator, errors="coerce")
    out = numer / denom.where(denom != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def _num(value: Any) -> float | None:
    """JSON-safe float; NaN/inf become None so the payload is always valid JSON."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return f


def _round(value: float | None, digits: int = 4) -> float | None:
    v = _num(value)
    return None if v is None else round(v, digits)


def risk_band_of(probability: float) -> str:
    if probability < 0.15:
        return "Low"
    if probability < 0.30:
        return "Moderate"
    if probability < 0.50:
        return "Elevated"
    return "High"


# ---------------------------------------------------------------------------
# Derived columns
# ---------------------------------------------------------------------------
def derive_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the extra per-row metrics the dashboard needs.

    Only columns derivable from what is actually present are created; anything
    else is left absent so ``available_metrics`` can report it honestly.
    """
    out = pd.DataFrame(index=df.index)

    bill_cols = [c for c in (f"bill_amt_{i}" for i in range(1, 7)) if c in df.columns]
    pay_cols = [c for c in (f"pay_amt_{i}" for i in range(1, 7)) if c in df.columns]
    delinq_cols = [c for c in (f"delinq_{i}" for i in range(0, 7)) if c in df.columns]

    # Exposure: mean outstanding balance across available bill periods.
    if bill_cols:
        bills = df[bill_cols].apply(pd.to_numeric, errors="coerce")
        out["outstanding_balance"] = bills.mean(axis=1)
        out["bill_month_1"] = pd.to_numeric(df[bill_cols[0]], errors="coerce")
    # Repayment: mean payment across available periods.
    if pay_cols:
        pays = df[pay_cols].apply(pd.to_numeric, errors="coerce")
        out["avg_payment"] = pays.mean(axis=1)

    # Utilization: the model's own definition is revolving_balance / credit_limit.
    # When revolving_balance is absent (UCI), bill_amt_1 / credit_limit is a
    # debt-to-limit ratio for the latest statement. It is labelled differently in
    # the UI because it is NOT revolving utilization.
    if "credit_limit" in df.columns:
        limit = pd.to_numeric(df["credit_limit"], errors="coerce")
        if "revolving_balance" in df.columns:
            raw = _safe_divide(df["revolving_balance"], limit)
            out["utilization_basis"] = "revolving_balance / credit_limit"
        elif bill_cols:
            raw = _safe_divide(df[bill_cols[0]], limit)
            out["utilization_basis"] = f"{bill_cols[0]} / credit_limit (latest statement)"
        else:
            raw = None
        if raw is not None:
            # A negative statement balance is a credit balance, which is zero
            # utilisation of the limit rather than negative utilisation.
            out["utilization"] = raw.clip(lower=0)

    # DTI requires income. It is never proxied.
    if "income" in df.columns and "monthly_debt" in df.columns:
        out["dti"] = _safe_divide(df["monthly_debt"], df["income"])

    # Delinquency severity: worst status across the available periods.
    if delinq_cols:
        d = df[delinq_cols].apply(pd.to_numeric, errors="coerce")
        out["delinq_max"] = d.max(axis=1)
        out["delinq_any"] = (d >= 1).any(axis=1)

    return out


def metric_availability(df: pd.DataFrame) -> dict[str, Any]:
    """Report which metrics exist for this frame, and why the others do not."""
    derived = derive_metrics(df)
    have = set(derived.columns)
    notes: dict[str, str] = {}

    def flag(name: str, ok: bool, reason: str) -> bool:
        if not ok:
            notes[name] = reason
        return ok

    util_ok = flag(
        "avg_utilization", "utilization" in have,
        "No credit_limit column, or no balance column to divide by it.",
    )
    dti_ok = flag(
        "avg_dti", "dti" in have,
        "Requires income and monthly_debt columns. This dataset has neither "
        "(the UCI credit-card frame records no income), so DTI is not shown "
        "rather than approximated.",
    )
    bal_ok = flag(
        "avg_outstanding_balance", "outstanding_balance" in have,
        "No bill_amt_* / balance columns present.",
    )
    delinq_ok = flag(
        "delinq_max", "delinq_max" in have,
        "No delinq_* repayment-status columns present.",
    )
    return {
        "avg_utilization": util_ok,
        "avg_dti": dti_ok,
        "avg_outstanding_balance": bal_ok,
        "delinq": delinq_ok,
        "utilization_basis": (
            str(derived["utilization_basis"].iloc[0])
            if "utilization_basis" in have and len(derived) else None
        ),
        "reasons": notes,
    }


# ---------------------------------------------------------------------------
# Aggregation primitives
# ---------------------------------------------------------------------------
def _segment_table(
    frame: pd.DataFrame, key: str, label: str, order: list[str] | None = None
) -> list[dict[str, Any]]:
    """Actual vs predicted default rate per segment."""
    if key not in frame.columns:
        return []
    rows: list[dict[str, Any]] = []
    for name, group in frame.groupby(key, dropna=True, observed=True):
        n = int(len(group))
        if n == 0:
            continue
        actual = group["target"].mean() if "target" in group.columns else np.nan
        predicted = (group["probability"] >= 0.5).mean()
        rows.append({
            "segment": str(name),
            "count": n,
            "share": _round(n / len(frame), 4),
            "actual_default_rate": _round(actual),
            "predicted_default_rate": _round(predicted),
            "avg_probability": _round(group["probability"].mean()),
        })
    if order:
        pos = {name: i for i, name in enumerate(order)}
        rows.sort(key=lambda r: pos.get(r["segment"], len(order)))
    else:
        rows.sort(key=lambda r: r["actual_default_rate"] if r["actual_default_rate"] is not None else -1,
                  reverse=True)
    return rows


def _quantile_segments(
    frame: pd.DataFrame, source: str, label: str
) -> list[dict[str, Any]]:
    """Split a continuous metric into quartiles and report default rates."""
    if source not in frame.columns:
        return []
    series = pd.to_numeric(frame[source], errors="coerce")
    valid = series.notna()
    if valid.sum() < 20:
        return []
    try:
        buckets = pd.qcut(series[valid], 4, labels=list(QUANTILE_LABELS), duplicates="drop")
    except (ValueError, IndexError):
        return []
    work = frame.loc[valid].copy()
    work["__bucket"] = buckets
    rows = _segment_table(work, "__bucket", label, order=list(QUANTILE_LABELS))
    # Attach the actual numeric range of each bucket so the axis is readable.
    ranges = work.groupby("__bucket", observed=True)[source].agg(["min", "max"])
    for row in rows:
        try:
            lo = float(ranges.loc[row["segment"], "min"])
            hi = float(ranges.loc[row["segment"], "max"])
            row["range"] = [round(lo, 2), round(hi, 2)]
        except (KeyError, ValueError):
            row["range"] = None
    return rows


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def build_analytics(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    dataset_id: str,
    dataset_name: str,
    run_id: str,
    champion_label: str,
    threshold: float = 0.5,
    max_histogram_features: int = 3,
) -> dict[str, Any]:
    """Compute the full dashboard payload for one dataset + model run."""
    frame = df.reset_index(drop=True).copy()
    probs = np.asarray(probabilities, dtype=float)
    if len(probs) != len(frame):
        raise ValueError(
            f"probability vector length {len(probs)} != dataset rows {len(frame)}"
        )
    # Isotonic calibration legitimately returns exact 0.0 and 1.0 for some rows.
    # Displaying "100%" would overstate certainty, so clip exactly as the
    # prediction endpoint does (``app/api/predictions.py``) to keep the dashboard
    # and the scoring API describing the same numbers.
    n_saturated = int(((probs <= 0.0) | (probs >= 1.0)).sum())
    probs = np.clip(probs, 0.001, 0.999)
    frame["probability"] = probs
    frame["risk_band"] = [risk_band_of(float(p)) for p in probs]
    derived = derive_metrics(frame)
    for col in derived.columns:
        if col not in frame.columns:
            frame[col] = derived[col]

    has_target = "target" in frame.columns
    targets = pd.to_numeric(frame["target"], errors="coerce") if has_target else None
    availability = metric_availability(df)

    n_total = int(len(frame))
    n_default = int((targets == 1).sum()) if has_target else None
    n_repaid = int((targets == 0).sum()) if has_target else None
    actual_rate = (n_default / n_total) if (has_target and n_total and n_default is not None) else None

    predicted_count = int((probs >= threshold).sum())
    predicted_rate = predicted_count / n_total if n_total else None

    # ---- KPIs -------------------------------------------------------------
    kpis: list[dict[str, Any]] = [
        {
            "key": "total_records",
            "label": "Total borrowers",
            "value": n_total,
            "format": "int",
            "sub": f"{int(frame['risk_band'].eq('High').sum()):,} in the High band",
            "available": True,
        },
        {
            "key": "default_rate",
            "label": "Actual default rate",
            "value": actual_rate,
            "format": "pct",
            "sub": f"{n_default:,} of {n_total:,} records" if has_target else "Target column absent",
            "available": has_target,
        },
        {
            "key": "non_default_rate",
            "label": "Actual non-default rate",
            "value": (1 - actual_rate) if actual_rate is not None else None,
            "format": "pct",
            "sub": f"{n_repaid:,} of {n_total:,} records" if has_target else "Target column absent",
            "available": has_target,
        },
        {
            "key": "avg_dti",
            "label": "Average DTI",
            "value": _num(frame["dti"].mean()) if "dti" in frame.columns else None,
            "format": "pct",
            "sub": "monthly debt ÷ income" if "dti" in frame.columns else "Not in this dataset",
            "available": availability["avg_dti"],
        },
        {
            "key": "avg_utilization",
            "label": "Average utilization",
            "value": _num(frame["utilization"].mean()) if "utilization" in frame.columns else None,
            "format": "pct",
            "sub": availability["utilization_basis"] or "Not in this dataset",
            "available": availability["avg_utilization"],
        },
        {
            "key": "avg_outstanding_balance",
            "label": "Avg outstanding balance",
            "value": _num(frame["outstanding_balance"].mean())
            if "outstanding_balance" in frame.columns else None,
            "format": "currency",
            "currency_symbol": None,
            "sub": "mean of available statement balances · nominal, dataset currency"
            if "outstanding_balance" in frame.columns else "Not in this dataset",
            "available": availability["avg_outstanding_balance"],
        },
    ]

    # ---- Chart B: risk segments ------------------------------------------
    band_order = [b[0] for b in RISK_BANDS]
    risk_segments = _segment_table(frame, "risk_band", "Risk band", order=band_order)
    for row in risk_segments:
        row["threshold_low"], row["threshold_high"] = next(
            ((lo, hi) for name, lo, hi in RISK_BANDS if name == row["segment"]), (None, None)
        )
        # Bands are themselves cut on probability, so a predicted-default rate at a
        # fixed 0.50 threshold is 0 or 1 by construction. That column would be
        # tautological here; mean probability is the informative figure.
        row.pop("predicted_default_rate", None)

    # ---- Chart C: default distribution ------------------------------------
    default_split = None
    if has_target:
        default_split = [
            {"name": "Defaulted", "value": n_default, "share": _round(actual_rate)},
            {"name": "Repaid", "value": n_repaid,
             "share": _round(1 - actual_rate if actual_rate is not None else None)},
        ]

    # ---- Chart D: risk by financial segment ------------------------------
    financial_segments: dict[str, Any] = {}
    if availability["avg_dti"]:
        financial_segments["dti"] = _quantile_segments(frame, "dti", "DTI quartile")
    if availability["avg_utilization"]:
        financial_segments["utilization"] = _quantile_segments(
            frame, "utilization", "Utilization quartile")
    if "outstanding_balance" in frame.columns:
        financial_segments["balance"] = _quantile_segments(
            frame, "outstanding_balance", "Balance quartile")
    if "delinq_max" in frame.columns:
        work = frame.copy()
        edges = [b[1] for b in DELINQ_BUCKETS] + [np.inf]
        labels = [b[0] for b in DELINQ_BUCKETS]
        work["__delinq_bucket"] = pd.cut(
            pd.to_numeric(work["delinq_max"], errors="coerce"),
            bins=[-np.inf, 0.5, 1.5, 2.5, np.inf], labels=labels, right=False)
        financial_segments["delinquency"] = _segment_table(
            work,"__delinq_bucket", "Delinquency", order=labels)

    # ---- Chart F: probability distribution -------------------------------
    edges = np.linspace(0.0, 1.0, 11)
    hist, _ = np.histogram(probs, bins=edges)
    probability_distribution = []
    for i in range(len(hist)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        bucket = (probs >= lo) & (probs < hi if i < len(hist) - 1 else probs <= hi)
        entry: dict[str, Any] = {
            "bin_start": round(lo, 2),
            "bin_end": round(hi, 2),
            "label": f"{lo:.1f}–{hi:.1f}",
            "count": int(hist[i]),
            # NOTE: ``bucket`` is a boolean mask, so ``bucket.mean()`` would give the
            # *proportion* of rows in the bin (always 1.0), not the mean probability.
            # Index the probability vector itself.
            "mean_probability": _round(float(probs[bucket].mean())) if bucket.any() else None,
        }
        if has_target:
            t = targets.to_numpy()
            entry["actual_defaults"] = int(((t == 1) & bucket).sum())
            entry["actual_repaid"] = int(((t == 0) & bucket).sum())
        probability_distribution.append(entry)

    # ---- Chart H: delinquency & behaviour --------------------------------
    delinq_summary = None
    if "delinq_max" in frame.columns:
        d = pd.to_numeric(frame["delinq_max"], errors="coerce")
        delinq_summary = {
            "share_ever_late": _round(float((d >= 1).mean())),
            "share_30_plus": _round(float((d >= 2).mean())),
            "share_90_plus": _round(float((d >= 3).mean())),
            "mean_worst_status": _round(float(d.mean())),
            # Default rate for never-late vs ever-late — the useful contrast.
            "default_rate_never_late": _round(
                float(frame.loc[d < 1, "target"].mean())
                if has_target and (d < 1).any() else None),
            "default_rate_ever_late": _round(
                float(frame.loc[d >= 1, "target"].mean())
                if has_target and (d >= 1).any() else None),
        }

    # Payment coverage: how much of the latest statement was repaid.
    repayment = None
    if "bill_month_1" in frame.columns and "pay_amt_1" in frame.columns:
        b1 = pd.to_numeric(frame["bill_month_1"], errors="coerce")
        p1 = pd.to_numeric(frame["pay_amt_1"], errors="coerce")
        cover = _safe_divide(p1, b1.where(b1 > 0))
        valid = cover.notna()
        if valid.any():
            repayment = {
                "measurable_rows": int(valid.sum()),
                "share_full_or_over": _round(float((cover[valid] >= 1).mean())),
                "share_under_half": _round(float((cover[valid] < 0.5).mean())),
                "median_coverage": _round(float(cover[valid].median())),
            }

    # ---- Histograms for feature context ----------------------------------
    histograms: dict[str, Any] = {}
    for col in ("utilization", "outstanding_balance", "dti")[:max_histogram_features]:
        if col not in frame.columns:
            continue
        s = pd.to_numeric(frame[col], errors="coerce").dropna()
        if s.empty:
            continue
        try:
            counts, bin_edges = np.histogram(s, bins=12)
        except ValueError:
            continue
        histograms[col] = {
            "bin_edges": [round(float(e), 4) for e in bin_edges],
            "counts": [int(c) for c in counts],
        }

    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "run_id": run_id,
        "champion_label": champion_label,
        "threshold": threshold,
        "n_rows": n_total,
        "n_columns": int(len(df.columns)),
        "has_target": has_target,
        "kpis": kpis,
        "availability": availability,
        "default_split": default_split,
        "risk_segments": risk_segments,
        "financial_segments": financial_segments,
        "probability_distribution": probability_distribution,
        "predicted_default_count": predicted_count,
        "n_clipped_probabilities": n_saturated,
        "probability_display_note": (
            "Model probabilities are clipped to 0.1%–99.9% for display, matching the "
            "prediction API: an isotonic-calibrated score of exactly 0 or 1 would "
            "overstate certainty. Ranking and banding are unaffected."
        ),
        "predicted_default_rate": _round(predicted_rate),
        "delinquency": delinq_summary,
        "repayment": repayment,
        "histograms": histograms,
        "risk_bands": [
            {"name": name, "low": lo, "high": hi} for name, lo, hi in RISK_BANDS
        ],
        "notes": [
            "All figures are computed server-side from the canonical training frame "
            "scored by the selected run's champion model. No synthetic or placeholder "
            "values are used.",
            "Balances and limits are in the dataset's own currency (the UCI frame is in "
            "NT dollars). They are reported as nominal amounts, not converted.",
        ],
    }
