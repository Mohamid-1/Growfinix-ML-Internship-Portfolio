"""Reproducible data-profiling module (privacy-safe summaries only)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def profile_dataframe(df: pd.DataFrame, target_col: str = "target") -> dict:
    """Profile a canonical dataframe. Returns JSON-serialisable dict.

    Never returns raw borrower rows — only aggregate summaries.
    """
    n_rows, n_cols = df.shape
    profile: dict = {
        "row_count": int(n_rows),
        "column_count": int(n_cols),
        "columns": [
            {
                "name": str(c),
                "dtype": str(df[c].dtype),
                "missing_count": int(df[c].isna().sum()),
                "missing_fraction": float(df[c].isna().mean()),
                "unique_count": int(df[c].nunique(dropna=True)),
            }
            for c in df.columns
        ],
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summaries": {},
        "target_distribution": None,
        "correlations_with_target": {},
        "warnings": [],
    }
    numeric = df.select_dtypes(include=[np.number])
    for c in numeric.columns:
        s = numeric[c].dropna()
        if len(s) == 0:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        n_outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        profile["numeric_summaries"][str(c)] = {
            "mean": float(s.mean()), "std": float(s.std()) if len(s) > 1 else 0.0,
            "min": float(s.min()), "p25": q1, "median": float(s.median()),
            "p75": q3, "max": float(s.max()),
            "skew": float(s.skew()) if len(s) > 2 else 0.0,
            "outlier_count_iqr": n_outliers,
        }
    if target_col in df.columns:
        t = pd.to_numeric(df[target_col], errors="coerce").dropna()
        if len(t):
            n_pos = int((t == 1).sum())
            n_neg = int((t == 0).sum())
            profile["target_distribution"] = {
                "positive_count": n_pos, "negative_count": n_neg,
                "default_rate": float(n_pos / len(t)) if len(t) else 0.0,
                "imbalance_ratio_neg_to_pos": float(n_neg / n_pos) if n_pos else None,
            }
            for c in numeric.columns:
                if c == target_col:
                    continue
                corr = numeric[c].corr(t.reindex(numeric.index)) if len(t) > 2 else np.nan
                if pd.notna(corr):
                    profile["correlations_with_target"][str(c)] = float(corr)
    # Warnings
    for col_info in profile["columns"]:
        if col_info["missing_fraction"] > 0.5:
            profile["warnings"].append(
                f"Column '{col_info['name']}' is {col_info['missing_fraction']:.0%} missing."
            )
        if col_info["unique_count"] > 0.9 * n_rows and n_rows > 50:
            profile["warnings"].append(
                f"Column '{col_info['name']}' has near-unique values (possible identifier); "
                "excluded from predictors."
            )
    return profile
