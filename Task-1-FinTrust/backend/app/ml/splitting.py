"""Train/validation/test splitting with leakage safeguards."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(
    df: pd.DataFrame,
    target_col: str = "target",
    test_size: float = 0.20,
    val_size: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Stratified train/val/test split. Test set stays untouched until final eval.

    val_size is the fraction of the *remaining* data after removing test.
    Returns (train, val, test, split_info).
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")
    y = df[target_col]
    if y.nunique() < 2:
        raise ValueError("Target must contain both classes (0 and 1).")
    min_class = int(y.value_counts().min())
    if min_class < 3:
        raise ValueError(
            f"Minority class has only {min_class} examples; cannot form stratified splits."
        )
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=y
    )
    train, val = train_test_split(
        train_val, test_size=val_size, random_state=seed, stratify=train_val[target_col]
    )
    info = {
        "strategy": "stratified_random",
        "seed": seed,
        "train": _summarise(train, target_col),
        "validation": _summarise(val, target_col),
        "test": _summarise(test, target_col),
    }
    return train, val, test, info


def _summarise(df: pd.DataFrame, target_col: str) -> dict:
    y = df[target_col]
    return {
        "rows": int(len(df)),
        "default_rate": float((y == 1).mean()) if len(y) else 0.0,
        "positive_count": int((y == 1).sum()),
        "negative_count": int((y == 0).sum()),
    }


def compute_class_weights(y_train: pd.Series) -> dict[int, float]:
    """Balanced class weights from TRAINING data only."""
    counts = y_train.value_counts()
    n = len(y_train)
    k = len(counts)
    return {int(cls): float(n / (k * cnt)) for cls, cnt in counts.items()}


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """XGBoost scale_pos_weight = n_negative / n_positive (training only)."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    if n_pos == 0:
        raise ValueError("No positive examples in training data.")
    return float(n_neg / n_pos)
