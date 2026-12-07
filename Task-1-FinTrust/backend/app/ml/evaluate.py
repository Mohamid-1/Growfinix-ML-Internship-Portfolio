"""Model evaluation: metrics, curves, threshold & cost analysis, calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve,
)


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Full metric suite from actual predictions. Safe for single-class input."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    metrics: dict = {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": float(average_precision_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else None,
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "specificity": float(specificity),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "brier_score": float(brier_score_loss(y_true, y_proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "support": {"positive": int((y_true == 1).sum()), "negative": int((y_true == 0).sum())},
    }
    try:
        metrics["classification_report"] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
    except Exception:
        metrics["classification_report"] = {}
    return metrics


def roc_curve_points(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    fpr, tpr, thr = roc_curve(y_true, y_proba)
    return {"fpr": [float(x) for x in fpr], "tpr": [float(x) for x in tpr],
            "thresholds": [float(x) for x in thr]}


def pr_curve_points(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    precision, recall, thr = precision_recall_curve(y_true, y_proba)
    return {"precision": [float(x) for x in precision], "recall": [float(x) for x in recall],
            "thresholds": [float(x) for x in thr]}


def threshold_analysis(
    y_true: np.ndarray, y_proba: np.ndarray,
    cost_fp: float = 1.0, cost_fn: float = 5.0, n_points: int = 41,
) -> dict:
    """Sweep thresholds; report precision/recall/FP/FN and illustrative cost.

    Cost weights are ILLUSTRATIVE assumptions for exploration — not lender policy.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    thresholds = np.linspace(0.05, 0.95, n_points)
    rows = []
    best = None
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        cost = float(cost_fp * fp + cost_fn * fn)
        row = {"threshold": float(t), "precision": float(precision), "recall": float(recall),
               "fp": int(fp), "fn": int(fn), "tp": int(tp), "tn": int(tn), "cost": cost}
        rows.append(row)
        if best is None or cost < best["cost"]:
            best = row
    return {
        "cost_fp": float(cost_fp), "cost_fn": float(cost_fn),
        "note": "Illustrative cost weights only — not a lender policy or approved threshold.",
        "points": rows, "best_threshold_by_cost": best,
    }


def calibration_bins(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> dict:
    """Reliability-diagram data: mean predicted vs observed rate per bin."""
    y_true = np.asarray(y_true, dtype=float)
    y_proba = np.asarray(y_proba, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_proba, bins[1:-1]), 0, n_bins - 1)
    out = {"bins": []}
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        out["bins"].append({
            "bin": b, "count": int(mask.sum()),
            "mean_predicted": float(y_proba[mask].mean()),
            "observed_rate": float(y_true[mask].mean()),
        })
    return out


def probability_distribution(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 20) -> dict:
    """Histogram of predicted probabilities split by actual class."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    bins = np.linspace(0, 1, n_bins + 1)
    pos, _ = np.histogram(y_proba[y_true == 1], bins=bins)
    neg, _ = np.histogram(y_proba[y_true == 0], bins=bins)
    return {
        "bin_edges": [float(x) for x in bins],
        "positive_counts": [int(x) for x in pos],
        "negative_counts": [int(x) for x in neg],
    }
