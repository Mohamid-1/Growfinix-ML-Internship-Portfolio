"""Optuna hyperparameter optimization (training data only, CV-based).

Objective: average precision (PR-AUC) — defensible under class imbalance,
unlike raw accuracy. The validation/test sets never enter optimization.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from app.ml.preprocessing import build_preprocessor
from app.ml.splitting import compute_scale_pos_weight

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _make_estimator(model_name: str, params: dict[str, Any], y_train: pd.Series):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier

    if model_name == "logistic_regression":
        return LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=42, **params
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced_subsample", random_state=42, n_jobs=-1, **params
        )
    if model_name == "xgboost":
        return XGBClassifier(
            scale_pos_weight=compute_scale_pos_weight(y_train),
            random_state=42, n_jobs=-1, eval_metric="logloss", tree_method="hist", **params,
        )
    raise ValueError(f"Unknown model: {model_name}")


def _suggest_params(trial: optuna.Trial, model_name: str) -> dict[str, Any]:
    if model_name == "logistic_regression":
        return {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l2"]),
            "solver": trial.suggest_categorical("solver", ["lbfgs"]),
        }
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
    raise ValueError(f"Unknown model: {model_name}")


def default_params(model_name: str) -> dict[str, Any]:
    """Sensible untuned defaults (used when Optuna is disabled / for comparison)."""
    if model_name == "logistic_regression":
        return {"C": 1.0, "penalty": "l2", "solver": "lbfgs"}
    if model_name == "random_forest":
        return {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5, "max_features": "sqrt"}
    if model_name == "xgboost":
        return {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.08,
                "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 1.0, "reg_lambda": 1.0}
    raise ValueError(f"Unknown model: {model_name}")


def optimize_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 10,
    seed: int = 42,
    n_splits: int = 3,
) -> dict:
    """Run an Optuna study for one model using CV on training data only."""
    scale = model_name == "logistic_regression"
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name)
        est = _make_estimator(model_name, params, y_train)
        from sklearn.pipeline import Pipeline
        pipe = Pipeline([("prep", build_preprocessor(scale=scale)), ("clf", est)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        return float(scores.mean())

    study = optuna.create_study(
        study_name=f"fintrust_{model_name}", direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    history = [
        {"trial": t.number, "value": float(t.value) if t.value is not None else None,
         "params": t.params, "state": str(t.state)}
        for t in study.trials
    ]
    return {
        "model_name": model_name,
        "best_params": study.best_params,
        "best_value": float(study.best_value),
        "n_trials": len(study.trials),
        "study_name": study.study_name,
        "history": history,
        "objective": "average_precision (PR-AUC), 3-fold stratified CV on training data only",
    }
