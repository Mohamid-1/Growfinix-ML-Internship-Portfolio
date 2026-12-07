"""Training orchestrator: Optuna tuning, model fitting, evaluation,
champion selection, calibration, SHAP artifacts and persistence.

Selection rule (declared before running):
1. Highest validation PR-AUC (average precision) — primary, imbalance-aware.
2. Tie-break: highest validation ROC-AUC.
3. Tie-break: highest default-class recall at the default 0.5 threshold.
If a model's validation PR-AUC is within 0.005 of the best and its ROC-AUC is
higher, the higher ROC-AUC wins (stability preference).
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.core.config import settings
from app.core.logging_config import get_logger
from app.ml import evaluate as ev
from app.ml import plots
from app.ml.calibrate import calibrate_estimator
from app.ml.explain import ExplainabilityError, global_importance
from app.ml.optimize import default_params, optimize_model
from app.ml.preprocessing import build_preprocessor, get_feature_names
from app.ml.splitting import (
    compute_class_weights, compute_scale_pos_weight, split_data,
)

logger = get_logger(__name__)

SUPPORTED_MODELS = ["logistic_regression", "random_forest", "xgboost"]
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def _thin(curve: dict, max_points: int) -> dict:
    """Downsample a curve payload to at most max_points per array."""
    out = {}
    for key, arr in curve.items():
        if isinstance(arr, list) and len(arr) > max_points:
            step = max(1, len(arr) // max_points)
            out[key] = arr[::step]
        else:
            out[key] = arr
    return out


def _make_model(model_name: str, params: dict[str, Any], y_train: pd.Series):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier

    if model_name == "logistic_regression":
        return LogisticRegression(class_weight="balanced", max_iter=2000,
                                  random_state=settings.random_seed, **params)
    if model_name == "random_forest":
        return RandomForestClassifier(class_weight="balanced_subsample",
                                      random_state=settings.random_seed, n_jobs=-1, **params)
    if model_name == "xgboost":
        return XGBClassifier(
            scale_pos_weight=compute_scale_pos_weight(y_train),
            random_state=settings.random_seed, n_jobs=-1, eval_metric="logloss",
            tree_method="hist", **params,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def select_champion(val_metrics: dict[str, dict]) -> tuple[str, str]:
    """Apply the declared selection rule. Returns (champion, rationale)."""
    ranked = sorted(
        val_metrics.items(),
        key=lambda kv: (
            -(kv[1].get("pr_auc") or 0),
            -(kv[1].get("roc_auc") or 0),
            -(kv[1].get("recall") or 0),
        ),
    )
    best_name, best_m = ranked[0]
    # Stability preference: within 0.005 PR-AUC, take higher ROC-AUC.
    near = [(n, m) for n, m in ranked if (best_m.get("pr_auc") or 0) - (m.get("pr_auc") or 0) <= 0.005]
    near.sort(key=lambda kv: -(kv[1].get("roc_auc") or 0))
    champion, champ_m = near[0]
    rationale = (
        f"Selected {MODEL_LABELS.get(champion, champion)} because it achieved the highest "
        f"validation PR-AUC ({champ_m.get('pr_auc', float('nan')):.3f}) "
        f"(ROC-AUC {champ_m.get('roc_auc', float('nan')):.3f}, "
        f"default recall {champ_m.get('recall', float('nan')):.3f} at threshold 0.50). "
        "Selection uses validation data only — the test set is untouched during selection."
    )
    return champion, rationale


def run_training(
    canonical_df: pd.DataFrame,
    dataset_id: str,
    dataset_name: str,
    models: list[str] | None = None,
    n_trials: int = 10,
    seed: int = 42,
    test_size: float = 0.20,
    val_size: float = 0.20,
    calibrate: bool = True,
    progress: Callable[[str], None] | None = None,
    run_id: str | None = None,
    dataset_origin: str = "unknown",
    dataset_provenance: dict | None = None,
) -> dict:
    """Execute a full training run and return the run manifest."""
    started = time.time()
    # Record when the run actually began. The manifest is assembled at the end,
    # so without this the only timestamp available would be the completion time,
    # which made run metadata look inconsistent with the store's created_at.
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
    run_id = run_id or uuid.uuid4().hex[:12]
    models = models or SUPPORTED_MODELS
    for m in models:
        if m not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{m}'. Choose from {SUPPORTED_MODELS}.")
    log = progress or (lambda msg: logger.info(msg))

    run_plots_dir = settings.artifacts_dir / "plots" / run_id
    run_plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = settings.artifacts_dir / "reports"

    if "target" not in canonical_df.columns:
        raise ValueError("Canonical dataframe has no target column.")
    df = canonical_df.dropna(subset=["target"]).copy()
    df["target"] = df["target"].astype(int)

    origin_label = {
        "synthetic": "SYNTHETIC DEMONSTRATION DATA",
        "historical_public": "HISTORICAL PUBLIC DATASET",
        "user_upload": "USER-UPLOADED DATASET",
    }.get(dataset_origin, "DATASET")
    log(f"Data origin: {origin_label} ({dataset_name}).")
    log(f"Splitting data ({len(df)} rows) into train/validation/test.")
    train, val, test, split_info = split_data(
        df, test_size=test_size, val_size=val_size, seed=seed
    )
    y_train, y_val, y_test = train["target"], val["target"], test["target"]
    X_train = train.drop(columns=["target"])
    X_val = val.drop(columns=["target"])
    X_test = test.drop(columns=["target"])
    log(
        f"Split sizes — train {len(train)}, validation {len(val)}, test {len(test)}; "
        f"default rates {train['target'].mean():.3f}/{val['target'].mean():.3f}/{test['target'].mean():.3f}."
    )

    class_weights = compute_class_weights(y_train)
    scale_pos_weight = compute_scale_pos_weight(y_train)
    # Persist class-weight context (no raw rows)
    (reports_dir / f"{run_id}_imbalance.json").write_text(json.dumps({
        "class_weights_from_train": class_weights,
        "scale_pos_weight_from_train": scale_pos_weight,
        "train_positive": int((y_train == 1).sum()),
        "train_negative": int((y_train == 0).sum()),
    }, indent=2))

    models_out: dict[str, dict] = {}
    optuna_results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}

    for i, name in enumerate(models):
        log(f"[{i+1}/{len(models)}] Tuning {MODEL_LABELS[name]} with Optuna "
            f"({n_trials} trials, 3-fold CV on training data only).")
        scale = name == "logistic_regression"
        try:
            study = optimize_model(name, X_train, y_train, n_trials=n_trials, seed=seed)
            params = study["best_params"]
            optuna_results[name] = study
            log(f"{MODEL_LABELS[name]}: best CV PR-AUC {study['best_value']:.4f}.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Optuna failed for %s: %s — using defaults.", name, exc)
            params = default_params(name)
            optuna_results[name] = {"error": str(exc), "best_params": params,
                                    "best_value": None, "n_trials": 0}

        pipe = Pipeline([
            ("prep", build_preprocessor(scale=scale)),
            ("clf", _make_model(name, params, y_train)),
        ])
        log(f"Fitting {MODEL_LABELS[name]} on {len(train)} training rows.")
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

        val_proba = pipe.predict_proba(X_val)[:, 1]
        val_metrics = ev.compute_metrics(y_val.values, val_proba)
        train_proba = pipe.predict_proba(X_train)[:, 1]
        train_metrics = ev.compute_metrics(y_train.values, train_proba)
        models_out[name] = {
            "label": MODEL_LABELS[name],
            "params": params,
            "optuna_best_cv_pr_auc": optuna_results[name].get("best_value"),
            "validation_metrics": val_metrics,
            "train_metrics": train_metrics,
            "generalization_gap_pr_auc": (
                (train_metrics.get("pr_auc") or 0) - (val_metrics.get("pr_auc") or 0)
            ),
            "imbalance_handling": (
                "class_weight='balanced'" if name == "logistic_regression"
                else "class_weight='balanced_subsample'" if name == "random_forest"
                else f"scale_pos_weight={scale_pos_weight:.3f}"
            ),
        }
        log(f"{MODEL_LABELS[name]} validation PR-AUC "
            f"{val_metrics['pr_auc']:.4f}, ROC-AUC {val_metrics['roc_auc']:.4f}.")

    # ---- Champion selection on validation only ----
    champion, rationale = select_champion({k: v["validation_metrics"] for k, v in models_out.items()})
    log(f"Champion selected: {MODEL_LABELS[champion]}.")

    champ_pipe = fitted[champion]

    # ---- Optional calibration (fit on validation only) ----
    calibration_info: dict = {"calibrated": False}
    final_model: Any = champ_pipe
    if calibrate:
        final_model, calibration_info = calibrate_estimator(champ_pipe, X_val, y_val)
        log(f"Calibration: {calibration_info}.")

    # ---- Final test-set evaluation (touched once, at the end) ----
    log("Evaluating champion on the held-out test set (single touch).")
    # Base-model test metrics: used for the model-vs-model comparison.
    champ_test_proba = champ_pipe.predict_proba(X_test)[:, 1]
    champ_test_metrics = ev.compute_metrics(y_test.values, champ_test_proba)
    # Deployed (possibly calibrated) probabilities: what the prediction API returns.
    deployed_test_proba = final_model.predict_proba(X_test)[:, 1]
    deployed_test_metrics = (
        ev.compute_metrics(y_test.values, deployed_test_proba)
        if calibration_info.get("calibrated") else dict(champ_test_metrics)
    )
    champ_val_proba = champ_pipe.predict_proba(X_val)[:, 1]
    calib_bins = ev.calibration_bins(y_test.values, champ_test_proba)
    prob_dist = ev.probability_distribution(y_test.values, champ_test_proba)
    roc_data = ev.roc_curve_points(y_test.values, champ_test_proba)
    pr_data = ev.pr_curve_points(y_test.values, champ_test_proba)
    thr_cost = ev.threshold_analysis(y_test.values, champ_test_proba)

    # Per-model test evaluation for honest comparison
    model_test_metrics: dict[str, dict] = {}
    roc_curves: dict[str, dict] = {}
    pr_curves: dict[str, dict] = {}
    model_curves: dict[str, dict] = {}
    for name, pipe in fitted.items():
        # Consistent comparison: each model evaluated on its own base pipeline.
        proba = pipe.predict_proba(X_test)[:, 1]
        model_test_metrics[name] = ev.compute_metrics(y_test.values, proba)
        roc_curves[MODEL_LABELS[name]] = ev.roc_curve_points(y_test.values, proba)
        pr_curves[MODEL_LABELS[name]] = ev.pr_curve_points(y_test.values, proba)
        # Downsample stored curves to keep the manifest compact.
        model_curves[MODEL_LABELS[name]] = {
            "roc": _thin(roc_curves[MODEL_LABELS[name]], 120),
            "pr": _thin(pr_curves[MODEL_LABELS[name]], 120),
        }
        models_out[name]["test_metrics"] = model_test_metrics[name]

    # ---- Plots ----
    plot_paths: dict[str, str] = {}
    try:
        p = run_plots_dir / "roc.png"
        plots.roc_plot(roc_curves, p)
        plot_paths["roc"] = str(p.relative_to(settings.artifacts_dir))
        p = run_plots_dir / "pr.png"
        plots.pr_plot(pr_curves, p)
        plot_paths["pr"] = str(p.relative_to(settings.artifacts_dir))
        p = run_plots_dir / "confusion.png"
        plots.confusion_plot(champ_test_metrics["confusion_matrix"], p,
                             f"Confusion matrix — {MODEL_LABELS[champion]} (test, t=0.50)")
        plot_paths["confusion"] = str(p.relative_to(settings.artifacts_dir))
        p = run_plots_dir / "comparison.png"
        plots.comparison_plot({MODEL_LABELS[k]: v for k, v in model_test_metrics.items()}, p)
        plot_paths["comparison"] = str(p.relative_to(settings.artifacts_dir))
        p = run_plots_dir / "calibration.png"
        plots.calibration_plot(calib_bins, p,
                               f"Calibration — {MODEL_LABELS[champion]} (test)")
        plot_paths["calibration"] = str(p.relative_to(settings.artifacts_dir))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Plot generation partially failed: %s", exc)

    # ---- SHAP global artifacts ----
    shap_info: dict = {}
    try:
        gi = global_importance(champ_pipe, X_test)
        shap_info = gi
        p = run_plots_dir / "shap_bar.png"
        plots.shap_bar_plot(gi["mean_abs_shap"], gi["features"], p)
        plot_paths["shap_bar"] = str(p.relative_to(settings.artifacts_dir))
        # beeswarm
        import shap as shap_lib
        from app.ml.explain import _preprocess, _extract_positive_class, _build_explainer
        sample = X_test.sample(min(200, len(X_test)), random_state=42)
        prep = _preprocess(champ_pipe, sample)
        explainer, _kind = _build_explainer(champ_pipe, prep)
        vals = _extract_positive_class(explainer.shap_values(prep))
        names = get_feature_names(champ_pipe) or [f"f{i}" for i in range(prep.shape[1])]
        names = names[: vals.shape[1]]
        p = run_plots_dir / "shap_beeswarm.png"
        plots.shap_summary_plot(vals, prep, names, p)
        plot_paths["shap_beeswarm"] = str(p.relative_to(settings.artifacts_dir))
        shap_info["beeswarm_plot"] = plot_paths["shap_beeswarm"]
    except ExplainabilityError as exc:
        shap_info = {"error": str(exc)}
        logger.warning("SHAP artifacts unavailable: %s", exc)
    except Exception as exc:  # noqa: BLE001
        shap_info = {"error": f"SHAP artifact generation failed: {exc}"}
        logger.warning("SHAP artifacts failed: %s", exc)

    # ---- Persistence ----
    from app.ml.bundle import ModelBundle
    from app.ml.explain import _preprocess
    # Background distribution for SHAP: preprocessed held-out records.
    background_sample = X_test.sample(min(200, len(X_test)), random_state=42)
    background_processed = _preprocess(champ_pipe, background_sample)
    model_path = settings.artifacts_dir / "models" / f"{run_id}_{champion}.joblib"
    bundle = ModelBundle(
        run_id=run_id,
        champion=champion,
        champion_label=MODEL_LABELS[champion],
        base_pipeline=champ_pipe,
        predict_model=final_model,
        is_calibrated=bool(calibration_info.get("calibrated")),
        calibration_method=calibration_info.get("method"),
        feature_names=get_feature_names(champ_pipe),
        seed=seed,
        background_processed=background_processed,
    )
    joblib.dump(bundle, model_path)

    feature_names = get_feature_names(champ_pipe)
    manifest = {
        "run_id": run_id,
        # created_at == when training began; completed_at == when the manifest was
        # written. Both are UTC ISO-8601 with a trailing Z.
        "created_at": started_at,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        # Provenance distinguishes genuine historical data from synthetic demo
        # data. Never overwrite this to make a synthetic run look historical.
        "dataset_origin": dataset_origin,
        "dataset_provenance": dataset_provenance or {},
        "is_synthetic": dataset_origin == "synthetic",
        "seed": seed,
        "optuna_trials": n_trials,
        "split": split_info,
        "class_weights_train_only": class_weights,
        "scale_pos_weight_train_only": scale_pos_weight,
        "models": models_out,
        "champion": champion,
        "champion_label": MODEL_LABELS[champion],
        "champion_class": MODEL_LABELS[champion] + (" (calibrated)" if calibration_info.get("calibrated") else ""),
        "selection_rationale": rationale,
        "champion_test_metrics": champ_test_metrics,
        "deployed_test_metrics": deployed_test_metrics,
        "champion_validation_metrics": models_out[champion]["validation_metrics"],
        "calibration": {
            **calibration_info,
            "validation_brier_base": float(
                __import__("sklearn.metrics", fromlist=["brier_score_loss"])
                .brier_score_loss(y_val, champ_val_proba)
            ),
            "test_brier_base": champ_test_metrics["brier_score"],
            "test_brier_deployed": deployed_test_metrics["brier_score"],
            "note": (
                "Calibration fitted on the validation split only. Brier score is "
                "lower-is-better; compare test_brier_base vs test_brier_deployed."
            ),
        },
        "curves": {
            "roc": roc_data, "pr": pr_data, "model_curves": model_curves,
            "calibration_bins": calib_bins, "probability_distribution": prob_dist,
            "threshold_analysis": thr_cost,
        },
        "optuna": {
            k: {
                "best_params": v.get("best_params"),
                "best_value": v.get("best_value"),
                "n_trials": v.get("n_trials", 0),
                "history": v.get("history", []),
                "objective": v.get("objective", "average_precision"),
                "error": v.get("error"),
            }
            for k, v in optuna_results.items()
        },
        "shap": shap_info,
        "plots": plot_paths,
        "feature_names": feature_names,
        "model_path": str(model_path.relative_to(settings.artifacts_dir)),
        "duration_seconds": round(time.time() - started, 2),
        "disclaimer": (
            "Educational prototype — model estimates are decision-support signals, "
            "not credit decisions. Human review required."
        ),
    }
    (reports_dir / f"{run_id}_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log(f"Training run {run_id} complete in {manifest['duration_seconds']}s. "
        f"Champion: {MODEL_LABELS[champion]}, test PR-AUC {champ_test_metrics['pr_auc']:.4f}.")
    return manifest
