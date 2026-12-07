#!/usr/bin/env python3
"""Train and evaluate FinTrust on a GENUINE historical credit dataset.

Supports the UCI "Default of Credit Card Clients" workbook (.xls/.xlsx) and any
CSV credit dataset. The run is tagged ``historical_public`` in its manifest so it
can never be confused with the synthetic demonstration runs.

Usage:
    # 1) Download + train on the real UCI dataset (network required)
    python scripts/train_historical.py --download --trials 15

    # 2) Train on a workbook you already have
    python scripts/train_historical.py --workbook path/to/data.xls --trials 15

    # 3) Train on another licensed CSV
    python scripts/train_historical.py --csv path/to/credit.csv --trials 15
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import pandas as pd  # noqa: E402

from app.core.config import settings, to_stored_path  # noqa: E402
from app.ml.data_ingestion import (  # noqa: E402
    UCI_METADATA, dataset_fingerprint, fetch_uci_dataset, load_historical_dataframe,
)
from app.ml.profiling import profile_dataframe  # noqa: E402
from app.ml.train import run_training  # noqa: E402
from app.ml.validation import to_canonical_frame, validate_dataframe  # noqa: E402
from app.services import store  # noqa: E402
from app.services.privacy import build_safe_preview  # noqa: E402


def _resolve_source(args) -> tuple[pd.DataFrame, dict]:
    if args.download:
        target = settings.data_dir / "historical" / "uci_credit_default.xls"
        print(f"Downloading UCI dataset -> {target}")
        path = fetch_uci_dataset(target)
        df, prov = load_historical_dataframe(path)
        prov["source"] = f"uci:{UCI_METADATA['url']}"
        return df, prov
    if args.workbook:
        path = Path(args.workbook)
        df, prov = load_historical_dataframe(path)
        prov["source"] = f"workbook:{path.name}"
        return df, prov
    if args.csv:
        path = Path(args.csv)
        df, prov = load_historical_dataframe(path)
        return df, prov
    raise SystemExit("Provide --download, --workbook PATH or --csv PATH.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true",
                    help="Download the UCI credit-card dataset (network required).")
    ap.add_argument("--workbook", type=str, help="Path to a local .xls/.xlsx dataset.")
    ap.add_argument("--csv", type=str, help="Path to a local CSV dataset.")
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", nargs="+",
                    default=["logistic_regression", "random_forest", "xgboost"])
    args = ap.parse_args()

    df, provenance = _resolve_source(args)
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns "
          f"({provenance.get('dataset', 'unknown')})")

    report = validate_dataframe(df)
    if not report.is_valid:
        print("Validation failed:")
        for e in report.errors:
            print("  -", e)
        return 1
    print(f"Target default rate: {report.target_default_rate:.4f}")
    print(f"Excluded PII columns: {report.excluded_pii_columns}")
    print(f"Excluded demographic columns: {report.excluded_demographic_columns}")

    canon = to_canonical_frame(df, report.column_mapping)
    if "target" not in canon.columns:
        print("No target column after mapping; cannot train.")
        return 1

    dataset_id = uuid.uuid4().hex[:10]
    data_path = settings.artifacts_dir / "logs" / f"dataset_{dataset_id}.csv"
    canon.to_csv(data_path, index=False)

    store.save_dataset({
        "dataset_id": dataset_id,
        "name": provenance.get("dataset", "Historical dataset"),
        "source": provenance.get("source", "historical"),
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "fingerprint": dataset_fingerprint(df),
        "target_default_rate": report.target_default_rate,
        "is_synthetic": False,
        "column_mapping": report.column_mapping,
        "profile": profile_dataframe(canon),
        "preview": build_safe_preview(df, excluded=set(report.excluded_columns)),
        "path": to_stored_path(data_path),
        "n_sensitive_dropped": len(report.excluded_columns),
        "provenance": provenance,
    })

    run_id = uuid.uuid4().hex[:12]
    store.create_run(run_id, dataset_id, {
        "n_trials": args.trials, "seed": args.seed,
        "dataset_origin": "historical_public",
        "dataset_provenance": provenance,
    })
    store.update_run(run_id, status="running")

    manifest = run_training(
        canon, dataset_id, provenance.get("dataset", "Historical dataset"),
        models=args.models, n_trials=args.trials, seed=args.seed,
        calibrate=True, run_id=run_id,
        dataset_origin="historical_public",
        dataset_provenance=provenance,
        progress=lambda m: (print("  " + m), store.append_run_log(run_id, m)),
    )
    store.update_run(run_id, status="completed", manifest=manifest)

    print("\n=== HISTORICAL DATASET RUN ===")
    print(f"dataset : {provenance.get('dataset')}")
    print(f"origin  : historical_public (NOT synthetic)")
    print(f"run_id  : {run_id}")
    print(f"champion: {manifest['champion_label']}")
    t = manifest["champion_test_metrics"]
    print(f"test PR-AUC {t['pr_auc']:.4f} | ROC-AUC {t['roc_auc']:.4f} | "
          f"recall {t['recall']:.3f} | precision {t['precision']:.3f}")
    print(f"calibration: {manifest['calibration']}")
    print("\nLimitations (also stored in the manifest):")
    print(f"  {provenance.get('limitations', 'see DATASET_CARD.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
