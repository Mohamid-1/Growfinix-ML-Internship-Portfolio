#!/usr/bin/env python3
"""Train FinTrust models from the CLI and register the run for the API.

Usage:
    python scripts/train.py --rows 3000 --trials 10 --seed 42
    python scripts/train.py --csv data/uploads/my_data.csv --trials 20
"""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.data_ingestion import dataset_fingerprint, generate_synthetic_credit_data  # noqa: E402
from app.ml.profiling import profile_dataframe  # noqa: E402
from app.ml.train import run_training  # noqa: E402
from app.ml.validation import to_canonical_frame, validate_dataframe  # noqa: E402
from app.core.config import settings, to_stored_path  # noqa: E402
from app.services import store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=None,
                    help="Path to a CSV. Omit to use the synthetic demo generator.")
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calibrate", action="store_true", default=True)
    args = ap.parse_args()

    if args.csv:
        raw = pd.read_csv(args.csv)
        source, name, is_syn = "cli_csv", Path(args.csv).name, False
    else:
        raw = generate_synthetic_credit_data(args.rows, seed=args.seed)
        source, name, is_syn = "synthetic_generator_v1", "Synthetic credit demo", True
        print("SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA")

    report = validate_dataframe(raw)
    if not report.is_valid:
        print("Validation failed:")
        for e in report.errors:
            print(" -", e)
        return 1
    canon = to_canonical_frame(raw, report.column_mapping)
    dataset_id = uuid.uuid4().hex[:10]
    data_path = settings.artifacts_dir / "logs" / f"dataset_{dataset_id}.csv"
    canon.to_csv(data_path, index=False)
    store.save_dataset({
        "dataset_id": dataset_id, "name": name, "source": source,
        "n_rows": len(raw), "n_cols": raw.shape[1],
        "fingerprint": dataset_fingerprint(raw),
        "target_default_rate": report.target_default_rate,
        "is_synthetic": is_syn,
        "column_mapping": report.column_mapping,
        "profile": profile_dataframe(canon),
        "sample_csv": raw.head(25).to_csv(index=False),
        "path": to_stored_path(data_path),
    })

    run_id = uuid.uuid4().hex[:12]
    store.create_run(run_id, dataset_id, {"n_trials": args.trials, "seed": args.seed})
    store.update_run(run_id, status="running")
    manifest = run_training(
        canon, dataset_id, name, n_trials=args.trials, seed=args.seed,
        calibrate=args.calibrate, run_id=run_id,
        progress=lambda m: (print("  " + m), store.append_run_log(run_id, m)),
    )
    store.update_run(run_id, status="completed", manifest=manifest)
    print(f"\nrun_id: {run_id}")
    print(f"champion: {manifest['champion_label']}")
    print(f"test PR-AUC: {manifest['champion_test_metrics']['pr_auc']:.4f}")
    print(f"test ROC-AUC: {manifest['champion_test_metrics']['roc_auc']:.4f}")
    print(f"artifacts: {settings.artifacts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
