#!/usr/bin/env python3
"""Generate the clearly-labelled SYNTHETIC demonstration dataset.

Usage:
    python scripts/generate_demo_data.py --rows 3000 --seed 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.ml.data_ingestion import save_synthetic_sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str,
                    default=str(ROOT / "data" / "sample" / "synthetic_credit_demo.csv"))
    args = ap.parse_args()
    path = save_synthetic_sample(Path(args.out), n_rows=args.rows, seed=args.seed)
    print(f"SYNTHETIC DEMONSTRATION DATA — NOT REAL BORROWER DATA")
    print(f"Wrote {args.rows} rows to {path}")


if __name__ == "__main__":
    main()
