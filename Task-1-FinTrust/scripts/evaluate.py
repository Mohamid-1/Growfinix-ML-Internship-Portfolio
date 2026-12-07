#!/usr/bin/env python3
"""Print a summary of the most recent trained run (metrics, SHAP, plots)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import settings  # noqa: E402
from app.services import store  # noqa: E402


def main() -> int:
    run = store.latest_completed_run()
    if not run or not run.get("manifest"):
        print("No completed training run found. Run scripts/train.py first.")
        return 1
    m = run["manifest"]
    print(f"Run: {m['run_id']}  ({m['created_at']})")
    print(f"Champion: {m['champion_label']}")
    print(f"Split: {json.dumps(m['split'], indent=2)}")
    print("\nModel comparison (test set):")
    print(f"{'model':<22}{'PR-AUC':>8}{'ROC-AUC':>9}{'Recall':>8}{'Prec':>7}{'F1':>7}")
    for name, info in m["models"].items():
        t = info["test_metrics"]
        print(f"{info['label']:<22}{t['pr_auc']:>8.4f}{t['roc_auc']:>9.4f}"
              f"{t['recall']:>8.3f}{t['precision']:>7.3f}{t['f1']:>7.3f}")
    print(f"\nSelection: {m['selection_rationale']}")
    print(f"Calibration: {m['calibration']}")
    shap_info = m.get("shap", {})
    if "error" in shap_info:
        print(f"SHAP: UNAVAILABLE — {shap_info['error']}")
    else:
        print(f"SHAP: top feature = {shap_info.get('top_feature')}")
    print(f"Plots: {list(m.get('plots', {}).keys())}")
    print(f"Artifacts: {settings.artifacts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
