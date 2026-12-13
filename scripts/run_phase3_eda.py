"""CLI entry point to execute Phase 3 EDA, distribution shift, and feature deep-dive."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines.eda import run_phase3_eda  # noqa: E402


def main() -> None:
    report = run_phase3_eda()
    print("\n=== PHASE 3 SUMMARY (DISTRIBUTIONS & PROTOCOL COMPARISON) ===")
    print(json.dumps(report["distributions"], indent=2))
    print("\n=== PROTOCOL COMPARISON (VAL AUG 2026) ===")
    print(json.dumps(report["baseline_error_analysis"]["time_period_and_protocols"]["protocol_comparison_val_aug"], indent=2))


if __name__ == "__main__":
    main()
