"""CLI entry point to execute Phase 4 forecasting experiments, ablations, and benchmarks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines.phase4_pipeline import run_phase4_experiments  # noqa: E402


def main() -> None:
    report = run_phase4_experiments()
    print("\n=== PHASE 4 MODEL COMPARISON SUMMARY ===")
    for row in report["model_comparison"]:
        print(
            f"{row['split']:7s} | {row['protocol']:22s} | {row['model']:28s} | "
            f"WAPE={row['wape']:.5f} | Peak={row['peak_wape']} | Bias={row['bias']:+.5f}"
        )


if __name__ == "__main__":
    main()
