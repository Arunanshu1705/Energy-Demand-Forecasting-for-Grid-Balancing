"""CLI entry point for Phase 5A experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines.phase5_pipeline import run_phase5a_experiments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 5A forecasting optimization experiments."
    )

    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute Phase 5A experiments. Without this flag, only show help.",
    )

    args = parser.parse_args()

    if not args.run:
        parser.print_help()
        return

    report = run_phase5a_experiments()

    print("\n=== PHASE 5A FINAL SELECTION ===")
    print(
        json.dumps(
            report.get("final_model_selection", {}),
            indent=2
        )
    )


if __name__ == "__main__":
    main()