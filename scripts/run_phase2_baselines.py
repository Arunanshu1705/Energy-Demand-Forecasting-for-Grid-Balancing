"""CLI entry point to run Phase 2 data validation and baseline evaluations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines.baseline_pipeline import run_phase2_baselines  # noqa: E402


def main() -> None:
    report = run_phase2_baselines()
    print("\n=== PHASE 2 BASELINE SUMMARY ===")
    print(json.dumps(report["baseline_results"], indent=2))


if __name__ == "__main__":
    main()
