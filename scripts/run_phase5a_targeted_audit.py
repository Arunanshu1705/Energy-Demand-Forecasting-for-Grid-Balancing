"""CLI entry point for targeted Phase 5A cold-start, interval calibration, and anomaly audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines.phase5a_targeted_audit import run_phase5a_targeted_audit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted Phase 5A Cold-Start, Interval Calibration & Anomaly Audit")
    parser.add_argument("--skip-cold-start", action="store_true", help="Reuse freshly saved cold_start_report.json")
    args = parser.parse_args()
    report = run_phase5a_targeted_audit(skip_cold_start=args.skip_cold_start)
    print("\n=== TARGETED AUDIT SUMMARY ===")
    print("Cold-start strategies (pooled WAPE):")
    for r in report["cold_start"]["overall_strategy_summary"]:
        print(f"  {r['strategy']:28s} pooled={r['pooled_wape']:.6f} mean_grp={r['mean_group_wape']:.6f} med_feeder={r['overall_median_feeder_wape']:.6f}")
    print("Interval calibration on val_sep:")
    for k, v in report["uncertainty"]["val_sep_evaluations"].items():
        ov = v["overall"]
        print(f"  {k:36s} cov80={ov['empirical_coverage_80_pct']:.3f}% width={ov['mean_interval_width_kwh']:.4f} rel={ov['relative_width_pct_of_mean']:.2f}%")
    print("Anomaly reconciliation:", json.dumps(report["anomaly_detection"]["validation_reconciliation"], indent=2))


if __name__ == "__main__":
    main()
