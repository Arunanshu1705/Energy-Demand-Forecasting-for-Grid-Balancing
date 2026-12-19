"""Approval-gated CLI entry point for Phase 5B October 2026 submission generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines.phase5_inference import run_phase5b_october_inference  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5B Final October 2026 Inference (Approval Gated)")
    parser.add_argument(
        "--authorize-phase5b",
        action="store_true",
        help="Explicit authorization flag required alongside enable_phase5b_inference: true in configs/phase5.yaml.",
    )
    args = parser.parse_args()
    out_path = run_phase5b_october_inference(authorized=args.authorize_phase5b)
    print(f"Generated validated October submission at: {out_path}")


if __name__ == "__main__":
    main()
