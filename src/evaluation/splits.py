"""Chronological split verification and September 2026 incomplete coverage reporting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import polars as pl

from src.data.loader import compute_daily_coverage
from src.utils.config import PipelineConfig, load_config


@dataclass(frozen=True)
class ChronologicalSplitCheck:
    """Verification of strict temporal separation between training and evaluation windows."""

    passed: bool
    train_max_ts: datetime
    eval_min_ts: datetime
    eval_max_ts: datetime
    message: str


def verify_chronological_split(
    train_timestamps: pl.Series,
    eval_timestamps: pl.Series,
) -> ChronologicalSplitCheck:
    """Assert that every training timestamp precedes every evaluation timestamp."""
    if train_timestamps.is_empty() or eval_timestamps.is_empty():
        raise ValueError("Both train and eval timestamp series must be non-empty.")

    train_max = train_timestamps.max()
    eval_min = eval_timestamps.min()
    eval_max = eval_timestamps.max()

    passed = bool(train_max < eval_min)
    msg = (
        f"Chronological order valid: train_max={train_max} < eval_min={eval_min}"
        if passed
        else f"Chronological leakage detected: train_max={train_max} >= eval_min={eval_min}"
    )
    return ChronologicalSplitCheck(
        passed=passed,
        train_max_ts=train_max,
        eval_min_ts=eval_min,
        eval_max_ts=eval_max,
        message=msg,
    )


def summarize_september_completeness(config: PipelineConfig | None = None) -> dict[str, Any]:
    """
    Report September 2026 batch/day completeness explicitly without treating missing intervals as zero.
    """
    cfg = config or load_config()
    aug_cov = compute_daily_coverage("val_aug", config=cfg)
    sep_cov = compute_daily_coverage("val_sep", config=cfg)

    aug_total_rows = int(aug_cov["row_count"].sum())
    sep_total_rows = int(sep_cov["row_count"].sum())
    low_coverage_days = sep_cov.filter(pl.col("active_meters") < 500)

    return {
        "aug_rows": aug_total_rows,
        "aug_mean_active_meters_per_day": round(float(aug_cov["active_meters"].mean() or 0.0), 1),
        "sep_rows": sep_total_rows,
        "sep_mean_active_meters_per_day": round(float(sep_cov["active_meters"].mean() or 0.0), 1),
        "sep_row_ratio_vs_aug_pct": round(sep_total_rows * 100.0 / max(aug_total_rows, 1), 2),
        "sep_severe_dropout_days": [
            {
                "date": str(row["interval_start_date"]),
                "row_count": int(row["row_count"]),
                "active_meters": int(row["active_meters"]),
                "pct_of_expected_rows": float(row["pct_of_expected_rows"]),
            }
            for row in low_coverage_days.iter_rows(named=True)
        ],
        "handling_policy": (
            "Evaluated separately from August 2026; missing intervals are left absent "
            "and never filled with zero during validation or lag calculation."
        ),
    }
