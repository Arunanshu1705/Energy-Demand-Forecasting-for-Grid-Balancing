"""Strict timestamp-aligned lag and causal rolling features without target leakage."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

import polars as pl

from src.data.loader import TARGET_COLUMN


def add_exact_target_lags(
    target_df: pl.DataFrame,
    history_df: pl.DataFrame,
    lag_steps: Sequence[int] = (1, 4, 96, 672, 2688),
    interval_minutes: int = 15,
    cutoff_time: datetime | None = None,
    target_col: str = TARGET_COLUMN,
) -> pl.DataFrame:
    """
    Attach exact timestamp-aligned target lags from known history without zero-filling gaps.

    For each lag step k, we look up history at (INTERVAL_END_TIME - k * interval_minutes)
    subject to history_timestamp <= cutoff_time (if provided) and strictly < target timestamp.
    """
    hist = history_df.select(["METER_CODE", "INTERVAL_END_TIME", target_col])
    if cutoff_time is not None:
        hist = hist.filter(pl.col("INTERVAL_END_TIME") <= cutoff_time)

    # Deduplicate defensively on keys while preserving exact timestamps
    hist = hist.unique(subset=["METER_CODE", "INTERVAL_END_TIME"], keep="last")

    out = target_df
    for step in lag_steps:
        if step <= 0:
            raise ValueError(f"Lag step must be strictly positive to prevent leakage; got {step}")
        lag_minutes = step * interval_minutes
        col_name = f"lag_{step}"
        shifted_hist = hist.select(
            pl.col("METER_CODE"),
            (pl.col("INTERVAL_END_TIME") + pl.duration(minutes=lag_minutes)).alias("INTERVAL_END_TIME"),
            pl.col(target_col).cast(pl.Float64).alias(col_name),
        )
        out = out.join(shifted_hist, on=["METER_CODE", "INTERVAL_END_TIME"], how="left")

    return out


def add_causal_rolling_features(
    df: pl.DataFrame,
    windows: Sequence[int] = (4, 96, 672),
    interval_minutes: int = 15,
    cutoff_time: datetime | None = None,
    target_col: str = TARGET_COLUMN,
) -> pl.DataFrame:
    """
    Compute strictly past-only rolling statistics on a 15-minute regular time grid per feeder.

    Missing intervals remain null (never filled with 0) so rolling statistics only average
    real historical observations. If cutoff_time is given, target values after cutoff_time
    are masked before computing causal rolling windows.
    """
    if df.is_empty():
        return df

    work = df.select(["METER_CODE", "INTERVAL_END_TIME", target_col]).sort(["METER_CODE", "INTERVAL_END_TIME"])

    if cutoff_time is not None:
        work = work.with_columns(
            pl.when(pl.col("INTERVAL_END_TIME") <= cutoff_time)
            .then(pl.col(target_col))
            .otherwise(None)
            .alias("_causal_target")
        )
    else:
        work = work.with_columns(pl.col(target_col).alias("_causal_target"))

    # Reindex to a regular 15m grid per feeder with null gaps so window sizes correspond to wall time
    grid = work.upsample(time_column="INTERVAL_END_TIME", every=f"{interval_minutes}m", group_by="METER_CODE")
    grid = grid.with_columns(pl.col("_causal_target").shift(1).over("METER_CODE").alias("_past_target"))

    roll_exprs: list[pl.Expr] = []
    for w in windows:
        if w <= 0:
            raise ValueError(f"Rolling window must be positive; got {w}")
        roll_exprs.extend(
            [
                pl.col("_past_target").rolling_mean(window_size=w, min_samples=1).over("METER_CODE").alias(f"roll_mean_{w}"),
                pl.col("_past_target").rolling_std(window_size=w, min_samples=2).over("METER_CODE").alias(f"roll_std_{w}"),
                pl.col("_past_target").rolling_min(window_size=w, min_samples=1).over("METER_CODE").alias(f"roll_min_{w}"),
                pl.col("_past_target").rolling_max(window_size=w, min_samples=1).over("METER_CODE").alias(f"roll_max_{w}"),
            ]
        )

    grid_stats = grid.with_columns(roll_exprs).drop(["_causal_target", "_past_target", target_col], strict=False)
    return df.join(grid_stats, on=["METER_CODE", "INTERVAL_END_TIME"], how="left")
