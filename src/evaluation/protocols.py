"""Forecasting evaluation protocols (Protocol A: Rolling One-Step-Ahead vs Protocol B: Fixed-Origin Full-Month)."""

from __future__ import annotations

import os
import time
import tracemalloc
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Callable, Sequence

import numpy as np
import polars as pl

from src.data.loader import TARGET_COLUMN
from src.evaluation.metrics import compute_wape, evaluate_predictions

DEFAULT_PEAK_HOURS_IST: tuple[int, ...] = (18, 19, 20, 21, 22)

PROTOCOL_GUIDE_NOTES: dict[str, Any] = {
    "protocol_a": (
        "Rolling One-Step-Ahead: actual observations strictly before each target timestamp "
        "may enter lag/rolling features. Models operational rolling forecasting; NOT directly "
        "comparable to fixed-origin month-ahead forecasts."
    ),
    "protocol_b": (
        "Fixed-Origin Full-Month Forecast: all predictions for a target month use a fixed cutoff "
        "(e.g., 2026-08-01 00:00:00 or 2026-09-01 00:00:00). Zero actual targets from >= cutoff "
        "may enter features; multi-step horizons use direct horizon features, pre-cutoff lags, "
        "or recursive predictions."
    ),
    "official_guide_baseline_discrepancy": (
        "Applicant Guide (p. 7) specifies the published baseline as 'the same 15-minute slot one week earlier' "
        "(prev_week_same_interval, lag 672) and notes a day-ahead setup as a bonus alongside full-month October "
        "forecasting. Data Guide / benchmark specs also reference a 28-day lag (prev_28d_same_interval, lag 2688). "
        "Both baselines are benchmarked separately under Protocol A and Protocol B; neither guide mandates a "
        "specific recursive algorithm."
    ),
}


@dataclass(frozen=True)
class ProtocolEvaluationResult:
    """Comprehensive evaluation record for a model under a specific protocol and split."""

    protocol: str
    model: str
    split: str
    cutoff_time: str | None
    n_rows: int
    n_feeders: int
    actual_sum_kwh: float
    pred_sum_kwh: float
    wape: float
    mae: float
    rmse: float
    bias: float
    relative_bias_pct: float
    median_feeder_wape: float | None
    p90_feeder_wape: float | None
    peak_wape: float | None
    offpeak_wape: float | None
    cold_start_wape: float | None
    fit_seconds: float
    predict_seconds: float
    peak_memory_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_peak_and_offpeak_wape(
    df: pl.DataFrame,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    interval_minutes: int = 15,
    target_col: str = TARGET_COLUMN,
    pred_col: str = "pred_kwh_import",
) -> tuple[float | None, float | None]:
    """Compute WAPE separately on peak IST hours (interval start hour in peak_hours) and off-peak hours."""
    if df.is_empty():
        return None, None

    start_hour = (pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)).dt.hour()
    tagged = df.with_columns(start_hour.is_in(list(peak_hours)).alias("_is_peak"))

    peak_df = tagged.filter(pl.col("_is_peak"))
    offpeak_df = tagged.filter(~pl.col("_is_peak"))

    peak_wape = None
    if peak_df.height > 0 and float(peak_df[target_col].abs().sum()) > 0.0:
        peak_wape = compute_wape(peak_df[target_col].to_numpy(), peak_df[pred_col].to_numpy())

    offpeak_wape = None
    if offpeak_df.height > 0 and float(offpeak_df[target_col].abs().sum()) > 0.0:
        offpeak_wape = compute_wape(offpeak_df[target_col].to_numpy(), offpeak_df[pred_col].to_numpy())

    return peak_wape, offpeak_wape


def evaluate_protocol_predictions(
    eval_df: pl.DataFrame,
    preds_df: pl.DataFrame,
    protocol: str,
    model_name: str,
    split_label: str,
    cutoff_time: datetime | None = None,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    interval_minutes: int = 15,
    cold_start_meters: Sequence[str] | None = None,
    fit_seconds: float = 0.0,
    predict_seconds: float = 0.0,
    peak_memory_mb: float = 0.0,
    target_col: str = TARGET_COLUMN,
    pred_col: str = "pred_kwh_import",
) -> tuple[ProtocolEvaluationResult, pl.DataFrame]:
    """Join predictions to actuals and compute full Phase 4 protocol metrics plus per-feeder breakdown."""
    joined = eval_df.select(["METER_CODE", "INTERVAL_END_TIME", target_col]).join(
        preds_df.select(["METER_CODE", "INTERVAL_END_TIME", pred_col]),
        on=["METER_CODE", "INTERVAL_END_TIME"],
        how="inner",
    )
    if joined.height != eval_df.height:
        raise ValueError(
            f"Prediction join mismatch for {model_name} ({protocol}, {split_label}): "
            f"expected {eval_df.height} rows, got {joined.height}"
        )

    agg, per_feeder = evaluate_predictions(joined, target_col=target_col, pred_col=pred_col)
    peak_wape, offpeak_wape = compute_peak_and_offpeak_wape(
        joined,
        peak_hours=peak_hours,
        interval_minutes=interval_minutes,
        target_col=target_col,
        pred_col=pred_col,
    )

    cold_wape = None
    if cold_start_meters:
        cs_df = joined.filter(pl.col("METER_CODE").is_in(list(cold_start_meters)))
        if cs_df.height > 0 and float(cs_df[target_col].abs().sum()) > 0.0:
            cold_wape = compute_wape(cs_df[target_col].to_numpy(), cs_df[pred_col].to_numpy())

    result = ProtocolEvaluationResult(
        protocol=protocol,
        model=model_name,
        split=split_label,
        cutoff_time=cutoff_time.isoformat(sep=" ") if cutoff_time is not None else None,
        n_rows=agg.n_rows,
        n_feeders=agg.n_feeders,
        actual_sum_kwh=round(agg.actual_sum_kwh, 4),
        pred_sum_kwh=round(agg.pred_sum_kwh, 4),
        wape=round(agg.wape, 6),
        mae=round(agg.mae, 6),
        rmse=round(agg.rmse, 6),
        bias=round(agg.bias, 6),
        relative_bias_pct=round(agg.relative_bias_pct, 4),
        median_feeder_wape=round(agg.median_feeder_wape, 6) if agg.median_feeder_wape is not None else None,
        p90_feeder_wape=round(agg.p90_feeder_wape, 6) if agg.p90_feeder_wape is not None else None,
        peak_wape=round(peak_wape, 6) if peak_wape is not None else None,
        offpeak_wape=round(offpeak_wape, 6) if offpeak_wape is not None else None,
        cold_start_wape=round(cold_wape, 6) if cold_wape is not None else None,
        fit_seconds=round(fit_seconds, 3),
        predict_seconds=round(predict_seconds, 3),
        peak_memory_mb=round(peak_memory_mb, 2),
    )
    return result, per_feeder


def verify_fixed_origin_no_leakage(
    predict_fn: Callable[[pl.DataFrame, pl.DataFrame, datetime], pl.DataFrame],
    target_df: pl.DataFrame,
    full_history_df: pl.DataFrame,
    cutoff_time: datetime,
    target_col: str = TARGET_COLUMN,
) -> bool:
    """
    Assert that perturbing actual target values strictly after cutoff_time (> cutoff_time)
    has zero effect on predictions generated under Protocol B.
    """
    clean_preds = predict_fn(target_df, full_history_df, cutoff_time).sort(["METER_CODE", "INTERVAL_END_TIME"])
    perturbed_hist = full_history_df.with_columns(
        pl.when(pl.col("INTERVAL_END_TIME") > cutoff_time)
        .then(pl.lit(99999.0))
        .otherwise(pl.col(target_col))
        .alias(target_col)
    )
    perturbed_preds = predict_fn(target_df, perturbed_hist, cutoff_time).sort(["METER_CODE", "INTERVAL_END_TIME"])
    return bool(clean_preds.equals(perturbed_preds))


def measure_peak_memory_and_time(fn: Callable[[], Any]) -> tuple[Any, float, float]:
    """Run callable while measuring wall-clock seconds and peak traced Python memory (MB)."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    t0 = time.perf_counter()
    res = fn()
    elapsed = time.perf_counter() - t0

    _, peak_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()

    rss_mb = peak_bytes / (1024.0 * 1024.0)
    try:
        import psutil  # type: ignore

        rss_mb = max(rss_mb, psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0))
    except Exception:
        pass
    return res, elapsed, rss_mb
