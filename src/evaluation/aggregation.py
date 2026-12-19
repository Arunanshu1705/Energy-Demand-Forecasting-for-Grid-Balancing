"""Hierarchy aggregation consistency (substation, division, circle, grid) and operational metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import polars as pl

from src.data.loader import TARGET_COLUMN
from src.evaluation.metrics import compute_bias, compute_mae, compute_rmse, compute_wape
from src.evaluation.protocols import DEFAULT_PEAK_HOURS_IST


def evaluate_hierarchical_aggregation(
    eval_df: pl.DataFrame,
    preds_df: pl.DataFrame,
    master_df: pl.DataFrame,
    split_label: str,
    model_name: str,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    interval_minutes: int = 15,
    target_col: str = TARGET_COLUMN,
    pred_col: str = "pred_kwh_import",
) -> dict[str, Any]:
    """
    Aggregate feeder-level 15-minute energy predictions (kWh) to substation, division,
    circle, and grid-total levels, verifying additivity and reporting peak/daily accuracy.

    All energy totals are strictly 15-minute interval kWh or daily kWh (never mislabeled as kW/MW).
    """
    joined = (
        eval_df.select(["METER_CODE", "INTERVAL_END_TIME", target_col])
        .join(preds_df.select(["METER_CODE", "INTERVAL_END_TIME", pred_col]), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
        .join(master_df.select(["METER_CODE", "circle", "division", "substation"]).unique(subset=["METER_CODE"]), on="METER_CODE", how="left")
    )
    if joined.height != eval_df.height:
        raise ValueError(f"Aggregation join mismatch: expected {eval_df.height}, got {joined.height}")

    total_feeder_pred_kwh = float(joined[pred_col].sum())
    total_feeder_actual_kwh = float(joined[target_col].sum())

    start_ts = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)
    joined = joined.with_columns(
        start_ts.dt.date().alias("interval_date"),
        start_ts.dt.hour().alias("hour"),
        ((start_ts.dt.hour().cast(pl.Int16) * 4) + (start_ts.dt.minute().cast(pl.Int16) // 15)).alias("slot_15m"),
    )

    level_rows: list[dict[str, Any]] = []
    additivity_checks: dict[str, float] = {}

    for level_name, group_keys in [
        ("substation", ["substation", "INTERVAL_END_TIME"]),
        ("division", ["division", "INTERVAL_END_TIME"]),
        ("circle", ["circle", "INTERVAL_END_TIME"]),
        ("grid_total", ["INTERVAL_END_TIME"]),
    ]:
        agg_df = joined.group_by(group_keys).agg(
            pl.col(target_col).sum().alias("actual_kwh"),
            pl.col(pred_col).sum().alias("pred_kwh"),
            pl.col("hour").first().alias("hour"),
        )
        sum_diff = abs(float(agg_df["pred_kwh"].sum()) - total_feeder_pred_kwh)
        additivity_checks[level_name] = round(sum_diff, 8)
        if sum_diff > 1e-2:
            raise AssertionError(f"Aggregation additivity failed at {level_name}: diff={sum_diff}")

        y_t = agg_df["actual_kwh"].to_numpy()
        y_p = agg_df["pred_kwh"].to_numpy()
        peak_df = agg_df.filter(pl.col("hour").is_in(list(peak_hours)))
        peak_w = compute_wape(peak_df["actual_kwh"].to_numpy(), peak_df["pred_kwh"].to_numpy()) if peak_df.height > 0 else None

        act_sum = float(np.sum(y_t))
        pred_sum = float(np.sum(y_p))
        level_rows.append(
            {
                "split": split_label,
                "model": model_name,
                "level": level_name,
                "n_series_intervals": agg_df.height,
                "unit": "kWh_per_15min_interval",
                "mean_interval_actual_kwh": round(float(np.mean(y_t)), 4),
                "mean_interval_pred_kwh": round(float(np.mean(y_p)), 4),
                "wape": round(compute_wape(y_t, y_p), 6),
                "mae_kwh": round(compute_mae(y_t, y_p), 4),
                "rmse_kwh": round(compute_rmse(y_t, y_p), 4),
                "bias_kwh": round(compute_bias(y_t, y_p), 4),
                "relative_bias_pct": round(((pred_sum - act_sum) / act_sum * 100.0) if act_sum else 0.0, 4),
                "peak_wape": round(peak_w, 6) if peak_w is not None else None,
            }
        )

    # Grid-level daily energy totals and daily peak 15-min kWh + peak timing accuracy
    grid_intervals = joined.group_by(["interval_date", "slot_15m"]).agg(
        pl.col(target_col).sum().alias("actual_kwh"),
        pl.col(pred_col).sum().alias("pred_kwh"),
    )
    daily_totals = (
        grid_intervals.group_by("interval_date")
        .agg(
            pl.col("actual_kwh").sum().alias("daily_actual_kwh"),
            pl.col("pred_kwh").sum().alias("daily_pred_kwh"),
            pl.col("actual_kwh").max().alias("daily_actual_peak_15m_kwh"),
            pl.col("pred_kwh").max().alias("daily_pred_peak_15m_kwh"),
            pl.col("slot_15m").sort_by("actual_kwh", descending=True).first().alias("actual_peak_slot"),
            pl.col("slot_15m").sort_by("pred_kwh", descending=True).first().alias("pred_peak_slot"),
        )
        .sort("interval_date")
    )

    # Circular 96-slot distance in 15-min steps
    slot_diff = np.abs(daily_totals["pred_peak_slot"].to_numpy() - daily_totals["actual_peak_slot"].to_numpy())
    circ_diff = np.minimum(slot_diff, 96 - slot_diff)

    daily_wape = compute_wape(daily_totals["daily_actual_kwh"].to_numpy(), daily_totals["daily_pred_kwh"].to_numpy())
    daily_peak_wape = compute_wape(
        daily_totals["daily_actual_peak_15m_kwh"].to_numpy(),
        daily_totals["daily_pred_peak_15m_kwh"].to_numpy(),
    )

    return {
        "split": split_label,
        "model": model_name,
        "total_actual_kwh": round(total_feeder_actual_kwh, 2),
        "total_pred_kwh": round(total_feeder_pred_kwh, 2),
        "additivity_max_abs_diff_kwh": additivity_checks,
        "aggregation_levels": level_rows,
        "grid_daily_summary": {
            "n_days": daily_totals.height,
            "daily_energy_wape": round(daily_wape, 6),
            "daily_peak_15m_energy_wape": round(daily_peak_wape, 6),
            "mean_peak_timing_abs_error_minutes": round(float(np.mean(circ_diff) * interval_minutes), 2),
            "within_60min_peak_timing_pct": round(float(np.mean(circ_diff <= 4) * 100.0), 2),
            "unit_note": "All energy quantities are 15-minute or daily kWh; not instantaneous kW/MW.",
        },
    }
