"""Calendar, time-of-day, and seasonal feature transformations."""

from __future__ import annotations

import math

import polars as pl


def add_calendar_features(
    lf: pl.LazyFrame | pl.DataFrame,
    interval_minutes: int = 15,
) -> pl.LazyFrame | pl.DataFrame:
    """
    Add leakage-free calendar and cyclical time features derived from interval start time.

    Because INTERVAL_END_TIME marks the end of each 15-minute window (e.g. 00:00 belongs to
    23:45-24:00 of the previous day), calendar features are derived from
    interval_start = INTERVAL_END_TIME - interval_minutes.
    """
    start_expr = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)
    slot_expr = (start_expr.dt.hour().cast(pl.Int16) * 4) + (start_expr.dt.minute().cast(pl.Int16) // 15)
    dow_expr = start_expr.dt.weekday().cast(pl.Int8)  # 1=Mon .. 7=Sun in Polars
    month_expr = start_expr.dt.month().cast(pl.Int8)
    day_expr = start_expr.dt.day().cast(pl.Int8)
    doy_expr = start_expr.dt.ordinal_day().cast(pl.Int16)

    # Odisha climate seasons: Winter (12-2), Summer (3-5), Monsoon (6-9), Post-Monsoon (10-11)
    season_expr = (
        pl.when(month_expr.is_in([12, 1, 2]))
        .then(pl.lit(0, dtype=pl.Int8))
        .when(month_expr.is_in([3, 4, 5]))
        .then(pl.lit(1, dtype=pl.Int8))
        .when(month_expr.is_in([6, 7, 8, 9]))
        .then(pl.lit(2, dtype=pl.Int8))
        .otherwise(pl.lit(3, dtype=pl.Int8))
    )

    # Verified recurring fixed-date statutory national holidays in India (Jan 26, Aug 15, Oct 2, Dec 25)
    fixed_holiday_expr = (
        ((month_expr == 1) & (day_expr == 26))
        | ((month_expr == 8) & (day_expr == 15))
        | ((month_expr == 10) & (day_expr == 2))
        | ((month_expr == 12) & (day_expr == 25))
    ).cast(pl.Int8)

    two_pi = 2.0 * math.pi
    return lf.with_columns(
        start_expr.alias("interval_start_time"),
        start_expr.dt.hour().cast(pl.Int8).alias("hour"),
        start_expr.dt.minute().cast(pl.Int8).alias("minute"),
        slot_expr.alias("slot_15m"),
        day_expr.alias("day_of_month"),
        dow_expr.alias("day_of_week"),
        (dow_expr >= 6).cast(pl.Int8).alias("is_weekend"),
        (dow_expr == 7).cast(pl.Int8).alias("is_sunday"),
        fixed_holiday_expr.alias("is_fixed_national_holiday"),
        month_expr.alias("month"),
        ((month_expr - 1) // 3 + 1).cast(pl.Int8).alias("quarter"),
        doy_expr.alias("day_of_year"),
        season_expr.alias("season_code"),
        (slot_expr.cast(pl.Float64) * (two_pi / 96.0)).sin().alias("slot_sin"),
        (slot_expr.cast(pl.Float64) * (two_pi / 96.0)).cos().alias("slot_cos"),
        (dow_expr.cast(pl.Float64) * (two_pi / 7.0)).sin().alias("dow_sin"),
        (dow_expr.cast(pl.Float64) * (two_pi / 7.0)).cos().alias("dow_cos"),
        (doy_expr.cast(pl.Float64) * (two_pi / 365.25)).sin().alias("doy_sin"),
        (doy_expr.cast(pl.Float64) * (two_pi / 365.25)).cos().alias("doy_cos"),
    )
