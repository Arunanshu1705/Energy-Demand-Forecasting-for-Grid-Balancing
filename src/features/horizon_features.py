"""Horizon-aware, multi-window, recency-weighted, and recursive lag features for Phase 4."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Sequence

import numpy as np
import polars as pl

from src.data.loader import TARGET_COLUMN
from src.features.calendar import add_calendar_features
from src.features.lags import add_exact_target_lags
from src.features.pipeline import WITHHELD_TEST_MEASUREMENT_COLUMNS
from src.features.profiles import HierarchicalProfiles

CALENDAR_FEATURES: tuple[str, ...] = (
    "slot_15m",
    "hour",
    "minute",
    "day_of_month",
    "day_of_week",
    "is_weekend",
    "is_sunday",
    "is_fixed_national_holiday",
    "month",
    "quarter",
    "day_of_year",
    "season_code",
    "slot_sin",
    "slot_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
)

HORIZON_FEATURES: tuple[str, ...] = (
    "horizon_steps",
    "horizon_hours",
    "horizon_days",
    "horizon_week",
)

RECENT_PROFILE_FEATURES: tuple[str, ...] = (
    "hist_mean",
    "hist_median",
    "hist_std",
    "hist_p95",
    "hist_zero_rate",
    "recent_7d_mean",
    "recent_7d_std",
    "recent_28d_mean",
    "recent_28d_median",
    "recent_28d_std",
    "recent_28d_p90",
    "recent_28d_p95",
    "recent_60d_mean",
    "recent_60d_std",
    "recent_60d_p95",
    "recent_28d_slot_mean",
    "recent_28d_slot_dow_mean",
    "recent_60d_slot_mean",
    "recent_60d_slot_dow_mean",
    "trend_7d_vs_28d",
    "trend_28d_vs_60d",
    "diurnal_lift_60d",
    "best_feeder_profile_kwh",
    "hierarchical_profile_kwh",
    "prof_substation_slot_dow_mean",
    "prof_division_slot_dow_mean",
    "prof_circle_slot_mean",
    "prof_global_slot_mean",
    "substation_60d_slot_dow_mean",
    "division_60d_slot_dow_mean",
    "circle_60d_slot_mean",
    "global_60d_slot_mean",
    "is_cold_start_feeder",
)

RECENCY_WEIGHTED_FEATURES: tuple[str, ...] = (
    "recency_feeder_mean",
    "recency_slot_mean",
    "recency_slot_dow_mean",
    "recency_vs_hist_ratio",
    "recency_profile_kwh",
)

SEASONAL_OCT25_FEATURES: tuple[str, ...] = (
    "oct2025_feeder_mean",
    "oct2025_feeder_p95",
    "oct2025_feeder_slot_mean",
    "oct2025_substation_slot_mean",
)

METADATA_CAT_FEATURES: tuple[str, ...] = (
    "circle_idx",
    "division_idx",
    "substation_idx",
)

MULTIPLYING_FACTOR_FEATURES: tuple[str, ...] = (
    "multiplying_factor",
    "log_multiplying_factor",
    "mf_scaled_substation_pred",
)

LAG_FEATURES_PROTOCOL_B_DIRECT: tuple[str, ...] = (
    "lag_672",
    "lag_2688",
    "lag_672_is_missing",
    "lag_2688_is_missing",
)

LAG_FEATURES_ALL: tuple[str, ...] = (
    "lag_1",
    "lag_4",
    "lag_96",
    "lag_672",
    "lag_2688",
    "lag_1_is_missing",
    "lag_4_is_missing",
    "lag_96_is_missing",
    "lag_672_is_missing",
    "lag_2688_is_missing",
)


def get_feature_columns(
    include_calendar: bool = True,
    include_horizon: bool = True,
    include_recent_profiles: bool = True,
    include_recency: bool = True,
    include_oct25: bool = True,
    include_metadata_cats: bool = True,
    include_multiplying_factor: bool = True,
    lag_mode: str = "direct_precutoff",
) -> list[str]:
    """Return ordered, deterministic list of feature columns for a given experiment configuration."""
    cols: list[str] = []
    if include_calendar:
        cols.extend(CALENDAR_FEATURES)
    if include_horizon:
        cols.extend(HORIZON_FEATURES)
    if include_recent_profiles:
        cols.extend(RECENT_PROFILE_FEATURES)
    if include_recency:
        cols.extend(RECENCY_WEIGHTED_FEATURES)
    if include_oct25:
        cols.extend(SEASONAL_OCT25_FEATURES)
    if include_metadata_cats:
        cols.extend(METADATA_CAT_FEATURES)
    if include_multiplying_factor:
        cols.extend(MULTIPLYING_FACTOR_FEATURES)
    if lag_mode == "direct_precutoff":
        cols.extend(LAG_FEATURES_PROTOCOL_B_DIRECT)
    elif lag_mode == "all_lags":
        cols.extend(LAG_FEATURES_ALL)
    elif lag_mode == "day_ahead_lags":
        cols.extend(["lag_96", "lag_672", "lag_2688", "lag_96_is_missing", "lag_672_is_missing", "lag_2688_is_missing"])
    elif lag_mode == "none":
        pass
    else:
        raise ValueError(f"Unsupported lag_mode: {lag_mode}")

    # Safety check: never allow withheld contemporaneous electrical columns
    forbidden = set(cols) & WITHHELD_TEST_MEASUREMENT_COLUMNS
    if forbidden:
        raise AssertionError(f"Forbidden withheld columns leaked into feature list: {sorted(forbidden)}")
    return cols


def add_horizon_features(
    df: pl.DataFrame,
    cutoff_time: datetime,
    interval_minutes: int = 15,
) -> pl.DataFrame:
    """Add deterministic forecast horizon features relative to a fixed cutoff timestamp."""
    step_seconds = float(interval_minutes * 60)
    steps_expr = (
        (pl.col("INTERVAL_END_TIME") - pl.lit(cutoff_time)).dt.total_seconds().cast(pl.Float64) / step_seconds
    ).clip(lower_bound=1.0)
    hours_expr = steps_expr * (interval_minutes / 60.0)
    days_expr = hours_expr / 24.0
    week_expr = ((days_expr - 1e-6) // 7.0).clip(0.0, 4.0).cast(pl.Int8)

    return df.with_columns(
        steps_expr.cast(pl.Float32).alias("horizon_steps"),
        hours_expr.cast(pl.Float32).alias("horizon_hours"),
        days_expr.cast(pl.Float32).alias("horizon_days"),
        week_expr.alias("horizon_week"),
    )


def compute_recency_sample_weights(
    timestamps: pl.Series,
    cutoff_time: datetime,
    half_life_days: float = 45.0,
    min_weight: float = 0.05,
) -> np.ndarray:
    """
    Compute exponential recency training weights relative to a fixed cutoff_time.

    Raises ValueError if any training timestamp exceeds cutoff_time.
    """
    if half_life_days <= 0.0:
        raise ValueError(f"half_life_days must be positive; got {half_life_days}")
    if timestamps.is_empty():
        return np.empty(0, dtype=np.float32)

    max_ts = timestamps.max()
    if max_ts is not None and max_ts > cutoff_time:
        raise ValueError(f"Recency weighting leakage detected: max timestamp {max_ts} > cutoff {cutoff_time}")

    days_before = (
        pl.DataFrame({"ts": timestamps})
        .select(((pl.lit(cutoff_time) - pl.col("ts")).dt.total_seconds() / 86400.0).clip(lower_bound=0.0).alias("d"))["d"]
        .to_numpy()
    )
    weights = np.exp(-days_before / float(half_life_days))
    weights = np.clip(weights, float(min_weight), 1.0).astype(np.float32)
    # Normalize around mean 1.0 so learning rate / regularization scale stays consistent
    mean_w = float(np.mean(weights)) or 1.0
    return (weights / mean_w).astype(np.float32)


def add_cutoff_safe_lags_and_flags(
    target_df: pl.DataFrame,
    history_df: pl.DataFrame | None,
    lag_steps: Sequence[int] = (1, 4, 96, 672, 2688),
    interval_minutes: int = 15,
    cutoff_time: datetime | None = None,
    target_col: str = TARGET_COLUMN,
) -> pl.DataFrame:
    """
    Attach exact target lags strictly from history <= cutoff_time (if provided) and
    add explicit missing-lag indicator flags. Preserves nulls without zero-filling.
    """
    if history_df is None or history_df.is_empty():
        out = target_df.with_columns(
            *[pl.lit(None, dtype=pl.Float32).alias(f"lag_{s}") for s in lag_steps],
            *[pl.lit(1, dtype=pl.Int8).alias(f"lag_{s}_is_missing") for s in lag_steps],
        )
        return out

    out = add_exact_target_lags(
        target_df=target_df,
        history_df=history_df,
        lag_steps=lag_steps,
        interval_minutes=interval_minutes,
        cutoff_time=cutoff_time,
        target_col=target_col,
    )
    cast_and_flags: list[pl.Expr] = []
    for s in lag_steps:
        c = f"lag_{s}"
        cast_and_flags.append(pl.col(c).cast(pl.Float32).alias(c))
        cast_and_flags.append(pl.col(c).is_null().cast(pl.Int8).alias(f"{c}_is_missing"))
    return out.with_columns(cast_and_flags)


@dataclass
class CategoryEncoder:
    """Deterministic string-to-integer encoder for feeder metadata categoricals."""

    mappings: dict[str, dict[str, int]]

    @classmethod
    def fit(cls, master_df: pl.DataFrame, cols: Sequence[str] = ("circle", "division", "substation")) -> "CategoryEncoder":
        mappings: dict[str, dict[str, int]] = {}
        for c in cols:
            vals = sorted(str(v) for v in master_df[c].drop_nulls().unique().to_list())
            mappings[c] = {v: i + 1 for i, v in enumerate(vals)}  # 0 reserved for unseen
        return cls(mappings=mappings)

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        exprs: list[pl.Expr] = []
        for col, mp in self.mappings.items():
            if col in df.columns:
                exprs.append(
                    pl.col(col)
                    .cast(pl.String)
                    .replace_strict(mp, default=0, return_dtype=pl.Int32)
                    .alias(f"{col}_idx")
                )
            else:
                exprs.append(pl.lit(0, dtype=pl.Int32).alias(f"{col}_idx"))
        return df.with_columns(exprs)


@dataclass
class FeederHistorySnapshots:
    """
    Strictly pre-cutoff feeder and grid-hierarchy historical snapshots.

    All statistics are computed from observations with INTERVAL_END_TIME <= cutoff_time.
    """

    cutoff_time: datetime
    interval_minutes: int
    master_df: pl.DataFrame
    category_encoder: CategoryEncoder
    base_profiles: HierarchicalProfiles
    feeder_multiwindow: pl.DataFrame
    recent_28d_slot: pl.DataFrame
    recent_28d_slot_dow: pl.DataFrame
    recent_60d_slot: pl.DataFrame
    recent_60d_slot_dow: pl.DataFrame
    recency_feeder: pl.DataFrame
    recency_slot: pl.DataFrame
    recency_slot_dow: pl.DataFrame
    substation_60d_slot_dow: pl.DataFrame
    substation_60d_slot_stats: pl.DataFrame
    substation_60d_meta: pl.DataFrame
    division_60d_slot_dow: pl.DataFrame
    division_60d_slot_stats: pl.DataFrame
    circle_60d_slot: pl.DataFrame
    global_60d_slot: pl.DataFrame
    substation_mf_slot: pl.DataFrame
    oct25_feeder: pl.DataFrame | None
    oct25_feeder_slot: pl.DataFrame | None
    oct25_substation_slot: pl.DataFrame | None

    @classmethod
    def fit(
        cls,
        history: pl.DataFrame | pl.LazyFrame,
        master_df: pl.DataFrame,
        cutoff_time: datetime,
        oct25_history: pl.DataFrame | pl.LazyFrame | None = None,
        interval_minutes: int = 15,
        recency_half_life_days: float = 21.0,
        max_lookback_days: int = 90,
        target_col: str = TARGET_COLUMN,
        category_encoder: CategoryEncoder | None = None,
    ) -> "FeederHistorySnapshots":
        """Fit all pre-cutoff feeder, recency, seasonal, and hierarchy tables lazily."""
        lf = history.lazy() if isinstance(history, pl.DataFrame) else history
        schema_names = set(lf.collect_schema().names())

        select_cols = ["METER_CODE", "INTERVAL_END_TIME", target_col]
        lf = lf.select(select_cols).filter(
            (pl.col("INTERVAL_END_TIME") <= cutoff_time) & pl.col(target_col).is_not_null()
        )

        # Ensure metadata comes cleanly from feeder_master
        master_clean = master_df.select(["METER_CODE", "circle", "division", "substation", "multiplying_factor"]).unique(
            subset=["METER_CODE"]
        )
        lf = lf.join(master_clean.lazy(), on="METER_CODE", how="left")

        start_expr = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)
        slot_expr = (start_expr.dt.hour().cast(pl.Int16) * 4) + (start_expr.dt.minute().cast(pl.Int16) // 15)
        dow_expr = start_expr.dt.weekday().cast(pl.Int8)
        enriched = lf.with_columns(
            slot_expr.alias("slot_15m"),
            dow_expr.alias("day_of_week"),
        )

        # Full pre-cutoff hierarchy profiles
        base_profiles = HierarchicalProfiles.fit(enriched, interval_minutes=interval_minutes, target_col=target_col)

        t_7d = cutoff_time - timedelta(days=7)
        t_28d = cutoff_time - timedelta(days=28)
        t_60d = cutoff_time - timedelta(days=60)
        t_lookback = cutoff_time - timedelta(days=max_lookback_days)

        # Multi-window per-feeder statistics
        hist_stats = base_profiles.feeder_stats.rename(
            {
                "feeder_hist_mean": "hist_mean",
                "feeder_hist_median": "hist_median",
                "feeder_hist_std": "hist_std",
                "feeder_hist_p95": "hist_p95",
                "feeder_zero_rate": "hist_zero_rate",
                "feeder_hist_count": "hist_count",
            }
        )

        r7 = (
            enriched.filter(pl.col("INTERVAL_END_TIME") > t_7d)
            .group_by("METER_CODE")
            .agg(
                pl.col(target_col).mean().alias("recent_7d_mean"),
                pl.col(target_col).std().fill_null(0.0).alias("recent_7d_std"),
            )
            .collect(engine="streaming")
        )
        r28 = (
            enriched.filter(pl.col("INTERVAL_END_TIME") > t_28d)
            .group_by("METER_CODE")
            .agg(
                pl.col(target_col).mean().alias("recent_28d_mean"),
                pl.col(target_col).median().alias("recent_28d_median"),
                pl.col(target_col).std().fill_null(0.0).alias("recent_28d_std"),
                pl.col(target_col).quantile(0.90).alias("recent_28d_p90"),
                pl.col(target_col).quantile(0.95).alias("recent_28d_p95"),
            )
            .collect(engine="streaming")
        )
        r60 = (
            enriched.filter(pl.col("INTERVAL_END_TIME") > t_60d)
            .group_by("METER_CODE")
            .agg(
                pl.col(target_col).mean().alias("recent_60d_mean"),
                pl.col(target_col).std().fill_null(0.0).alias("recent_60d_std"),
                pl.col(target_col).quantile(0.95).alias("recent_60d_p95"),
            )
            .collect(engine="streaming")
        )
        feeder_multiwindow = hist_stats.join(r7, on="METER_CODE", how="left").join(r28, on="METER_CODE", how="left").join(
            r60, on="METER_CODE", how="left"
        )

        # Recent 28d & 60d slot and slot*dow profiles
        e28 = enriched.filter(pl.col("INTERVAL_END_TIME") > t_28d)
        recent_28d_slot = (
            e28.group_by(["METER_CODE", "slot_15m"])
            .agg(pl.col(target_col).mean().alias("recent_28d_slot_mean"))
            .collect(engine="streaming")
        )
        recent_28d_slot_dow = (
            e28.group_by(["METER_CODE", "slot_15m", "day_of_week"])
            .agg(pl.col(target_col).mean().alias("recent_28d_slot_dow_mean"))
            .collect(engine="streaming")
        )

        e60 = enriched.filter(pl.col("INTERVAL_END_TIME") > t_60d)
        recent_60d_slot = (
            e60.group_by(["METER_CODE", "slot_15m"])
            .agg(pl.col(target_col).mean().alias("recent_60d_slot_mean"))
            .collect(engine="streaming")
        )
        recent_60d_slot_dow = (
            e60.group_by(["METER_CODE", "slot_15m", "day_of_week"])
            .agg(pl.col(target_col).mean().alias("recent_60d_slot_dow_mean"))
            .collect(engine="streaming")
        )

        # Recent 60d hierarchy fallbacks + substation median/dispersion + MF ratio per substation & slot
        substation_60d_slot_dow = (
            e60.group_by(["substation", "slot_15m", "day_of_week"])
            .agg(pl.col(target_col).mean().alias("substation_60d_slot_dow_mean"))
            .collect(engine="streaming")
        )
        substation_60d_slot_stats = (
            e60.group_by(["substation", "slot_15m"])
            .agg(
                pl.col(target_col).median().alias("substation_60d_slot_median"),
                pl.col(target_col).std().fill_null(0.0).alias("substation_60d_slot_std"),
            )
            .collect(engine="streaming")
        )
        substation_60d_meta = (
            e60.group_by("substation")
            .agg(
                pl.col("METER_CODE").n_unique().cast(pl.Float32).alias("substation_60d_feeder_count"),
                pl.col(target_col).median().alias("substation_60d_median"),
            )
            .collect(engine="streaming")
        )
        division_60d_slot_dow = (
            e60.group_by(["division", "slot_15m", "day_of_week"])
            .agg(pl.col(target_col).mean().alias("division_60d_slot_dow_mean"))
            .collect(engine="streaming")
        )
        division_60d_slot_stats = (
            e60.group_by(["division", "slot_15m"])
            .agg(pl.col(target_col).median().alias("division_60d_slot_median"))
            .collect(engine="streaming")
        )
        circle_60d_slot = (
            e60.group_by(["circle", "slot_15m"])
            .agg(pl.col(target_col).mean().alias("circle_60d_slot_mean"))
            .collect(engine="streaming")
        )
        global_60d_slot = (
            e60.group_by("slot_15m")
            .agg(pl.col(target_col).mean().alias("global_60d_slot_mean"))
            .collect(engine="streaming")
        )
        substation_mf_slot = (
            e60.filter(pl.col("multiplying_factor") > 0)
            .with_columns((pl.col(target_col) / pl.col("multiplying_factor").cast(pl.Float64)).alias("_kwh_per_mf"))
            .group_by(["substation", "slot_15m"])
            .agg(pl.col("_kwh_per_mf").mean().alias("substation_mf_ratio_slot"))
            .collect(engine="streaming")
        )

        # Recency-weighted averages over trailing max_lookback_days
        days_ago = ((pl.lit(cutoff_time) - pl.col("INTERVAL_END_TIME")).dt.total_seconds() / 86400.0).clip(lower_bound=0.0)
        rec_w = (-days_ago / float(recency_half_life_days)).exp()
        e_rec = enriched.filter(pl.col("INTERVAL_END_TIME") > t_lookback).with_columns(
            rec_w.alias("_w"),
            (pl.col(target_col) * rec_w).alias("_wkwh"),
        )
        recency_feeder = (
            e_rec.group_by("METER_CODE")
            .agg((pl.col("_wkwh").sum() / pl.col("_w").sum()).alias("recency_feeder_mean"))
            .collect(engine="streaming")
        )
        recency_slot = (
            e_rec.group_by(["METER_CODE", "slot_15m"])
            .agg((pl.col("_wkwh").sum() / pl.col("_w").sum()).alias("recency_slot_mean"))
            .collect(engine="streaming")
        )
        recency_slot_dow = (
            e_rec.group_by(["METER_CODE", "slot_15m", "day_of_week"])
            .agg((pl.col("_wkwh").sum() / pl.col("_w").sum()).alias("recency_slot_dow_mean"))
            .collect(engine="streaming")
        )

        # Prior-year October 2025 seasonal profile (strictly <= cutoff_time and >= 2025-11-01 cutoff)
        oct25_feeder = None
        oct25_feeder_slot = None
        oct25_substation_slot = None
        if oct25_history is not None and cutoff_time >= datetime(2025, 11, 1, 0, 0, 0):
            o_lf = oct25_history.lazy() if isinstance(oct25_history, pl.DataFrame) else oct25_history
            o_lf = (
                o_lf.select(["METER_CODE", "INTERVAL_END_TIME", target_col])
                .filter((pl.col("INTERVAL_END_TIME") <= cutoff_time) & pl.col(target_col).is_not_null())
                .join(master_clean.select(["METER_CODE", "substation"]).lazy(), on="METER_CODE", how="left")
                .with_columns(slot_expr.alias("slot_15m"))
            )
            oct25_feeder = (
                o_lf.group_by("METER_CODE")
                .agg(
                    pl.col(target_col).mean().alias("oct2025_feeder_mean"),
                    pl.col(target_col).quantile(0.95).alias("oct2025_feeder_p95"),
                )
                .collect(engine="streaming")
            )
            oct25_feeder_slot = (
                o_lf.group_by(["METER_CODE", "slot_15m"])
                .agg(pl.col(target_col).mean().alias("oct2025_feeder_slot_mean"))
                .collect(engine="streaming")
            )
            oct25_substation_slot = (
                o_lf.group_by(["substation", "slot_15m"])
                .agg(pl.col(target_col).mean().alias("oct2025_substation_slot_mean"))
                .collect(engine="streaming")
            )

        encoder = category_encoder or CategoryEncoder.fit(master_clean)
        return cls(
            cutoff_time=cutoff_time,
            interval_minutes=interval_minutes,
            master_df=master_clean,
            category_encoder=encoder,
            base_profiles=base_profiles,
            feeder_multiwindow=feeder_multiwindow,
            recent_28d_slot=recent_28d_slot,
            recent_28d_slot_dow=recent_28d_slot_dow,
            recent_60d_slot=recent_60d_slot,
            recent_60d_slot_dow=recent_60d_slot_dow,
            recency_feeder=recency_feeder,
            recency_slot=recency_slot,
            recency_slot_dow=recency_slot_dow,
            substation_60d_slot_dow=substation_60d_slot_dow,
            substation_60d_slot_stats=substation_60d_slot_stats,
            substation_60d_meta=substation_60d_meta,
            division_60d_slot_dow=division_60d_slot_dow,
            division_60d_slot_stats=division_60d_slot_stats,
            circle_60d_slot=circle_60d_slot,
            global_60d_slot=global_60d_slot,
            substation_mf_slot=substation_mf_slot,
            oct25_feeder=oct25_feeder,
            oct25_feeder_slot=oct25_feeder_slot,
            oct25_substation_slot=oct25_substation_slot,
        )

    def transform(
        self,
        target_df: pl.DataFrame,
        cutoff_time: datetime | None = None,
    ) -> pl.DataFrame:
        """Attach calendar, horizon, metadata, and strictly pre-cutoff snapshot features."""
        use_cutoff = cutoff_time or self.cutoff_time

        # Join feeder_master metadata cleanly if missing
        need_master = [c for c in ("circle", "division", "substation", "multiplying_factor") if c not in target_df.columns]
        df = target_df
        if need_master:
            df = df.join(self.master_df.select(["METER_CODE", *need_master]), on="METER_CODE", how="left")

        df = add_calendar_features(df, interval_minutes=self.interval_minutes)
        df = add_horizon_features(df, cutoff_time=use_cutoff, interval_minutes=self.interval_minutes)
        df = self.category_encoder.transform(df)
        df = self.base_profiles.transform(df)

        # Join multi-window, recent, recency-weighted, and hierarchy snapshots
        out = (
            df.join(self.feeder_multiwindow, on="METER_CODE", how="left")
            .join(self.recent_28d_slot, on=["METER_CODE", "slot_15m"], how="left")
            .join(self.recent_28d_slot_dow, on=["METER_CODE", "slot_15m", "day_of_week"], how="left")
            .join(self.recent_60d_slot, on=["METER_CODE", "slot_15m"], how="left")
            .join(self.recent_60d_slot_dow, on=["METER_CODE", "slot_15m", "day_of_week"], how="left")
            .join(self.recency_feeder, on="METER_CODE", how="left")
            .join(self.recency_slot, on=["METER_CODE", "slot_15m"], how="left")
            .join(self.recency_slot_dow, on=["METER_CODE", "slot_15m", "day_of_week"], how="left")
            .join(self.substation_60d_slot_dow, on=["substation", "slot_15m", "day_of_week"], how="left")
            .join(self.substation_60d_slot_stats, on=["substation", "slot_15m"], how="left")
            .join(self.substation_60d_meta, on="substation", how="left")
            .join(self.division_60d_slot_dow, on=["division", "slot_15m", "day_of_week"], how="left")
            .join(self.division_60d_slot_stats, on=["division", "slot_15m"], how="left")
            .join(self.circle_60d_slot, on=["circle", "slot_15m"], how="left")
            .join(self.global_60d_slot, on="slot_15m", how="left")
            .join(self.substation_mf_slot, on=["substation", "slot_15m"], how="left")
        )

        if self.oct25_feeder is not None:
            out = (
                out.join(self.oct25_feeder, on="METER_CODE", how="left")
                .join(self.oct25_feeder_slot, on=["METER_CODE", "slot_15m"], how="left")
                .join(self.oct25_substation_slot, on=["substation", "slot_15m"], how="left")
            )
        else:
            out = out.with_columns(
                pl.lit(None, dtype=pl.Float32).alias("oct2025_feeder_mean"),
                pl.lit(None, dtype=pl.Float32).alias("oct2025_feeder_p95"),
                pl.lit(None, dtype=pl.Float32).alias("oct2025_feeder_slot_mean"),
                pl.lit(None, dtype=pl.Float32).alias("oct2025_substation_slot_mean"),
            )

        # Derived momentum, diurnal lift, coalesced profiles, and MF scale features
        out = out.with_columns(
            (pl.col("recent_7d_mean") / (pl.col("recent_28d_mean") + 1e-3)).alias("trend_7d_vs_28d"),
            (pl.col("recent_28d_mean") / (pl.col("recent_60d_mean") + 1e-3)).alias("trend_28d_vs_60d"),
            (pl.col("recent_60d_slot_mean") / (pl.col("recent_60d_mean") + 1e-3)).alias("diurnal_lift_60d"),
            (pl.col("recency_feeder_mean") / (pl.col("hist_mean") + 1e-3)).alias("recency_vs_hist_ratio"),
            pl.coalesce(
                [
                    pl.col("recent_28d_slot_dow_mean"),
                    pl.col("recent_60d_slot_dow_mean"),
                    pl.col("recent_60d_slot_mean"),
                    pl.col("prof_feeder_slot_dow_mean"),
                    pl.col("prof_feeder_slot_mean"),
                    pl.col("substation_60d_slot_dow_mean"),
                    pl.col("division_60d_slot_dow_mean"),
                    pl.col("circle_60d_slot_mean"),
                    pl.col("global_60d_slot_mean"),
                    pl.col("hierarchical_profile_kwh"),
                ]
            ).alias("best_feeder_profile_kwh"),
            pl.coalesce(
                [
                    pl.col("recency_slot_dow_mean"),
                    pl.col("recency_slot_mean"),
                    pl.col("recency_feeder_mean"),
                    pl.col("substation_60d_slot_dow_mean"),
                    pl.col("division_60d_slot_dow_mean"),
                    pl.col("circle_60d_slot_mean"),
                    pl.col("global_60d_slot_mean"),
                    pl.col("hierarchical_profile_kwh"),
                ]
            ).alias("recency_profile_kwh"),
            pl.col("multiplying_factor").cast(pl.Float32).alias("multiplying_factor"),
            pl.col("multiplying_factor").cast(pl.Float64).clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_multiplying_factor"),
            (
                pl.col("substation_mf_ratio_slot") * pl.col("multiplying_factor").cast(pl.Float64)
            ).cast(pl.Float32).alias("mf_scaled_substation_pred"),
        )

        # Compact float64 profile/stat columns to float32 to conserve RAM
        float_cols = [
            c
            for c, dt in out.schema.items()
            if dt == pl.Float64 and c not in {TARGET_COLUMN, "INTERVAL_END_TIME"}
        ]
        if float_cols:
            out = out.with_columns([pl.col(c).cast(pl.Float32) for c in float_cols])
        return out


class RecursiveLagEngine:
    """
    Fast, leakage-free recursive multi-step lag engine on a 15-minute NumPy buffer.

    Supports both step-by-step (step_size=1) and day-ahead block (step_size=96) rollouts.
    """

    def __init__(
        self,
        lag_steps: Sequence[int] = (96, 672, 2688),
        interval_minutes: int = 15,
    ) -> None:
        self.lag_steps = tuple(int(s) for s in lag_steps)
        if not self.lag_steps or min(self.lag_steps) <= 0:
            raise ValueError(f"lag_steps must be positive; got {self.lag_steps}")
        self.interval_minutes = int(interval_minutes)

    def predict_recursive(
        self,
        base_features_df: pl.DataFrame,
        pre_cutoff_history_df: pl.DataFrame,
        cutoff_time: datetime,
        feature_cols: Sequence[str],
        predict_batch_fn: Callable[[np.ndarray], np.ndarray],
        step_size: int = 96,
        target_col: str = TARGET_COLUMN,
    ) -> pl.DataFrame:
        """
        Generate recursive fixed-origin predictions without exposing future actuals.

        Every lag step in `self.lag_steps` must be >= `step_size` so that all lag lookups
        within a block reference strictly earlier already-populated steps.
        """
        if step_size <= 0:
            raise ValueError(f"step_size must be positive; got {step_size}")
        if min(self.lag_steps) < step_size:
            raise ValueError(
                f"Recursive step_size={step_size} exceeds minimum lag_step={min(self.lag_steps)}; "
                "use step_size <= min(lag_steps)."
            )
        if base_features_df.is_empty():
            return pl.DataFrame(
                schema={
                    "METER_CODE": pl.String,
                    "INTERVAL_END_TIME": pl.Datetime("us"),
                    "pred_kwh_import": pl.Float64,
                }
            )

        max_lag = max(self.lag_steps)
        step_us = int(self.interval_minutes * 60 * 1_000_000)

        # Sort target rows chronologically per timestamp block for vectorized step assignment
        work = base_features_df.with_row_index("_orig_row_id").sort(["INTERVAL_END_TIME", "METER_CODE"])
        min_target_ts: datetime = work["INTERVAL_END_TIME"].min()
        max_target_ts: datetime = work["INTERVAL_END_TIME"].max()
        if min_target_ts <= cutoff_time:
            raise ValueError(f"Target timestamps must be strictly after cutoff_time ({cutoff_time}); got min={min_target_ts}")

        buf_start_ts = cutoff_time - timedelta(minutes=self.interval_minutes * max_lag)
        total_steps = int((max_target_ts - buf_start_ts).total_seconds() // (self.interval_minutes * 60)) + 1
        cutoff_idx = int((cutoff_time - buf_start_ts).total_seconds() // (self.interval_minutes * 60))

        meters = sorted(work["METER_CODE"].unique().to_list())
        meter_to_row = {m: i for i, m in enumerate(meters)}
        n_meters = len(meters)

        # Pre-allocate history buffer initialized to NaN (missing intervals remain NaN, never zero-filled)
        hist_buf = np.full((n_meters, total_steps), np.nan, dtype=np.float32)

        # Populate strictly <= cutoff_time actuals
        if pre_cutoff_history_df is not None and not pre_cutoff_history_df.is_empty():
            hist_filtered = (
                pre_cutoff_history_df.select(["METER_CODE", "INTERVAL_END_TIME", target_col])
                .filter(
                    (pl.col("INTERVAL_END_TIME") >= buf_start_ts)
                    & (pl.col("INTERVAL_END_TIME") <= cutoff_time)
                    & pl.col("METER_CODE").is_in(meters)
                    & pl.col(target_col).is_not_null()
                )
                .unique(subset=["METER_CODE", "INTERVAL_END_TIME"], keep="last")
            )
            if hist_filtered.height > 0:
                h_m = hist_filtered["METER_CODE"].replace_strict(meter_to_row, return_dtype=pl.Int32).to_numpy()
                # Compute exact integer index using Polars epoch difference to avoid timezone shifts
                h_idx = (
                    hist_filtered.select(
                        ((pl.col("INTERVAL_END_TIME") - pl.lit(buf_start_ts)).dt.total_microseconds() // step_us).alias("idx")
                    )["idx"]
                    .to_numpy()
                )
                h_vals = hist_filtered[target_col].to_numpy().astype(np.float32)
                valid_mask = (h_idx >= 0) & (h_idx <= cutoff_idx)
                hist_buf[h_m[valid_mask], h_idx[valid_mask]] = h_vals[valid_mask]

        # Build base matrix for non-lag columns and locate lag feature indices
        lag_col_names = {f"lag_{s}": s for s in self.lag_steps}
        lag_flag_names = {f"lag_{s}_is_missing": s for s in self.lag_steps}

        target_m_idx = work["METER_CODE"].replace_strict(meter_to_row, return_dtype=pl.Int32).to_numpy()
        target_t_idx = (
            work.select(((pl.col("INTERVAL_END_TIME") - pl.lit(buf_start_ts)).dt.total_microseconds() // step_us).alias("idx"))[
                "idx"
            ]
            .to_numpy()
        )

        # Ensure all requested feature columns exist in work (fill missing lag placeholders with NaN)
        missing_cols = [c for c in feature_cols if c not in work.columns]
        if missing_cols:
            work = work.with_columns([pl.lit(np.nan, dtype=pl.Float32).alias(c) for c in missing_cols])

        X_all = work.select([pl.col(c).cast(pl.Float32) for c in feature_cols]).to_numpy().astype(np.float32, copy=True)
        col_pos = {c: i for i, c in enumerate(feature_cols)}

        preds_sorted = np.empty(work.height, dtype=np.float64)

        # Group target rows by contiguous step blocks (since work is sorted by INTERVAL_END_TIME)
        block_ids = (target_t_idx - (cutoff_idx + 1)) // step_size
        unique_blocks, block_starts, block_counts = np.unique(block_ids, return_index=True, return_counts=True)

        for b_start, b_count in zip(block_starts, block_counts):
            b_end = b_start + b_count
            m_slice = target_m_idx[b_start:b_end]
            t_slice = target_t_idx[b_start:b_end]
            x_block = X_all[b_start:b_end]

            for col_name, step_lag in lag_col_names.items():
                if col_name in col_pos:
                    lag_vals = hist_buf[m_slice, t_slice - step_lag]
                    x_block[:, col_pos[col_name]] = lag_vals
                    flag_name = f"lag_{step_lag}_is_missing"
                    if flag_name in col_pos:
                        x_block[:, col_pos[flag_name]] = np.isnan(lag_vals).astype(np.float32)

            y_hat = np.clip(np.asarray(predict_batch_fn(x_block), dtype=np.float64), 0.0, None)
            preds_sorted[b_start:b_end] = y_hat
            hist_buf[m_slice, t_slice] = y_hat.astype(np.float32)

        return (
            work.select(["_orig_row_id", "METER_CODE", "INTERVAL_END_TIME"])
            .with_columns(pl.Series("pred_kwh_import", preds_sorted))
            .sort("_orig_row_id")
            .drop("_orig_row_id")
        )
