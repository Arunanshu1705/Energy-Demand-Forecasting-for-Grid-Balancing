"""Baseline 15-minute electricity demand forecasting models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import polars as pl

from src.data.loader import TARGET_COLUMN
from src.features.lags import add_exact_target_lags
from src.features.profiles import HierarchicalProfiles


class BaseBaselineModel(ABC):
    """Common interface for Phase 2 baseline forecasting models."""

    name: str

    @abstractmethod
    def fit(
        self,
        history: pl.DataFrame | pl.LazyFrame,
        interval_minutes: int = 15,
        profiles: HierarchicalProfiles | None = None,
    ) -> "BaseBaselineModel":
        """Fit baseline statistics strictly from training history."""

    @abstractmethod
    def predict(
        self,
        target_df: pl.DataFrame,
        history_df: pl.DataFrame | None = None,
        cutoff_time: datetime | None = None,
        interval_minutes: int = 15,
    ) -> pl.DataFrame:
        """Return predictions with schema (METER_CODE, INTERVAL_END_TIME, pred_kwh_import)."""


class _LagBaseline(BaseBaselineModel):
    """Shared implementation for exact timestamp lag baselines with hierarchical fallback."""

    def __init__(self, name: str, lag_steps: int) -> None:
        self.name = name
        self.lag_steps = lag_steps
        self.profiles: HierarchicalProfiles | None = None
        self.last_exact_lag_coverage_pct: float = 0.0

    def fit(
        self,
        history: pl.DataFrame | pl.LazyFrame,
        interval_minutes: int = 15,
        profiles: HierarchicalProfiles | None = None,
    ) -> "_LagBaseline":
        self.profiles = profiles or HierarchicalProfiles.fit(history, interval_minutes=interval_minutes)
        return self

    def predict(
        self,
        target_df: pl.DataFrame,
        history_df: pl.DataFrame | None = None,
        cutoff_time: datetime | None = None,
        interval_minutes: int = 15,
    ) -> pl.DataFrame:
        if self.profiles is None:
            raise RuntimeError(f"Model '{self.name}' must be fitted before calling predict().")

        with_prof = self.profiles.transform(target_df)
        lag_col = f"lag_{self.lag_steps}"

        if history_df is not None:
            with_lag = add_exact_target_lags(
                target_df=with_prof,
                history_df=history_df,
                lag_steps=(self.lag_steps,),
                interval_minutes=interval_minutes,
                cutoff_time=cutoff_time,
            )
            matched = int(with_lag[lag_col].is_not_null().sum())
            self.last_exact_lag_coverage_pct = round(matched * 100.0 / max(with_lag.height, 1), 2)
            pred_expr = pl.coalesce([pl.col(lag_col), pl.col("hierarchical_profile_kwh")])
        else:
            self.last_exact_lag_coverage_pct = 0.0
            with_lag = with_prof
            pred_expr = pl.col("hierarchical_profile_kwh")

        return with_lag.select(
            pl.col("METER_CODE"),
            pl.col("INTERVAL_END_TIME"),
            pred_expr.clip(lower_bound=0.0).cast(pl.Float64).alias("pred_kwh_import"),
        )


class PreviousWeekBaseline(_LagBaseline):
    """Same 15-minute slot from 7 days earlier (lag 672), with cold-start hierarchy fallback."""

    def __init__(self) -> None:
        super().__init__(name="prev_week_same_interval", lag_steps=672)


class Previous28DayBaseline(_LagBaseline):
    """Same 15-minute slot from 28 days earlier (lag 2688), matching Data Guide benchmark."""

    def __init__(self) -> None:
        super().__init__(name="prev_28d_same_interval", lag_steps=2688)


class HistoricalTodDowBaseline(BaseBaselineModel):
    """Historical feeder average for the same 15-minute slot and day of week."""

    def __init__(self) -> None:
        self.name = "hist_tod_dow_avg"
        self.profiles: HierarchicalProfiles | None = None

    def fit(
        self,
        history: pl.DataFrame | pl.LazyFrame,
        interval_minutes: int = 15,
        profiles: HierarchicalProfiles | None = None,
    ) -> "HistoricalTodDowBaseline":
        self.profiles = profiles or HierarchicalProfiles.fit(history, interval_minutes=interval_minutes)
        return self

    def predict(
        self,
        target_df: pl.DataFrame,
        history_df: pl.DataFrame | None = None,
        cutoff_time: datetime | None = None,
        interval_minutes: int = 15,
    ) -> pl.DataFrame:
        if self.profiles is None:
            raise RuntimeError(f"Model '{self.name}' must be fitted before calling predict().")

        with_prof = self.profiles.transform(target_df)
        return with_prof.select(
            pl.col("METER_CODE"),
            pl.col("INTERVAL_END_TIME"),
            pl.col("hierarchical_profile_kwh").clip(lower_bound=0.0).cast(pl.Float64).alias("pred_kwh_import"),
        )


class FeederSeasonalProfileBaseline(BaseBaselineModel):
    """Feeder-level seasonal + weekend/weekday + 15-minute slot profile with hierarchical fallback."""

    def __init__(self) -> None:
        self.name = "feeder_seasonal_profile"
        self.profiles: HierarchicalProfiles | None = None
        self.feeder_season_slot_wknd: pl.DataFrame | None = None
        self.feeder_season_slot: pl.DataFrame | None = None
        self.feeder_slot_wknd: pl.DataFrame | None = None
        self.substation_season_slot: pl.DataFrame | None = None

    def fit(
        self,
        history: pl.DataFrame | pl.LazyFrame,
        interval_minutes: int = 15,
        profiles: HierarchicalProfiles | None = None,
    ) -> "FeederSeasonalProfileBaseline":
        self.profiles = profiles or HierarchicalProfiles.fit(history, interval_minutes=interval_minutes)
        lf = history.lazy() if isinstance(history, pl.DataFrame) else history

        start_expr = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)
        slot_expr = (start_expr.dt.hour().cast(pl.Int16) * 4) + (start_expr.dt.minute().cast(pl.Int16) // 15)
        dow_expr = start_expr.dt.weekday().cast(pl.Int8)
        month_expr = start_expr.dt.month().cast(pl.Int8)
        season_expr = (
            pl.when(month_expr.is_in([12, 1, 2]))
            .then(pl.lit(0, dtype=pl.Int8))
            .when(month_expr.is_in([3, 4, 5]))
            .then(pl.lit(1, dtype=pl.Int8))
            .when(month_expr.is_in([6, 7, 8, 9]))
            .then(pl.lit(2, dtype=pl.Int8))
            .otherwise(pl.lit(3, dtype=pl.Int8))
        )

        enriched = (
            lf.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN, "substation"])
            .filter(pl.col(TARGET_COLUMN).is_not_null())
            .with_columns(
                slot_expr.alias("slot_15m"),
                (dow_expr >= 6).cast(pl.Int8).alias("is_weekend"),
                season_expr.alias("season_code"),
            )
        )

        self.feeder_season_slot_wknd = (
            enriched.group_by(["METER_CODE", "season_code", "slot_15m", "is_weekend"])
            .agg(pl.col(TARGET_COLUMN).mean().alias("prof_feeder_season_slot_wknd"))
            .collect(engine="streaming")
        )
        self.feeder_season_slot = (
            enriched.group_by(["METER_CODE", "season_code", "slot_15m"])
            .agg(pl.col(TARGET_COLUMN).mean().alias("prof_feeder_season_slot"))
            .collect(engine="streaming")
        )
        self.feeder_slot_wknd = (
            enriched.group_by(["METER_CODE", "slot_15m", "is_weekend"])
            .agg(pl.col(TARGET_COLUMN).mean().alias("prof_feeder_slot_wknd"))
            .collect(engine="streaming")
        )
        self.substation_season_slot = (
            enriched.group_by(["substation", "season_code", "slot_15m"])
            .agg(pl.col(TARGET_COLUMN).mean().alias("prof_substation_season_slot"))
            .collect(engine="streaming")
        )
        return self

    def predict(
        self,
        target_df: pl.DataFrame,
        history_df: pl.DataFrame | None = None,
        cutoff_time: datetime | None = None,
        interval_minutes: int = 15,
    ) -> pl.DataFrame:
        if self.profiles is None:
            raise RuntimeError(f"Model '{self.name}' must be fitted before calling predict().")

        df = self.profiles.transform(target_df)
        df = (
            df.join(self.feeder_season_slot_wknd, on=["METER_CODE", "season_code", "slot_15m", "is_weekend"], how="left")
            .join(self.feeder_season_slot, on=["METER_CODE", "season_code", "slot_15m"], how="left")
            .join(self.feeder_slot_wknd, on=["METER_CODE", "slot_15m", "is_weekend"], how="left")
            .join(self.substation_season_slot, on=["substation", "season_code", "slot_15m"], how="left")
        )

        pred_expr = pl.coalesce(
            [
                pl.col("prof_feeder_season_slot_wknd"),
                pl.col("prof_feeder_season_slot"),
                pl.col("prof_feeder_slot_wknd"),
                pl.col("prof_substation_season_slot"),
                pl.col("hierarchical_profile_kwh"),
            ]
        )

        return df.select(
            pl.col("METER_CODE"),
            pl.col("INTERVAL_END_TIME"),
            pred_expr.clip(lower_bound=0.0).cast(pl.Float64).alias("pred_kwh_import"),
        )


def build_all_baselines() -> list[BaseBaselineModel]:
    """Instantiate all four required Phase 2 baseline models."""
    return [
        PreviousWeekBaseline(),
        Previous28DayBaseline(),
        HistoricalTodDowBaseline(),
        FeederSeasonalProfileBaseline(),
    ]
