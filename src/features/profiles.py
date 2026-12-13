"""Historical feeder and grid-hierarchy consumption profile builders (cold-start safe)."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from src.data.loader import TARGET_COLUMN
from src.features.calendar import add_calendar_features


def _minimal_profile_keys_lf(
    lf: pl.LazyFrame,
    interval_minutes: int,
    target_col: str,
) -> pl.LazyFrame:
    """Derive only slot_15m and day_of_week on a LazyFrame to keep 35M+ row aggregations compact."""
    start_expr = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)
    slot_expr = (start_expr.dt.hour().cast(pl.Int16) * 4) + (start_expr.dt.minute().cast(pl.Int16) // 15)
    dow_expr = start_expr.dt.weekday().cast(pl.Int8)
    return lf.filter(pl.col(target_col).is_not_null()).with_columns(
        slot_expr.alias("slot_15m"),
        dow_expr.alias("day_of_week"),
    )


@dataclass
class HierarchicalProfiles:
    """Historical consumption profiles fitted strictly on training/known history."""

    feeder_stats: pl.DataFrame
    feeder_slot_dow: pl.DataFrame
    feeder_slot: pl.DataFrame
    substation_slot_dow: pl.DataFrame
    division_slot_dow: pl.DataFrame
    circle_slot: pl.DataFrame
    global_slot: pl.DataFrame
    global_mean: float

    @classmethod
    def fit(
        cls,
        history: pl.DataFrame | pl.LazyFrame,
        interval_minutes: int = 15,
        target_col: str = TARGET_COLUMN,
    ) -> "HierarchicalProfiles":
        """Fit hierarchical consumption profiles from historical observations joined with feeder_master."""
        lf = history.lazy() if isinstance(history, pl.DataFrame) else history
        schema_names = set(lf.collect_schema().names())
        required = {"METER_CODE", "INTERVAL_END_TIME", target_col, "circle", "division", "substation"}
        missing = required - schema_names
        if missing:
            raise ValueError(f"history missing required columns for profile fitting: {sorted(missing)}")

        enriched = _minimal_profile_keys_lf(
            lf.select(["METER_CODE", "INTERVAL_END_TIME", target_col, "circle", "division", "substation"]),
            interval_minutes=interval_minutes,
            target_col=target_col,
        )

        global_mean_df = enriched.select(pl.col(target_col).mean().alias("gmean")).collect(engine="streaming")
        global_mean = float(global_mean_df["gmean"][0] or 0.0)

        feeder_stats = (
            enriched.group_by("METER_CODE")
            .agg(
                pl.col(target_col).mean().alias("feeder_hist_mean"),
                pl.col(target_col).median().alias("feeder_hist_median"),
                pl.col(target_col).std().fill_null(0.0).alias("feeder_hist_std"),
                pl.col(target_col).quantile(0.95).alias("feeder_hist_p95"),
                (pl.col(target_col) == 0).mean().alias("feeder_zero_rate"),
                pl.len().alias("feeder_hist_count"),
            )
            .collect(engine="streaming")
        )

        feeder_slot_dow = (
            enriched.group_by(["METER_CODE", "slot_15m", "day_of_week"])
            .agg(
                pl.col(target_col).mean().alias("prof_feeder_slot_dow_mean"),
                pl.len().alias("prof_feeder_slot_dow_n"),
            )
            .collect(engine="streaming")
        )
        feeder_slot = (
            enriched.group_by(["METER_CODE", "slot_15m"])
            .agg(pl.col(target_col).mean().alias("prof_feeder_slot_mean"))
            .collect(engine="streaming")
        )
        substation_slot_dow = (
            enriched.group_by(["substation", "slot_15m", "day_of_week"])
            .agg(pl.col(target_col).mean().alias("prof_substation_slot_dow_mean"))
            .collect(engine="streaming")
        )
        division_slot_dow = (
            enriched.group_by(["division", "slot_15m", "day_of_week"])
            .agg(pl.col(target_col).mean().alias("prof_division_slot_dow_mean"))
            .collect(engine="streaming")
        )
        circle_slot = (
            enriched.group_by(["circle", "slot_15m"])
            .agg(pl.col(target_col).mean().alias("prof_circle_slot_mean"))
            .collect(engine="streaming")
        )
        global_slot = (
            enriched.group_by("slot_15m")
            .agg(pl.col(target_col).mean().alias("prof_global_slot_mean"))
            .collect(engine="streaming")
        )

        return cls(
            feeder_stats=feeder_stats,
            feeder_slot_dow=feeder_slot_dow,
            feeder_slot=feeder_slot,
            substation_slot_dow=substation_slot_dow,
            division_slot_dow=division_slot_dow,
            circle_slot=circle_slot,
            global_slot=global_slot,
            global_mean=global_mean,
        )

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Attach fitted hierarchical profile features and cold-start indicator to target rows."""
        if "slot_15m" not in df.columns or "day_of_week" not in df.columns:
            df = add_calendar_features(df)

        out = (
            df.join(self.feeder_stats, on="METER_CODE", how="left")
            .join(self.feeder_slot_dow, on=["METER_CODE", "slot_15m", "day_of_week"], how="left")
            .join(self.feeder_slot, on=["METER_CODE", "slot_15m"], how="left")
            .join(self.substation_slot_dow, on=["substation", "slot_15m", "day_of_week"], how="left")
            .join(self.division_slot_dow, on=["division", "slot_15m", "day_of_week"], how="left")
            .join(self.circle_slot, on=["circle", "slot_15m"], how="left")
            .join(self.global_slot, on="slot_15m", how="left")
        )

        out = out.with_columns(
            pl.col("feeder_hist_count").is_null().cast(pl.Int8).alias("is_cold_start_feeder"),
            pl.coalesce(
                [
                    pl.col("prof_feeder_slot_dow_mean"),
                    pl.col("prof_feeder_slot_mean"),
                    pl.col("prof_substation_slot_dow_mean"),
                    pl.col("prof_division_slot_dow_mean"),
                    pl.col("prof_circle_slot_mean"),
                    pl.col("prof_global_slot_mean"),
                    pl.lit(self.global_mean),
                ]
            ).alias("hierarchical_profile_kwh"),
        )
        return out
