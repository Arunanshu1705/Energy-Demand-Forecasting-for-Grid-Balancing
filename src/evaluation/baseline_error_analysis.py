"""Phase 2 baseline error analysis, cold-start simulation, and Rolling vs Fixed-Origin protocol comparison."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from src.data.loader import TARGET_COLUMN, load_split_joined
from src.evaluation.metrics import evaluate_predictions
from src.features.calendar import add_calendar_features
from src.features.profiles import HierarchicalProfiles
from src.models.baselines import (
    FeederSeasonalProfileBaseline,
    HistoricalTodDowBaseline,
    Previous28DayBaseline,
    PreviousWeekBaseline,
)
from src.utils.config import PipelineConfig
from src.utils.logging import get_logger

logger = get_logger(__name__)


def analyze_phase2_per_feeder_errors(cfg: PipelineConfig) -> dict[str, Any]:
    """Read Phase 2 per-feeder evaluation outputs (read-only) and summarize error tiers."""
    phase2_dir = cfg.outputs_dir / "phase2"
    if not phase2_dir.exists():
        raise FileNotFoundError(f"Phase 2 outputs not found at {phase2_dir}")

    models = ["prev_week_same_interval", "prev_28d_same_interval", "hist_tod_dow_avg", "feeder_seasonal_profile"]
    splits = ["val_aug", "val_sep"]
    summaries: list[dict[str, Any]] = []
    tier_tables: dict[str, list[dict[str, Any]]] = {}
    worst_feeders: dict[str, list[dict[str, Any]]] = {}

    for split in splits:
        for model in models:
            path = phase2_dir / f"{model}_{split}_per_feeder.parquet"
            if not path.exists():
                continue
            df = pl.read_parquet(path).with_columns(
                (pl.col("actual_sum_kwh") / pl.col("n_obs")).alias("mean_actual_kwh")
            )
            valid = df.filter(pl.col("wape").is_not_null())
            w = valid["wape"]
            summaries.append(
                {
                    "split": split,
                    "model": model,
                    "n_feeders": df.height,
                    "n_zero_actual_feeders": int(df.filter(pl.col("wape").is_null()).height),
                    "p10_wape": round(float(w.quantile(0.10)), 4),
                    "p25_wape": round(float(w.quantile(0.25)), 4),
                    "median_wape": round(float(w.median()), 4),
                    "p75_wape": round(float(w.quantile(0.75)), 4),
                    "p90_wape": round(float(w.quantile(0.90)), 4),
                    "p99_wape": round(float(w.quantile(0.99)), 4),
                    "max_wape": round(float(w.max()), 4),
                }
            )

            # Tier breakdown for key comparison models
            tiered = valid.with_columns(
                pl.when(pl.col("mean_actual_kwh") < 0.25)
                .then(pl.lit("low (<0.25 kWh)"))
                .when(pl.col("mean_actual_kwh") < 1.50)
                .then(pl.lit("medium (0.25-1.5 kWh)"))
                .otherwise(pl.lit("high (>=1.5 kWh)"))
                .alias("load_tier")
            )
            tier_df = (
                tiered.group_by("load_tier")
                .agg(
                    pl.len().alias("feeders"),
                    pl.col("wape").median().alias("median_wape"),
                    pl.col("wape").quantile(0.90).alias("p90_wape"),
                    pl.col("bias").mean().alias("mean_bias"),
                    pl.col("actual_sum_kwh").sum().alias("total_actual_kwh"),
                )
                .sort("load_tier")
            )
            tier_tables[f"{model}_{split}"] = [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                for row in tier_df.to_dicts()
            ]

            worst = (
                valid.filter(pl.col("actual_sum_kwh") >= 50.0)
                .sort("wape", descending=True)
                .head(10)
                .select(["METER_CODE", "n_obs", "actual_sum_kwh", "pred_sum_kwh", "wape", "mae", "bias"])
            )
            worst_feeders[f"{model}_{split}"] = [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                for row in worst.to_dicts()
            ]

    return {
        "feeder_wape_quantiles": summaries,
        "load_tier_breakdown": tier_tables,
        "worst_feeders_min50kwh": worst_feeders,
    }


def evaluate_time_period_and_protocol_comparison(cfg: PipelineConfig) -> dict[str, Any]:
    """
    Evaluate:
    1. Hourly & weekday/weekend baseline errors on val_aug and val_sep.
    2. Rolling-lag vs Fixed-Origin full-month simulation on val_aug (cutoff = 2026-08-01 00:00:00).
    3. Cold-start simulation by masking 7 August feeders from training profiles.
    """
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    train_lf = load_split_joined(
        "train",
        columns=train_cols,
        join_master=True,
        sort_chronological=False,
        config=cfg,
        lazy=True,
    )
    shared_profiles = HierarchicalProfiles.fit(train_lf, interval_minutes=cfg.interval_minutes)

    prev_week = PreviousWeekBaseline().fit(train_lf, cfg.interval_minutes, profiles=shared_profiles)
    prev_28d = Previous28DayBaseline().fit(train_lf, cfg.interval_minutes, profiles=shared_profiles)
    tod_dow = HistoricalTodDowBaseline().fit(train_lf, cfg.interval_minutes, profiles=shared_profiles)
    seasonal = FeederSeasonalProfileBaseline().fit(train_lf, cfg.interval_minutes, profiles=shared_profiles)

    july_path = cfg.train_dir / "2026-07.parquet"
    july_hist = load_split_joined(july_path, columns=train_cols, join_master=False, sort_chronological=False, config=cfg, lazy=False)
    aug_df = load_split_joined("val_aug", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)
    aug_targets = aug_df.drop(TARGET_COLUMN)

    # --- A. Protocol A (Rolling Lagged) vs Protocol B (Fixed-Origin Full-Month, cutoff 2026-08-01) ---
    aug_cutoff = datetime(2026, 8, 1, 0, 0, 0)
    aug_rolling_hist = pl.concat([july_hist, aug_df.select(train_cols)], how="vertical")

    protocol_rows: list[dict[str, Any]] = []
    hourly_error_rows: list[dict[str, Any]] = []
    weekend_error_rows: list[dict[str, Any]] = []

    aug_with_cal = add_calendar_features(aug_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]), cfg.interval_minutes)

    for protocol_name, lag_hist, cutoff in [
        ("A_rolling_lagged", aug_rolling_hist, None),
        ("B_fixed_origin_full_month", july_hist, aug_cutoff),
    ]:
        for model in [prev_week, prev_28d, tod_dow, seasonal]:
            if protocol_name == "B_fixed_origin_full_month" and isinstance(model, (HistoricalTodDowBaseline, FeederSeasonalProfileBaseline)):
                # Already fixed-origin from train <= 2026-08-01; record explicitly for clear table comparison
                pass
            use_hist = lag_hist if isinstance(model, (PreviousWeekBaseline, Previous28DayBaseline)) else None
            preds = model.predict(aug_targets, history_df=use_hist, cutoff_time=cutoff)
            joined = aug_with_cal.join(preds, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
            agg, _ = evaluate_predictions(joined)
            row = agg.to_dict()
            row["protocol"] = protocol_name
            row["model"] = model.name
            row["split"] = "val_aug"
            if isinstance(model, (PreviousWeekBaseline, Previous28DayBaseline)):
                row["exact_lag_coverage_pct"] = model.last_exact_lag_coverage_pct
            protocol_rows.append(row)

            # Time-period breakdowns for Protocol A
            if protocol_name == "A_rolling_lagged":
                hr_df = (
                    joined.with_columns((pl.col("pred_kwh_import") - pl.col(TARGET_COLUMN)).abs().alias("_ae"))
                    .group_by("hour")
                    .agg(
                        (pl.col("_ae").sum() / pl.col(TARGET_COLUMN).sum()).alias("wape"),
                        pl.col(TARGET_COLUMN).mean().alias("mean_actual_kwh"),
                        pl.col("pred_kwh_import").mean().alias("mean_pred_kwh"),
                    )
                    .sort("hour")
                )
                for r in hr_df.iter_rows(named=True):
                    hourly_error_rows.append({"split": "val_aug", "model": model.name, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}})

                wk_df = (
                    joined.with_columns((pl.col("pred_kwh_import") - pl.col(TARGET_COLUMN)).abs().alias("_ae"))
                    .group_by("is_weekend")
                    .agg(
                        (pl.col("_ae").sum() / pl.col(TARGET_COLUMN).sum()).alias("wape"),
                        (pl.col("pred_kwh_import") - pl.col(TARGET_COLUMN)).mean().alias("bias"),
                    )
                    .sort("is_weekend")
                )
                for r in wk_df.iter_rows(named=True):
                    weekend_error_rows.append({"split": "val_aug", "model": model.name, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}})

    # --- Cold-Start Simulation on val_aug (mask 7 feeders from feeder-level profile tables) ---
    rng = np.random.default_rng(cfg.random_seed)
    aug_meters = sorted(aug_df["METER_CODE"].unique().to_list())
    # Pick 7 feeders that share substations with other active feeders (matching real cold-start pattern)
    sub_counts = aug_df.select(["METER_CODE", "substation"]).unique().group_by("substation").agg(pl.len().alias("cnt"))
    eligible = (
        aug_df.select(["METER_CODE", "substation"])
        .unique()
        .join(sub_counts.filter(pl.col("cnt") >= 2), on="substation", how="inner")["METER_CODE"]
        .unique()
        .sort()
        .to_list()
    )
    sim_cold_meters = sorted(rng.choice(eligible, size=min(7, len(eligible)), replace=False).tolist())

    masked_profiles = HierarchicalProfiles(
        feeder_stats=shared_profiles.feeder_stats.filter(~pl.col("METER_CODE").is_in(sim_cold_meters)),
        feeder_slot_dow=shared_profiles.feeder_slot_dow.filter(~pl.col("METER_CODE").is_in(sim_cold_meters)),
        feeder_slot=shared_profiles.feeder_slot.filter(~pl.col("METER_CODE").is_in(sim_cold_meters)),
        substation_slot_dow=shared_profiles.substation_slot_dow,
        division_slot_dow=shared_profiles.division_slot_dow,
        circle_slot=shared_profiles.circle_slot,
        global_slot=shared_profiles.global_slot,
        global_mean=shared_profiles.global_mean,
    )
    cold_model = HistoricalTodDowBaseline().fit(train_lf, cfg.interval_minutes, profiles=masked_profiles)
    sim_cold_targets = aug_targets.filter(pl.col("METER_CODE").is_in(sim_cold_meters))
    sim_cold_preds = cold_model.predict(sim_cold_targets)
    sim_cold_joined = aug_df.filter(pl.col("METER_CODE").is_in(sim_cold_meters)).select(
        ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    ).join(sim_cold_preds, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
    cold_agg, cold_per_feeder = evaluate_predictions(sim_cold_joined)

    # Compare with non-masked score for those exact 7 feeders
    unmasked_preds = tod_dow.predict(sim_cold_targets)
    unmasked_joined = aug_df.filter(pl.col("METER_CODE").is_in(sim_cold_meters)).select(
        ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    ).join(unmasked_preds, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
    known_agg, _ = evaluate_predictions(unmasked_joined)

    # Free August heavy objects before loading September
    aug_hist_only = aug_df.select(train_cols)
    del july_hist, aug_df, aug_targets, aug_rolling_hist, aug_with_cal

    sep_df = load_split_joined("val_sep", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)
    sep_targets = sep_df.drop(TARGET_COLUMN)
    sep_rolling_hist = pl.concat([aug_hist_only, sep_df.select(train_cols)], how="vertical")
    sep_with_cal = add_calendar_features(sep_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]), cfg.interval_minutes)

    for model in [prev_week, prev_28d, tod_dow]:
        use_hist = sep_rolling_hist if isinstance(model, (PreviousWeekBaseline, Previous28DayBaseline)) else None
        preds = model.predict(sep_targets, history_df=use_hist)
        joined = sep_with_cal.join(preds, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner").with_columns(
            pl.col("interval_start_time").dt.date().cast(pl.String).alias("date_str")
        )
        hr_df = (
            joined.with_columns((pl.col("pred_kwh_import") - pl.col(TARGET_COLUMN)).abs().alias("_ae"))
            .group_by("hour")
            .agg((pl.col("_ae").sum() / pl.col(TARGET_COLUMN).sum()).alias("wape"))
            .sort("hour")
        )
        for r in hr_df.iter_rows(named=True):
            hourly_error_rows.append({"split": "val_sep", "model": model.name, "hour": r["hour"], "wape": round(float(r["wape"]), 5)})

        # Dropout days (Sep 10 & Sep 18) vs normal September days
        dropout_df = (
            joined.with_columns(
                pl.col("date_str").is_in(["2026-09-10", "2026-09-18"]).alias("is_dropout_day"),
                (pl.col("pred_kwh_import") - pl.col(TARGET_COLUMN)).abs().alias("_ae"),
            )
            .group_by("is_dropout_day")
            .agg(
                pl.len().alias("n_rows"),
                (pl.col("_ae").sum() / pl.col(TARGET_COLUMN).sum()).alias("wape"),
            )
        )
        for r in dropout_df.iter_rows(named=True):
            weekend_error_rows.append(
                {
                    "split": "val_sep",
                    "model": model.name,
                    "segment": "dropout_days_sep10_18" if r["is_dropout_day"] else "regular_sep_days",
                    "n_rows": int(r["n_rows"]),
                    "wape": round(float(r["wape"]), 5),
                }
            )

    return {
        "protocol_comparison_val_aug": protocol_rows,
        "hourly_wape": hourly_error_rows,
        "segment_wape": weekend_error_rows,
        "cold_start_simulation_val_aug": {
            "simulated_cold_start_meters": sim_cold_meters,
            "when_history_masked_fallback_metrics": cold_agg.to_dict(),
            "when_history_known_same_7_feeders": known_agg.to_dict(),
            "per_feeder_fallback": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                for row in cold_per_feeder.to_dicts()
            ],
        },
    }
