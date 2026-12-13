"""Cold-start forecasting strategies and hierarchy vs multiplying_factor comparison."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl

from src.features.horizon_features import (
    CALENDAR_FEATURES,
    HORIZON_FEATURES,
    METADATA_CAT_FEATURES,
    MULTIPLYING_FACTOR_FEATURES,
)
from src.models.lgbm_model import LightGBMDemandModel

COLD_START_HIERARCHY_FEATURES: tuple[str, ...] = (
    "prof_substation_slot_dow_mean",
    "prof_division_slot_dow_mean",
    "prof_circle_slot_mean",
    "prof_global_slot_mean",
    "substation_60d_slot_dow_mean",
    "division_60d_slot_dow_mean",
    "circle_60d_slot_mean",
    "global_60d_slot_mean",
    "oct2025_substation_slot_mean",
)


def get_cold_start_ml_features(include_multiplying_factor: bool = True) -> list[str]:
    """Return strictly feeder-history-free feature set usable for cold-start meters."""
    cols = list(CALENDAR_FEATURES) + list(HORIZON_FEATURES) + list(COLD_START_HIERARCHY_FEATURES) + list(METADATA_CAT_FEATURES)
    if include_multiplying_factor:
        cols.extend(MULTIPLYING_FACTOR_FEATURES)
    return cols


def predict_hierarchy_fallback(df: pl.DataFrame, level: str) -> pl.DataFrame:
    """
    Generate deterministic cold-start predictions at a requested grid hierarchy level.

    Supported levels:
      - 'feeder_history_oracle' (upper-bound feeder profile when history exists)
      - 'substation_fallback'
      - 'division_fallback'
      - 'circle_fallback'
      - 'global_slot_fallback'
    """
    if level == "feeder_history_oracle":
        expr = pl.coalesce(
            [
                pl.col("best_feeder_profile_kwh"),
                pl.col("substation_60d_slot_dow_mean"),
                pl.col("prof_substation_slot_dow_mean"),
                pl.col("global_60d_slot_mean"),
                pl.col("prof_global_slot_mean"),
            ]
        )
    elif level == "substation_fallback":
        expr = pl.coalesce(
            [
                pl.col("substation_60d_slot_dow_mean"),
                pl.col("prof_substation_slot_dow_mean"),
                pl.col("division_60d_slot_dow_mean"),
                pl.col("prof_division_slot_dow_mean"),
                pl.col("circle_60d_slot_mean"),
                pl.col("prof_circle_slot_mean"),
                pl.col("global_60d_slot_mean"),
                pl.col("prof_global_slot_mean"),
            ]
        )
    elif level == "division_fallback":
        expr = pl.coalesce(
            [
                pl.col("division_60d_slot_dow_mean"),
                pl.col("prof_division_slot_dow_mean"),
                pl.col("circle_60d_slot_mean"),
                pl.col("prof_circle_slot_mean"),
                pl.col("global_60d_slot_mean"),
                pl.col("prof_global_slot_mean"),
            ]
        )
    elif level == "circle_fallback":
        expr = pl.coalesce(
            [
                pl.col("circle_60d_slot_mean"),
                pl.col("prof_circle_slot_mean"),
                pl.col("global_60d_slot_mean"),
                pl.col("prof_global_slot_mean"),
            ]
        )
    elif level == "global_slot_fallback":
        expr = pl.coalesce(
            [
                pl.col("global_60d_slot_mean"),
                pl.col("prof_global_slot_mean"),
            ]
        )
    else:
        raise ValueError(f"Unsupported cold-start hierarchy level: {level}")

    return df.select(
        pl.col("METER_CODE"),
        pl.col("INTERVAL_END_TIME"),
        expr.fill_null(0.0).clip(lower_bound=0.0).cast(pl.Float64).alias("pred_kwh_import"),
    )


def build_cold_start_ml_model(
    include_multiplying_factor: bool = True,
    params: dict | None = None,
) -> LightGBMDemandModel:
    """Instantiate a LightGBM cold-start regressor using only hierarchy, metadata, and calendar features."""
    suffix = "with_mf" if include_multiplying_factor else "no_mf"
    feat_cols = get_cold_start_ml_features(include_multiplying_factor=include_multiplying_factor)
    default_params = {
        "objective": "regression_l1",
        "metric": "mae",
        "n_estimators": 350,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_jobs": -1,
        "random_state": 42,
        "verbosity": -1,
    }
    if params:
        default_params.update(params)
    return LightGBMDemandModel(
        name=f"lgbm_cold_start_{suffix}",
        feature_cols=feat_cols,
        categorical_cols=METADATA_CAT_FEATURES,
        params=default_params,
    )


def select_simulated_cold_start_feeders(
    eval_df: pl.DataFrame,
    n_feeders: int = 21,
    seed: int = 42,
) -> list[str]:
    """Deterministically select active evaluation feeders sharing substations with sibling feeders."""
    sub_counts = (
        eval_df.select(["METER_CODE", "substation"])
        .unique()
        .group_by("substation")
        .agg(pl.len().alias("cnt"))
    )
    eligible = (
        eval_df.select(["METER_CODE", "substation"])
        .unique()
        .join(sub_counts.filter(pl.col("cnt") >= 2), on="substation", how="inner")["METER_CODE"]
        .unique()
        .sort()
        .to_list()
    )
    rng = np.random.default_rng(seed)
    k = min(n_feeders, len(eligible))
    if k == 0:
        return []
    chosen = rng.choice(eligible, size=k, replace=False).tolist()
    return sorted(str(m) for m in chosen)
