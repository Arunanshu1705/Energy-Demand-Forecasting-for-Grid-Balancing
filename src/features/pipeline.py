"""Unified leakage-safe feature engineering pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

import polars as pl

from src.features.calendar import add_calendar_features
from src.features.lags import add_causal_rolling_features, add_exact_target_lags
from src.features.profiles import HierarchicalProfiles

# Electrical columns present in train/val but WITHHELD in test; never allowed as target-time features.
WITHHELD_TEST_MEASUREMENT_COLUMNS = frozenset(
    {
        "CSQ",
        "IB",
        "IR",
        "IY",
        "Int-kVAh-E",
        "Int-kVAh-I",
        "Int-kVArh-Q1",
        "Int-kVArh-Q2",
        "Int-kVArh-Q3",
        "Int-kVArh-Q4",
        "Int-kWh-E",
        "Int-kWh-I",
        "THD-IB",
        "THD-IR",
        "THD-IY",
        "THD-VB",
        "THD-VR",
        "THD-VY",
        "TermTemp",
        "VB",
        "VR",
        "VY",
    }
)


def build_features(
    target_df: pl.DataFrame,
    history_df: pl.DataFrame | None = None,
    profiles: HierarchicalProfiles | None = None,
    lag_steps: Sequence[int] = (1, 4, 96, 672, 2688),
    rolling_windows: Sequence[int] = (4, 96, 672),
    interval_minutes: int = 15,
    cutoff_time: datetime | None = None,
    include_rolling_on_history: bool = False,
) -> pl.DataFrame:
    """
    Build inference/training features using only keys, feeder_master metadata, calendar features,
    past-only target lags, and fitted hierarchical profiles.

    Strictly forbids withheld contemporaneous electrical measurements (IR, VB, Int-kVAh-I, etc.).
    """
    feat_df = add_calendar_features(target_df, interval_minutes=interval_minutes)

    if profiles is not None:
        feat_df = profiles.transform(feat_df)

    if history_df is not None and lag_steps:
        feat_df = add_exact_target_lags(
            target_df=feat_df,
            history_df=history_df,
            lag_steps=lag_steps,
            interval_minutes=interval_minutes,
            cutoff_time=cutoff_time,
        )

    if include_rolling_on_history and history_df is not None and rolling_windows:
        if "Int-kWh-I" in feat_df.columns:
            feat_df = add_causal_rolling_features(
                df=feat_df,
                windows=rolling_windows,
                interval_minutes=interval_minutes,
                cutoff_time=cutoff_time,
            )

    return feat_df
