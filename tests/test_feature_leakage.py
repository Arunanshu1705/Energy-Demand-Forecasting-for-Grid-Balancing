"""Strict target leakage, causality, and missing-interval feature tests."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from src.features.calendar import add_calendar_features
from src.features.lags import add_causal_rolling_features, add_exact_target_lags
from src.features.pipeline import WITHHELD_TEST_MEASUREMENT_COLUMNS, build_features
from src.features.profiles import HierarchicalProfiles


def _sample_series() -> tuple[pl.DataFrame, pl.DataFrame]:
    t0 = datetime(2026, 7, 1, 0, 15)
    timestamps = [t0 + timedelta(minutes=15 * i) for i in range(12)]
    history = pl.DataFrame(
        {
            "METER_CODE": ["M1"] * 12,
            "INTERVAL_END_TIME": timestamps,
            "Int-kWh-I": [float(i + 1) for i in range(12)],
            "circle": ["BBSR-01"] * 12,
            "division": ["NED"] * 12,
            "substation": ["KONARK"] * 12,
        }
    )
    return history, history.drop("Int-kWh-I")


def test_interval_end_time_maps_to_interval_start_calendar() -> None:
    df = pl.DataFrame(
        {
            "METER_CODE": ["M1"],
            "INTERVAL_END_TIME": [datetime(2025, 10, 1, 0, 0)],
        }
    )
    out = add_calendar_features(df, interval_minutes=15)
    assert out["interval_start_time"][0] == datetime(2025, 9, 30, 23, 45)
    assert out["hour"][0] == 23
    assert out["minute"][0] == 45
    assert out["slot_15m"][0] == 95
    assert out["month"][0] == 9


def test_no_future_leakage_beyond_cutoff() -> None:
    history, targets = _sample_series()
    cutoff = datetime(2026, 7, 1, 1, 30)  # 6th row

    perturbed = history.with_columns(
        pl.when(pl.col("INTERVAL_END_TIME") > cutoff)
        .then(pl.lit(99999.0))
        .otherwise(pl.col("Int-kWh-I"))
        .alias("Int-kWh-I")
    )

    f_clean = build_features(
        target_df=targets,
        history_df=history,
        lag_steps=(1, 4),
        cutoff_time=cutoff,
    )
    f_perturbed = build_features(
        target_df=targets,
        history_df=perturbed,
        lag_steps=(1, 4),
        cutoff_time=cutoff,
    )
    assert f_clean.equals(f_perturbed)


def test_causal_rolling_excludes_current_and_future_targets() -> None:
    history, _ = _sample_series()
    cutoff = datetime(2026, 7, 1, 1, 30)

    # Perturb the 6th row AND rows after cutoff, check row 6 itself does not see its own value
    perturbed = history.with_columns(
        pl.when(pl.col("INTERVAL_END_TIME") >= cutoff)
        .then(pl.lit(50000.0))
        .otherwise(pl.col("Int-kWh-I"))
        .alias("Int-kWh-I")
    )
    # Row 5 (cutoff - 15m) through cutoff: row at cutoff only sees strictly < cutoff
    r_clean = add_causal_rolling_features(history, windows=(4,), cutoff_time=cutoff).filter(
        pl.col("INTERVAL_END_TIME") == cutoff
    )
    r_pert = add_causal_rolling_features(perturbed, windows=(4,), cutoff_time=cutoff).filter(
        pl.col("INTERVAL_END_TIME") == cutoff
    )
    assert r_clean["roll_mean_4"][0] == r_pert["roll_mean_4"][0]


def test_missing_lag_stays_null_never_zero() -> None:
    t0 = datetime(2026, 7, 1, 0, 15)
    history = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M1"],
            "INTERVAL_END_TIME": [t0, t0 + timedelta(minutes=30)],
            "Int-kWh-I": [2.5, 3.5],
        }
    )
    # Target at t0 + 30m asks for lag_1 (t0 + 15m), which is missing
    target = pl.DataFrame({"METER_CODE": ["M1"], "INTERVAL_END_TIME": [t0 + timedelta(minutes=30)]})
    out = add_exact_target_lags(target, history, lag_steps=(1,))
    assert out["lag_1"][0] is None


def test_test_features_require_no_withheld_columns() -> None:
    history, targets = _sample_series()
    profiles = HierarchicalProfiles.fit(history)
    feats = build_features(
        target_df=targets,
        history_df=history,
        profiles=profiles,
        lag_steps=(1, 4),
    )
    assert not any(col in feats.columns for col in WITHHELD_TEST_MEASUREMENT_COLUMNS)
