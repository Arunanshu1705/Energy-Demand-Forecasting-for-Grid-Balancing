"""Unit and integration tests for data loading and validation."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from src.data.loader import identify_cold_start_feeders, load_feeder_master
from src.data.validator import (
    detect_missing_intervals,
    validate_feeder_master,
    validate_load_survey_split,
)
from src.utils.config import load_config


def test_validate_feeder_master_pass_and_fail() -> None:
    valid_df = pl.DataFrame(
        {
            "circle": ["BBSR-01", "CUTTACK"],
            "division": ["NED", "CED"],
            "substation": ["KONARK", "KUNDALA"],
            "feeder_mask_id": ["XX001", "XX002"],
            "METER_CODE": ["XXX001", "XXX002"],
            "multiplying_factor": [400, 300],
        }
    )
    assert validate_feeder_master(valid_df).passed is True

    dup_df = pl.concat([valid_df, valid_df.head(1)])
    rep = validate_feeder_master(dup_df)
    assert rep.passed is False
    assert any("Duplicate METER_CODE" in e for e in rep.errors)


def test_detect_missing_intervals_does_not_zero_fill() -> None:
    t0 = datetime(2026, 8, 1, 0, 15)
    # Gap between 00:30 and 01:15 -> 2 missing 15-min intervals (00:45, 01:00)
    df = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M1", "M1"],
            "INTERVAL_END_TIME": [t0, t0 + timedelta(minutes=15), t0 + timedelta(minutes=60)],
            "Int-kWh-I": [1.2, 1.4, 1.6],
        }
    )
    gaps = detect_missing_intervals(df, interval_minutes=15)
    assert gaps.height == 1
    assert gaps["observed_rows"][0] == 3
    assert gaps["gap_events"][0] == 1
    assert gaps["missing_intervals"][0] == 2
    assert gaps["max_gap_minutes"][0] == 45


def test_real_reference_and_test_schema_integrity() -> None:
    cfg = load_config()
    if not cfg.reference_file.exists() or not cfg.test_path.exists():
        pytest.skip("Local hackathon dataset not present in data/statement_1")

    master_rep = validate_feeder_master(load_feeder_master(cfg))
    assert master_rep.passed is True
    assert master_rep.checks["row_count"] == 1477

    test_rep = validate_load_survey_split(
        "test",
        is_test=True,
        expected_rows=cfg.expected_test_rows,
        config=cfg,
    )
    assert test_rep.passed is True
    assert test_rep.checks["row_count"] == 3771493
    assert test_rep.checks["duplicate_keys"] == 0
    assert test_rep.checks["unmatched_in_master"] == 0

    cold = identify_cold_start_feeders(cfg)
    assert cold.test_meter_count == 1387
    assert cold.cold_start_count == 7
    assert cold.unmatched_in_master_count == 0
