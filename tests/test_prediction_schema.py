"""Tests for hackathon prediction file schema and key alignment."""

from __future__ import annotations

from datetime import datetime

import polars as pl

from src.data.validator import validate_prediction_schema


def _keys() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "METER_CODE": ["M1", "M2"],
            "INTERVAL_END_TIME": [datetime(2026, 10, 1, 0, 15), datetime(2026, 10, 1, 0, 15)],
        }
    )


def test_prediction_schema_valid() -> None:
    keys = _keys()
    preds = keys.with_columns(pl.Series("pred_kwh_import", [1.25, 0.85]))
    rep = validate_prediction_schema(preds, keys)
    assert rep.passed is True


def test_prediction_schema_rejects_bad_values_and_mismatched_keys() -> None:
    keys = _keys()

    neg = keys.with_columns(pl.Series("pred_kwh_import", [-0.1, 0.85]))
    assert validate_prediction_schema(neg, keys).passed is False

    nan_df = keys.with_columns(pl.Series("pred_kwh_import", [float("nan"), 0.85]))
    assert validate_prediction_schema(nan_df, keys).passed is False

    wrong_col = keys.with_columns(pl.Series("Int-kWh-I", [1.0, 2.0]))
    assert validate_prediction_schema(wrong_col, keys).passed is False

    dup = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M1"],
            "INTERVAL_END_TIME": [datetime(2026, 10, 1, 0, 15), datetime(2026, 10, 1, 0, 15)],
            "pred_kwh_import": [1.0, 2.0],
        }
    )
    assert validate_prediction_schema(dup, keys).passed is False
