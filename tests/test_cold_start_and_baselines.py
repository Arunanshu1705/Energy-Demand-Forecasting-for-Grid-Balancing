"""Tests for cold-start feeders, baseline forecasters, and evaluation metrics."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from src.evaluation.metrics import compute_bias, compute_mae, compute_rmse, compute_wape, evaluate_predictions
from src.models.baselines import build_all_baselines


def _synthetic_history_and_target() -> tuple[pl.DataFrame, pl.DataFrame]:
    # 30 days of 2-hourly synthetic history for feeder M_KNOWN under KONARK substation
    base = datetime(2026, 7, 1, 0, 15)
    rows = []
    for day in range(30):
        for slot in range(0, 96, 8):
            ts = base + timedelta(days=day, minutes=15 * slot)
            rows.append(
                {
                    "METER_CODE": "M_KNOWN",
                    "INTERVAL_END_TIME": ts,
                    "Int-kWh-I": 2.0 + 0.1 * (slot % 24),
                    "circle": "BBSR-01",
                    "division": "NED",
                    "substation": "KONARK",
                }
            )
    history = pl.DataFrame(rows)

    # Target includes both M_KNOWN and cold-start M_COLD (same substation KONARK)
    target = pl.DataFrame(
        {
            "METER_CODE": ["M_KNOWN", "M_KNOWN", "M_COLD", "M_COLD"],
            "INTERVAL_END_TIME": [
                base + timedelta(days=30),
                base + timedelta(days=30, minutes=15 * 8),
                base + timedelta(days=30),
                base + timedelta(days=30, minutes=15 * 8),
            ],
            "circle": ["BBSR-01"] * 4,
            "division": ["NED"] * 4,
            "substation": ["KONARK"] * 4,
        }
    )
    return history, target


def test_all_baselines_support_cold_start_feeders() -> None:
    history, target = _synthetic_history_and_target()
    for model in build_all_baselines():
        model.fit(history)
        preds = model.predict(target, history_df=history)
        assert preds.height == target.height
        assert preds["pred_kwh_import"].null_count() == 0
        assert (preds["pred_kwh_import"] >= 0.0).all()
        assert np.all(np.isfinite(preds["pred_kwh_import"].to_numpy()))


def test_metrics_match_exact_definitions() -> None:
    df = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M1", "M2", "M2"],
            "INTERVAL_END_TIME": [
                datetime(2026, 8, 1, 0, 15),
                datetime(2026, 8, 1, 0, 30),
                datetime(2026, 8, 1, 0, 15),
                datetime(2026, 8, 1, 0, 30),
            ],
            "Int-kWh-I": [2.0, 4.0, 1.0, 3.0],
            "pred_kwh_import": [3.0, 3.0, 2.0, 3.0],
        }
    )
    # Errors: +1, -1, +1, 0 -> abs sum=3, true sum=10 -> WAPE=0.3, MAE=0.75, Bias=+0.25
    agg, per_feeder = evaluate_predictions(df)
    assert np.isclose(agg.wape, 0.3)
    assert np.isclose(agg.mae, 0.75)
    assert np.isclose(agg.bias, 0.25)
    assert np.isclose(agg.rmse, np.sqrt(0.75))
    assert per_feeder.height == 2
    assert np.isclose(compute_wape(df["Int-kWh-I"].to_numpy(), df["pred_kwh_import"].to_numpy()), 0.3)
    assert np.isclose(compute_mae(df["Int-kWh-I"].to_numpy(), df["pred_kwh_import"].to_numpy()), 0.75)
    assert np.isclose(compute_rmse(df["Int-kWh-I"].to_numpy(), df["pred_kwh_import"].to_numpy()), np.sqrt(0.75))
    assert np.isclose(compute_bias(df["Int-kWh-I"].to_numpy(), df["pred_kwh_import"].to_numpy()), 0.25)
