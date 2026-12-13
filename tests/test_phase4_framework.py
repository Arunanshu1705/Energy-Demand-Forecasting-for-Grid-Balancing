"""Automated unit tests for Phase 4 protocols, horizon/recursive features, cold-start, and ML models."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.evaluation.protocols import compute_peak_and_offpeak_wape, verify_fixed_origin_no_leakage
from src.features.horizon_features import (
    CategoryEncoder,
    FeederHistorySnapshots,
    RecursiveLagEngine,
    add_horizon_features,
    get_feature_columns,
)
from src.features.pipeline import WITHHELD_TEST_MEASUREMENT_COLUMNS
from src.models.catboost_model import CATBOOST_AVAILABLE, CatBoostDemandModel
from src.models.cold_start import build_cold_start_ml_model, predict_hierarchy_fallback
from src.models.ensemble import combine_prediction_frames, optimize_blend_weights
from src.models.lgbm_model import LightGBMDemandModel
from src.models.xgb_model import XGBoostDemandModel
from src.pipelines.phase4_pipeline import build_feature_frame_for_slice


def _synthetic_master() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "circle": ["BBSR-01", "BBSR-01", "BBSR-01", "CUTTACK"],
            "division": ["NED", "NED", "CED", "CKD"],
            "substation": ["KONARK", "KONARK", "PURI", "ATHGARH"],
            "feeder_mask_id": ["XX001", "XX002", "XX003", "XX004"],
            "METER_CODE": ["M_KNOWN_1", "M_COLD", "M_KNOWN_2", "M_KNOWN_3"],
            "multiplying_factor": [400, 400, 300, 500],
        }
    )


def _synthetic_history() -> pl.DataFrame:
    # 32 days ending at 2026-08-01 00:00:00 (plus 2 days in August > cutoff for leakage testing)
    start = datetime(2026, 6, 30, 0, 15)
    rows = []
    for meter, base_load in [("M_KNOWN_1", 2.0), ("M_KNOWN_2", 3.5), ("M_KNOWN_3", 1.2)]:
        for step in range(34 * 96):
            ts = start + timedelta(minutes=15 * step)
            # Leave one intentional gap at step 100 for M_KNOWN_1
            if meter == "M_KNOWN_1" and step == 100:
                continue
            slot = step % 96
            kwh = base_load + 0.8 * np.sin(2.0 * np.pi * slot / 96.0) + 0.05 * (step % 5)
            rows.append(
                {
                    "METER_CODE": meter,
                    "INTERVAL_END_TIME": ts,
                    "Int-kWh-I": float(max(0.0, kwh)),
                }
            )
    return pl.DataFrame(rows)


def test_prediction_horizon_correctness() -> None:
    cutoff = datetime(2026, 8, 1, 0, 0, 0)
    df = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M1", "M1"],
            "INTERVAL_END_TIME": [
                cutoff + timedelta(minutes=15),
                cutoff + timedelta(days=1),
                cutoff + timedelta(days=14),
            ],
        }
    )
    out = add_horizon_features(df, cutoff_time=cutoff, interval_minutes=15)
    assert np.isclose(out["horizon_steps"][0], 1.0)
    assert np.isclose(out["horizon_hours"][0], 0.25)
    assert np.isclose(out["horizon_steps"][1], 96.0)
    assert np.isclose(out["horizon_days"][1], 1.0)
    assert out["horizon_week"][1] == 0
    assert out["horizon_week"][2] == 1


def test_fixed_origin_cutoff_and_consistent_train_val_test_schemas() -> None:
    master = _synthetic_master()
    hist = _synthetic_history()
    cutoff = datetime(2026, 8, 1, 0, 0, 0)

    cat_enc = CategoryEncoder.fit(master)
    snaps = FeederHistorySnapshots.fit(
        history=hist,
        master_df=master,
        cutoff_time=cutoff,
        oct25_history=None,
        category_encoder=cat_enc,
    )

    # Train targets (July subset), Val targets (Aug), Test targets (keys only, including M_COLD)
    train_targets = hist.filter(pl.col("INTERVAL_END_TIME") <= datetime(2026, 7, 25, 0, 0, 0))
    val_targets = hist.filter(pl.col("INTERVAL_END_TIME") > cutoff)
    test_targets = pl.DataFrame(
        {
            "METER_CODE": ["M_KNOWN_1", "M_COLD"],
            "INTERVAL_END_TIME": [datetime(2026, 10, 1, 0, 15), datetime(2026, 10, 1, 0, 30)],
        }
    )

    f_train = build_feature_frame_for_slice(train_targets, snaps, cutoff_time=datetime(2026, 7, 1, 0, 0, 0), direct_history_df=hist)
    f_val = build_feature_frame_for_slice(val_targets.drop("Int-kWh-I"), snaps, cutoff_time=cutoff, direct_history_df=hist)
    f_test = build_feature_frame_for_slice(test_targets, snaps, cutoff_time=datetime(2026, 10, 1, 0, 0, 0), direct_history_df=hist)

    feat_cols = get_feature_columns(lag_mode="direct_precutoff")
    assert all(c in f_train.columns for c in feat_cols)
    assert all(c in f_val.columns for c in feat_cols)
    assert all(c in f_test.columns for c in feat_cols)
    assert not (set(feat_cols) & WITHHELD_TEST_MEASUREMENT_COLUMNS)

    # Train quick LightGBM and check zero future target leakage under Protocol B
    model = LightGBMDemandModel(
        feature_cols=feat_cols,
        params={"n_estimators": 20, "min_child_samples": 10, "verbosity": -1},
    ).fit(f_train)

    leak_ok = verify_fixed_origin_no_leakage(
        predict_fn=lambda t_df, h_df, c_ts: model.predict(
            build_feature_frame_for_slice(t_df, snaps, cutoff_time=c_ts, direct_history_df=h_df)
        ),
        target_df=val_targets.drop("Int-kWh-I").head(50),
        full_history_df=hist,
        cutoff_time=cutoff,
    )
    assert leak_ok is True


def test_recursive_feature_generation_and_no_leakage() -> None:
    cutoff = datetime(2026, 8, 1, 0, 0, 0)
    t0 = cutoff - timedelta(days=2)
    hist_rows = []
    for step in range(2 * 96 + 8):
        ts = t0 + timedelta(minutes=15 * step)
        # Skip cutoff timestamp itself so target at cutoff + 15m sees NaN for lag_1
        if ts == cutoff:
            continue
        hist_rows.append({"METER_CODE": "M1", "INTERVAL_END_TIME": ts, "Int-kWh-I": 10.0 + (step % 4)})

    full_hist = pl.DataFrame(hist_rows)
    perturbed_hist = full_hist.with_columns(
        pl.when(pl.col("INTERVAL_END_TIME") > cutoff).then(99999.0).otherwise(pl.col("Int-kWh-I")).alias("Int-kWh-I")
    )

    target_df = pl.DataFrame(
        {
            "METER_CODE": ["M1"] * 4,
            "INTERVAL_END_TIME": [cutoff + timedelta(minutes=15 * i) for i in range(1, 5)],
            "slot_15m": [0, 1, 2, 3],
        }
    )

    recorded_lags: list[tuple[float, float]] = []

    def echo_lag_predict(X: np.ndarray) -> np.ndarray:
        # Columns: ["slot_15m", "lag_1", "lag_1_is_missing"]
        recorded_lags.append((float(X[0, 1]), float(X[0, 2])))
        return np.array([20.0], dtype=np.float64)

    engine = RecursiveLagEngine(lag_steps=(1,), interval_minutes=15)
    preds_clean = engine.predict_recursive(
        base_features_df=target_df,
        pre_cutoff_history_df=full_hist,
        cutoff_time=cutoff,
        feature_cols=["slot_15m", "lag_1", "lag_1_is_missing"],
        predict_batch_fn=echo_lag_predict,
        step_size=1,
    )
    # First step asks for cutoff (missing -> NaN, flag=1.0); step 2+ receives recursive pred 20.0 (flag=0.0)
    assert np.isnan(recorded_lags[0][0]) and recorded_lags[0][1] == 1.0
    assert recorded_lags[1][0] == 20.0 and recorded_lags[1][1] == 0.0

    preds_pert = engine.predict_recursive(
        base_features_df=target_df,
        pre_cutoff_history_df=perturbed_hist,
        cutoff_time=cutoff,
        feature_cols=["slot_15m", "lag_1", "lag_1_is_missing"],
        predict_batch_fn=echo_lag_predict,
        step_size=1,
    )
    assert preds_clean.equals(preds_pert)


def test_cold_start_strategies_and_ml_models_original_scale() -> None:
    master = _synthetic_master()
    hist = _synthetic_history()
    cutoff = datetime(2026, 8, 1, 0, 0, 0)

    cat_enc = CategoryEncoder.fit(master)
    snaps = FeederHistorySnapshots.fit(hist, master, cutoff_time=cutoff, category_encoder=cat_enc)

    train_feats = build_feature_frame_for_slice(
        hist.filter(pl.col("INTERVAL_END_TIME") <= cutoff),
        snaps,
        cutoff_time=datetime(2026, 7, 1, 0, 0, 0),
        direct_history_df=hist,
    )
    cold_target = pl.DataFrame(
        {
            "METER_CODE": ["M_COLD", "M_COLD"],
            "INTERVAL_END_TIME": [cutoff + timedelta(minutes=15), cutoff + timedelta(minutes=30)],
        }
    )
    cold_feats = build_feature_frame_for_slice(cold_target, snaps, cutoff_time=cutoff, direct_history_df=None)
    assert cold_feats["is_cold_start_feeder"].to_list() == [1, 1]

    for lvl in ["feeder_history_oracle", "substation_fallback", "division_fallback", "circle_fallback", "global_slot_fallback"]:
        p = predict_hierarchy_fallback(cold_feats, lvl)
        assert p.height == 2
        assert np.all(np.isfinite(p["pred_kwh_import"].to_numpy()))
        assert (p["pred_kwh_import"] >= 0.0).all()
        # Original Int-kWh-I scale (~1-5 kWh), never inflated by multiplying_factor (400)
        assert (p["pred_kwh_import"] < 50.0).all()

    cs_ml = build_cold_start_ml_model(include_multiplying_factor=True, params={"n_estimators": 15, "min_child_samples": 10})
    cs_ml.fit(train_feats)
    cs_preds = cs_ml.predict(cold_feats)
    assert np.all(np.isfinite(cs_preds["pred_kwh_import"].to_numpy()))
    assert (cs_preds["pred_kwh_import"] < 50.0).all()

    feat_cols = get_feature_columns(lag_mode="direct_precutoff")
    lgb = LightGBMDemandModel(feature_cols=feat_cols, params={"n_estimators": 15, "min_child_samples": 10}).fit(train_feats)
    xgb = XGBoostDemandModel(feature_cols=feat_cols, params={"n_estimators": 15, "min_child_weight": 5}).fit(train_feats)
    p_lgb = lgb.predict(cold_feats)
    p_xgb = xgb.predict(cold_feats)
    assert np.all(np.isfinite(p_lgb["pred_kwh_import"].to_numpy())) and (p_lgb["pred_kwh_import"] < 50.0).all()
    assert np.all(np.isfinite(p_xgb["pred_kwh_import"].to_numpy())) and (p_xgb["pred_kwh_import"] < 50.0).all()

    if CATBOOST_AVAILABLE:
        cb = CatBoostDemandModel(feature_cols=feat_cols, params={"iterations": 20, "depth": 4, "verbose": 0}).fit(train_feats)
        p_cb = cb.predict(cold_feats)
        assert np.all(np.isfinite(p_cb["pred_kwh_import"].to_numpy())) and (p_cb["pred_kwh_import"] < 50.0).all()


def test_ensemble_blending_and_peak_wape() -> None:
    t0 = datetime(2026, 8, 1, 19, 15)  # peak hour 19
    t1 = datetime(2026, 8, 1, 3, 15)   # off-peak hour 3
    eval_df = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M1"],
            "INTERVAL_END_TIME": [t0, t1],
            "Int-kWh-I": [4.0, 2.0],
            "pred_kwh_import": [3.0, 2.0],
        }
    )
    peak_w, off_w = compute_peak_and_offpeak_wape(eval_df, peak_hours=(18, 19, 20, 21, 22))
    assert np.isclose(peak_w, 0.25)
    assert np.isclose(off_w, 0.0)

    f1 = pl.DataFrame({"METER_CODE": ["M2", "M1"], "INTERVAL_END_TIME": [t1, t0], "pred_kwh_import": [1.0, 5.0]})
    f2 = pl.DataFrame({"METER_CODE": ["M1", "M2"], "INTERVAL_END_TIME": [t0, t1], "pred_kwh_import": [3.0, 3.0]})
    weights, wape = optimize_blend_weights(np.array([4.0, 2.0]), [np.array([5.0, 1.0]), np.array([3.0, 3.0])], step=0.5)
    assert len(weights) == 2 and np.isclose(sum(weights), 1.0)
    assert np.isclose(wape, 0.0)
    blended = combine_prediction_frames([f1, f2], [0.5, 0.5]).sort(["METER_CODE", "INTERVAL_END_TIME"])
    assert np.allclose(blended["pred_kwh_import"].to_numpy(), [4.0, 2.0])
