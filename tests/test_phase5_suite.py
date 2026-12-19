"""Comprehensive Phase 5 unit and integration tests (Section 14)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.evaluation.aggregation import evaluate_hierarchical_aggregation
from src.evaluation.anomaly_detection import detect_feeder_anomalies_pre_cutoff, summarize_anomaly_impact_on_errors
from src.evaluation.explainability import generate_shap_explainability_report
from src.features.horizon_features import (
    CategoryEncoder,
    FeederHistorySnapshots,
    RecursiveLagEngine,
    compute_recency_sample_weights,
    get_feature_columns,
)
from src.models.cold_start import (
    build_cold_start_ml_model,
    get_cold_start_ml_features,
    select_disjoint_masked_cold_start_groups,
    summarize_pooled_cold_start_metrics,
)
from src.models.ensemble_optimizer import (
    optimize_and_compare_ensembles,
    optimize_convex_wape_weights,
    verify_oof_chronology,
)
from src.models.lgbm_model import LightGBMDemandModel
from src.models.uncertainty import (
    QuantileIntervalModel,
    apply_conformal_calibration_spec,
    enforce_monotonic_quantiles,
    evaluate_prediction_intervals,
    fit_conformal_calibration_spec,
)
from src.pipelines.phase4_pipeline import build_feature_frame_for_slice
from src.pipelines.phase5_inference import (
    predict_october_with_cutoff,
    run_phase5b_october_inference,
    validate_submission_against_test_keys,
)
from src.pipelines.phase5_pipeline import load_phase5_config


def _synthetic_master() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "circle": ["C1", "C1", "C1", "C2", "C2", "C2"],
            "division": ["D1", "D1", "D2", "D3", "D3", "D4"],
            "substation": ["S1", "S1", "S2", "S3", "S3", "S4"],
            "feeder_mask_id": ["F1", "F2", "F3", "F4", "F5", "F_COLD"],
            "METER_CODE": ["M1", "M2", "M3", "M4", "M5", "M_COLD"],
            "multiplying_factor": [100, 200, 300, 400, 500, 200],
        }
    )


def _synthetic_history() -> pl.DataFrame:
    start = datetime(2026, 8, 1, 0, 15)
    rows = []
    for meter, base in [("M1", 1.5), ("M2", 2.5), ("M3", 0.4), ("M4", 3.0), ("M5", 1.0)]:
        for step in range(40 * 96):
            ts = start + timedelta(minutes=15 * step)
            # Make M5 have a prolonged zero streak at the end of September
            if meter == "M5" and step >= 39 * 96:
                kwh = 0.0
            else:
                slot = step % 96
                kwh = max(0.05, base + 0.6 * np.sin(2.0 * np.pi * slot / 96.0))
            rows.append({"METER_CODE": meter, "INTERVAL_END_TIME": ts, "Int-kWh-I": float(kwh)})
    return pl.DataFrame(rows)


def test_objective_configs_and_mf_separation() -> None:
    p5 = load_phase5_config()
    assert set(["lgbm_l1", "lgbm_l2", "lgbm_huber", "lgbm_tweedie"]).issubset(p5["objectives"].keys())
    assert p5["toggles"]["enable_phase5b_inference"] is False

    known_cols = get_feature_columns(include_oct25=True, include_multiplying_factor=False, lag_mode="direct_precutoff")
    assert "multiplying_factor" not in known_cols
    assert "log_multiplying_factor" not in known_cols
    assert "mf_scaled_substation_pred" not in known_cols

    cs_cols = get_cold_start_ml_features(include_multiplying_factor=True)
    assert "multiplying_factor" in cs_cols
    assert "substation_60d_slot_median" in cs_cols


def test_recency_weighting_and_leakage_guard() -> None:
    cutoff = datetime(2026, 9, 1, 0, 0, 0)
    ts = pl.Series([cutoff - timedelta(days=60), cutoff - timedelta(days=10), cutoff])
    w = compute_recency_sample_weights(ts, cutoff_time=cutoff, half_life_days=30.0)
    assert w.shape == (3,)
    assert w[0] < w[1] < w[2]
    assert np.isclose(np.mean(w), 1.0, atol=1e-4)

    with pytest.raises(ValueError, match="Recency weighting leakage"):
        compute_recency_sample_weights(pl.Series([cutoff + timedelta(minutes=15)]), cutoff_time=cutoff)


def test_oof_chronology_and_ensemble_constraints() -> None:
    c1 = datetime(2026, 7, 1, 0, 0, 0)
    c2 = datetime(2026, 8, 1, 0, 0, 0)
    oof = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M1", "M2", "M2"],
            "INTERVAL_END_TIME": [
                c1 + timedelta(minutes=15),
                c1 + timedelta(minutes=30),
                c2 + timedelta(minutes=15),
                c2 + timedelta(minutes=30),
            ],
            "fold_month": ["2026-07", "2026-07", "2026-08", "2026-08"],
            "cutoff_time": [c1, c1, c2, c2],
            "Int-kWh-I": [2.0, 4.0, 1.0, 3.0],
            "best_feeder_profile_kwh": [2.0, 2.0, 1.0, 1.0],
            "m_a": [1.0, 3.0, 0.0, 2.0],
            "m_b": [3.0, 5.0, 2.0, 4.0],
        }
    )
    verify_oof_chronology(oof)

    weights, wape = optimize_convex_wape_weights(
        oof["Int-kWh-I"].to_numpy(),
        oof.select(["m_a", "m_b"]).to_numpy(),
        ["m_a", "m_b"],
    )
    assert all(0.0 <= v <= 1.0 for v in weights.values())
    assert np.isclose(sum(weights.values()), 1.0, atol=1e-4)
    assert np.isclose(wape, 0.0, atol=1e-4)

    res = optimize_and_compare_ensembles(oof, ["m_a", "m_b"], fit_months=["2026-07"], eval_months=["2026-08"], eval_label="aug_check")
    assert res["eval_months"] == ["2026-08"]
    assert np.isclose(sum(res["global_weights"].values()), 1.0, atol=1e-4)

    # Leakage violation check
    bad_oof = oof.with_columns(pl.lit(c2 + timedelta(days=5)).alias("cutoff_time"))
    with pytest.raises(ValueError, match="OOF chronology violation"):
        verify_oof_chronology(bad_oof)


def test_disjoint_cold_start_groups() -> None:
    df = pl.DataFrame(
        {
            "METER_CODE": [f"M{i}" for i in range(12)],
            "substation": ["S1"] * 6 + ["S2"] * 6,
        }
    )
    groups = select_disjoint_masked_cold_start_groups(df, n_groups=3, group_size=4, seed=42)
    assert len(groups) == 3
    union_meters = [m for g in groups for m in g]
    assert len(union_meters) == len(set(union_meters)) == 12


def test_quantile_ordering_and_interval_coverage() -> None:
    p10, p50, p90, cross_pct = enforce_monotonic_quantiles(
        np.array([3.0, 1.0]),
        np.array([2.0, 2.0]),
        np.array([1.0, 3.0]),
    )
    assert np.isclose(cross_pct, 50.0)
    assert np.all(p10 <= p50) and np.all(p50 <= p90)

    t0 = datetime(2026, 9, 1, 19, 15)
    t1 = datetime(2026, 9, 1, 3, 15)
    df = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M1"],
            "INTERVAL_END_TIME": [t0, t1],
            "Int-kWh-I": [2.5, 5.0],
            "best_feeder_profile_kwh": [1.0, 0.2],
            "pred_p10": [2.0, 1.0],
            "pred_p50": [2.5, 2.0],
            "pred_p90": [3.0, 3.0],
        }
    )
    rep = evaluate_prediction_intervals(df)
    assert np.isclose(rep["overall"]["empirical_coverage_80_pct"], 50.0)
    assert np.isclose(rep["overall"]["above_p90_pct"], 50.0)
    assert np.isclose(rep["overall"]["mean_interval_width_kwh"], 1.5)


def test_explainability_anomaly_aggregation_and_phase5b_gate() -> None:
    master = _synthetic_master()
    hist = _synthetic_history()
    cutoff = datetime(2026, 9, 10, 0, 0, 0)
    cat_enc = CategoryEncoder.fit(master)
    snaps = FeederHistorySnapshots.fit(hist, master, cutoff_time=cutoff, category_encoder=cat_enc)

    train_sub = hist.filter(pl.col("INTERVAL_END_TIME") <= datetime(2026, 9, 5, 0, 0, 0))
    eval_sub = hist.filter(pl.col("INTERVAL_END_TIME") > datetime(2026, 9, 5, 0, 0, 0))
    known_cols = get_feature_columns(include_oct25=False, include_multiplying_factor=False, lag_mode="direct_precutoff")

    f_train = build_feature_frame_for_slice(train_sub, snaps, cutoff_time=datetime(2026, 8, 1, 0, 0, 0), direct_history_df=hist)
    f_eval = build_feature_frame_for_slice(eval_sub.drop("Int-kWh-I"), snaps, cutoff_time=cutoff, direct_history_df=hist)

    model = LightGBMDemandModel(feature_cols=known_cols, params={"n_estimators": 15, "min_child_samples": 10, "verbosity": -1}).fit(f_train)
    preds_before = model.predict(f_eval)

    # SHAP explainability must not alter predictions
    shap_rep = generate_shap_explainability_report(
        known_model=model,
        eval_df=f_eval,
        sample_size=100,
        peak_sample_size=50,
        n_representative_feeders=2,
    )
    assert preds_before.equals(model.predict(f_eval))
    assert len(shap_rep["top_15_global"]) == 15

    # Anomaly detection flags prolonged zero streak on M5
    anom = detect_feeder_anomalies_pre_cutoff(hist, cutoff_time=cutoff)
    m5_row = anom.filter(pl.col("METER_CODE") == "M5")
    assert m5_row["flag_prolonged_zero_streak"][0] == 1
    summary = summarize_anomaly_impact_on_errors(anom)
    assert summary["anomalous_feeders_flagged"] >= 1

    # Aggregation consistency check
    agg_rep = evaluate_hierarchical_aggregation(eval_sub, preds_before, master, "val_test", model.name)
    assert all(v < 1e-4 for v in agg_rep["additivity_max_abs_diff_kwh"].values())

    # Phase 5B approval gate must reject unauthorized calls
    with pytest.raises(PermissionError, match="disabled by default"):
        run_phase5b_october_inference(authorized=False)

    # October fixed-origin cutoff + cold-start separation + submission key equality check
    oct_cutoff = datetime(2026, 10, 1, 0, 0, 0)
    test_keys = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M_COLD", "M1", "M_COLD"],
            "INTERVAL_END_TIME": [
                datetime(2026, 10, 1, 0, 15),
                datetime(2026, 10, 1, 0, 15),
                datetime(2026, 10, 1, 0, 30),
                datetime(2026, 10, 1, 0, 30),
            ],
        }
    )
    cs_model = build_cold_start_ml_model(include_multiplying_factor=True, params={"n_estimators": 10, "min_child_samples": 10}).fit(f_train)
    oct_preds = predict_october_with_cutoff(test_keys, hist, master, model, cs_model, cutoff_time=oct_cutoff)
    val = validate_submission_against_test_keys(oct_preds, test_keys, expected_rows=4)
    assert val["passed"] is True
    assert val["missing_keys"] == 0 and val["extra_keys"] == 0

    # Confirm perturbing hypothetical > cutoff rows does not affect October predictions
    hist_future = pl.concat(
        [
            hist,
            pl.DataFrame(
                {
                    "METER_CODE": ["M1"],
                    "INTERVAL_END_TIME": [datetime(2026, 10, 1, 0, 15)],
                    "Int-kWh-I": [99999.0],
                }
            ),
        ]
    )
    oct_preds_future = predict_october_with_cutoff(test_keys, hist_future, master, model, cs_model, cutoff_time=oct_cutoff)
    assert oct_preds.equals(oct_preds_future)


def test_cold_start_leakage_prevention_and_pooled_wape() -> None:
    master = _synthetic_master()
    hist = _synthetic_history()
    cutoff = datetime(2026, 9, 5, 0, 0, 0)
    masked_meter = ["M1"]

    # Perturb M1's historical target massively; excluding M1 from snaps & training must produce identical predictions
    hist_clean = hist.filter(~pl.col("METER_CODE").is_in(masked_meter))
    hist_perturbed = hist.with_columns(
        pl.when(pl.col("METER_CODE") == "M1").then(99999.0).otherwise(pl.col("Int-kWh-I")).alias("Int-kWh-I")
    ).filter(~pl.col("METER_CODE").is_in(masked_meter))

    cat_enc = CategoryEncoder.fit(master)
    s1 = FeederHistorySnapshots.fit(hist_clean, master, cutoff_time=cutoff, category_encoder=cat_enc)
    s2 = FeederHistorySnapshots.fit(hist_perturbed, master, cutoff_time=cutoff, category_encoder=cat_enc)
    target = pl.DataFrame({"METER_CODE": ["M1", "M1"], "INTERVAL_END_TIME": [cutoff + timedelta(minutes=15), cutoff + timedelta(minutes=30)]})
    f1 = s1.transform(target, cutoff_time=cutoff)
    f2 = s2.transform(target, cutoff_time=cutoff)
    assert f1.equals(f2)

    # Verify pooled WAPE is demand-weighted rather than unweighted mean of group WAPEs
    # Group 1: actual_sum=10, abs_err=5 -> WAPE=0.50; Group 2: actual_sum=90, abs_err=9 -> WAPE=0.10
    # Mean group WAPE = (0.50 + 0.10)/2 = 0.30, whereas Pooled WAPE = (5 + 9)/(10 + 90) = 0.14
    t_base = datetime(2026, 9, 1, 10, 15)
    pooled_obs = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M2"],
            "INTERVAL_END_TIME": [t_base, t_base],
            "Int-kWh-I": [10.0, 90.0],
            "pred_kwh_import": [15.0, 99.0],
            "multiplying_factor": [100, 400],
            "model": ["test_strat", "test_strat"],
            "group_id": [1, 2],
        }
    )
    per_feeder = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M2"],
            "wape": [0.50, 0.10],
            "mae": [5.0, 9.0],
            "multiplying_factor": [100, 400],
            "model": ["test_strat", "test_strat"],
            "group_id": [1, 2],
        }
    )
    group_rows = [
        {"model": "test_strat", "wape": 0.50, "mae": 5.0, "rmse": 5.0, "peak_wape": 0.50},
        {"model": "test_strat", "wape": 0.10, "mae": 9.0, "rmse": 9.0, "peak_wape": 0.10},
    ]
    res = summarize_pooled_cold_start_metrics(pooled_obs, group_rows, per_feeder, ["test_strat"])
    s = res["overall_strategy_summary"][0]
    assert np.isclose(s["mean_group_wape"], 0.30)
    assert np.isclose(s["pooled_wape"], 0.14)


def test_tier_and_peak_conformal_calibration_and_ordering() -> None:
    # Calibration set: low tier (~0.1 kWh) has tiny residuals, high tier (~4.0 kWh) has larger residuals
    n = 40
    t_peak = [datetime(2026, 8, 1, 19, 15) + timedelta(minutes=15 * i) for i in range(n // 2)]
    t_off = [datetime(2026, 8, 1, 3, 15) + timedelta(minutes=15 * i) for i in range(n // 2)]
    ts = t_peak + t_off
    cal_df = pl.DataFrame(
        {
            "METER_CODE": ["M_LOW"] * (n // 2) + ["M_HIGH"] * (n // 2),
            "INTERVAL_END_TIME": ts,
            "Int-kWh-I": [0.12 if i < n // 2 else 4.8 for i in range(n)],
            "best_feeder_profile_kwh": [0.10 if i < n // 2 else 4.0 for i in range(n)],
        }
    )
    raw_preds = pl.DataFrame(
        {
            "METER_CODE": cal_df["METER_CODE"],
            "INTERVAL_END_TIME": ts,
            "pred_p10": [0.08 if i < n // 2 else 3.5 for i in range(n)],
            "pred_p50": [0.10 if i < n // 2 else 4.0 for i in range(n)],
            "pred_p90": [0.11 if i < n // 2 else 4.2 for i in range(n)],
        }
    )

    spec_tier = fit_conformal_calibration_spec(cal_df, raw_preds, mode="tier_normalized", target_coverage=0.80, min_group_rows=5)
    assert spec_tier["tier_margins"]["tier_high_ge_1.50"] > spec_tier["tier_margins"]["tier_low_lt_0.25"]

    spec_tp = fit_conformal_calibration_spec(cal_df, raw_preds, mode="tier_peak_normalized", target_coverage=0.80, min_group_rows=5)
    cal_out, _ = apply_conformal_calibration_spec(cal_df, raw_preds, spec_tp)
    assert (cal_out["pred_p10"] <= cal_out["pred_p50"]).all()
    assert (cal_out["pred_p50"] <= cal_out["pred_p90"]).all()
    assert (cal_out["pred_p10"] >= 0.0).all()


def test_anomaly_audit_count_reconciliation() -> None:
    # 4 audited meters: M1 (clean, in val), M2 (flagged, in val), M3 (flagged, absent from val), M4 (clean, absent from val)
    # Plus M_NEW in val without pre-cutoff history -> total val = 3 (2 audited + 1 new)
    anom = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M2", "M3", "M4"],
            "hist_obs_count": [100, 100, 100, 100],
            "obs_28d": [100, 100, 10, 100],
            "missing_pct_28d": [0.0, 0.0, 90.0, 0.0],
            "max_zero_streak_28d": [0, 20, 0, 0],
            "level_shift_ratio_7d_vs_28d": [0.0, 0.1, 0.0, 0.0],
            "spike_rate_28d_pct": [0.0, 0.0, 0.0, 0.0],
            "peak_ratio_shift": [0.0, 0.0, 0.0, 0.0],
            "flag_high_missing_28d": [0, 0, 1, 0],
            "flag_prolonged_zero_streak": [0, 1, 0, 0],
            "flag_sudden_level_shift": [0, 0, 0, 0],
            "flag_abnormal_spikes_28d": [0, 0, 0, 0],
            "flag_unusual_peak_ratio": [0, 0, 0, 0],
            "anomaly_flag_count": [0, 1, 1, 0],
            "is_anomalous_feeder": [0, 1, 1, 0],
        }
    )
    per_feeder_val = pl.DataFrame(
        {
            "METER_CODE": ["M1", "M2", "M_NEW"],
            "wape": [0.15, 0.30, 0.50],
            "actual_sum_kwh": [100.0, 100.0, 50.0],
            "pred_sum_kwh": [100.0, 110.0, 60.0],
        }
    )
    rep = summarize_anomaly_impact_on_errors(anom, per_feeder_val)
    rec = rep["validation_reconciliation"]
    assert rec["total_feeders_audited_pre_cutoff"] == 4
    assert rec["total_feeders_in_validation_split"] == 3
    assert rec["audited_and_in_validation"] == 2
    assert rec["audited_but_absent_from_validation"] == 2
    assert rec["in_validation_without_pre_cutoff_history"] == 1
    assert rep["mutually_exclusive_flag_groups"]["total_check"] == 4


def test_submission_dtype_validation_and_calibration_config() -> None:
    import json
    from src.utils.paths import PROJECT_ROOT

    test_keys = pl.DataFrame(
        {
            "METER_CODE": pl.Series(["M1", "M2"], dtype=pl.String),
            "INTERVAL_END_TIME": pl.Series(
                [datetime(2026, 10, 1, 0, 15), datetime(2026, 10, 1, 0, 30)],
                dtype=pl.Datetime("us", time_zone=None),
            ),
        }
    )
    valid_preds = test_keys.with_columns(pl.Series("pred_kwh_import", [1.5, 2.5], dtype=pl.Float64))
    ok = validate_submission_against_test_keys(valid_preds, test_keys, expected_rows=2)
    assert ok["passed"] is True
    assert ok["errors"] == []

    # Wrong METER_CODE dtype
    bad_meter = pl.DataFrame(
        {
            "METER_CODE": pl.Series([1, 2], dtype=pl.Int64),
            "INTERVAL_END_TIME": test_keys["INTERVAL_END_TIME"],
            "pred_kwh_import": valid_preds["pred_kwh_import"],
        }
    )
    r_meter = validate_submission_against_test_keys(bad_meter, test_keys, expected_rows=2)
    assert r_meter["passed"] is False
    assert any("METER_CODE must have dtype pl.String" in e for e in r_meter["errors"])

    # Wrong INTERVAL_END_TIME time_unit ("ns") and timezone ("UTC") and String
    bad_ns = valid_preds.with_columns(pl.col("INTERVAL_END_TIME").dt.cast_time_unit("ns"))
    r_ns = validate_submission_against_test_keys(bad_ns, test_keys, expected_rows=2)
    assert r_ns["passed"] is False
    assert any("INTERVAL_END_TIME must have dtype Datetime('us', time_zone=None)" in e for e in r_ns["errors"])

    bad_tz = valid_preds.with_columns(pl.col("INTERVAL_END_TIME").dt.replace_time_zone("UTC"))
    r_tz = validate_submission_against_test_keys(bad_tz, test_keys, expected_rows=2)
    assert r_tz["passed"] is False
    assert any("INTERVAL_END_TIME must have dtype Datetime('us', time_zone=None)" in e for e in r_tz["errors"])

    bad_ts_str = valid_preds.with_columns(pl.col("INTERVAL_END_TIME").dt.to_string("%Y-%m-%d %H:%M:%S"))
    r_ts_str = validate_submission_against_test_keys(bad_ts_str, test_keys, expected_rows=2)
    assert r_ts_str["passed"] is False
    assert any("INTERVAL_END_TIME must have dtype Datetime('us', time_zone=None)" in e for e in r_ts_str["errors"])

    # Wrong pred_kwh_import dtypes (Float32, Int64, String)
    for dtype_bad in (pl.Float32, pl.Int64):
        bad_pred = valid_preds.with_columns(pl.col("pred_kwh_import").cast(dtype_bad))
        r_pred = validate_submission_against_test_keys(bad_pred, test_keys, expected_rows=2)
        assert r_pred["passed"] is False
        assert any("pred_kwh_import must have dtype pl.Float64" in e for e in r_pred["errors"])

    bad_pred_str = valid_preds.with_columns(pl.Series("pred_kwh_import", ["1.5", "2.5"], dtype=pl.String))
    r_pred_str = validate_submission_against_test_keys(bad_pred_str, test_keys, expected_rows=2)
    assert r_pred_str["passed"] is False
    assert any("pred_kwh_import must have dtype pl.Float64" in e for e in r_pred_str["errors"])

    # Verify calibration_mode persisted in Phase 5 YAML config and manifest without enabling Phase 5B
    p5_cfg = load_phase5_config()
    assert p5_cfg["uncertainty"]["calibration_mode"] == "tier_additive_oof3m"
    assert p5_cfg["toggles"]["enable_phase5b_inference"] is False

    manifest_path = PROJECT_ROOT / "artifacts" / "phase5" / "phase5_selection_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["calibration_mode"] == "tier_additive_oof3m"
        assert manifest["phase5b_status"] == "DISABLED_AWAITING_USER_APPROVAL"
        assert manifest["selected_cold_start_model"] == "lgbm_cold_start_with_mf"
        weights = manifest["selected_october_ensemble_weights"]
        assert np.isclose(sum(weights.values()), 1.0, atol=1e-6)
