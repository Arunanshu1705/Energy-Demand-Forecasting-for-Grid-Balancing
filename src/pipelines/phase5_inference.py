"""Phase 5B Approval-Gated October 2026 Inference & Submission Validation (disabled by default)."""

from __future__ import annotations

import gc
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.data.loader import (
    TARGET_COLUMN,
    identify_cold_start_feeders,
    list_split_files,
    load_feeder_master,
    load_split_joined,
    scan_load_survey,
)
from src.features.horizon_features import (
    CategoryEncoder,
    FeederHistorySnapshots,
    RecursiveLagEngine,
    get_feature_columns,
)
from src.models.baselines import FeederSeasonalProfileBaseline
from src.models.catboost_model import CATBOOST_AVAILABLE, CatBoostDemandModel
from src.models.cold_start import build_cold_start_ml_model
from src.models.ensemble_optimizer import apply_weights_to_df
from src.models.lgbm_model import LightGBMDemandModel
from src.models.xgb_model import XGBoostDemandModel
from src.pipelines.phase4_pipeline import _swap_roll_lags_to_std_names, build_feature_frame_for_slice
from src.pipelines.phase5_pipeline import build_tagged_training_panel, load_phase5_config
from src.utils.config import PipelineConfig, load_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_output_dir, ensure_parent_dir

logger = get_logger(__name__)

SUBMISSION_COLUMNS: tuple[str, ...] = ("METER_CODE", "INTERVAL_END_TIME", "pred_kwh_import")


def validate_submission_against_test_keys(
    preds_df: pl.DataFrame,
    test_keys_df: pl.DataFrame,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """
    Strictly validate submission schema, key equality against original test keys,
    naive IST timestamp dtype, non-negativity, and finite values.
    """
    errors: list[str] = []

    if tuple(preds_df.columns) != SUBMISSION_COLUMNS:
        errors.append(f"Columns must be exactly {SUBMISSION_COLUMNS}, got {tuple(preds_df.columns)}")
        return {
            "passed": False,
            "row_count": preds_df.height,
            "duplicate_keys": 0,
            "missing_keys": test_keys_df.height,
            "extra_keys": preds_df.height,
            "errors": errors,
        }

    if expected_rows is not None and preds_df.height != expected_rows:
        errors.append(f"Row count mismatch: expected {expected_rows:,}, got {preds_df.height:,}")

    if preds_df.height != test_keys_df.height:
        errors.append(f"Test key count mismatch: test has {test_keys_df.height:,}, preds has {preds_df.height:,}")

    meter_dtype = preds_df.schema.get("METER_CODE")
    if meter_dtype != pl.String:
        errors.append(f"METER_CODE must have dtype pl.String, got {meter_dtype}")

    ts_dtype = preds_df.schema.get("INTERVAL_END_TIME")
    if not isinstance(ts_dtype, pl.Datetime) or ts_dtype.time_unit != "us" or ts_dtype.time_zone is not None:
        errors.append(f"INTERVAL_END_TIME must have dtype Datetime('us', time_zone=None), got {ts_dtype}")

    pred_dtype = preds_df.schema.get("pred_kwh_import")
    if pred_dtype != pl.Float64:
        errors.append(f"pred_kwh_import must have dtype pl.Float64, got {pred_dtype}")

    if preds_df["METER_CODE"].null_count() > 0 or preds_df["INTERVAL_END_TIME"].null_count() > 0:
        errors.append("Null keys detected in submission.")

    dup_count = preds_df.height - preds_df.unique(subset=["METER_CODE", "INTERVAL_END_TIME"]).height
    if dup_count > 0:
        errors.append(f"Duplicate keys detected in submission: {dup_count:,}")

    # Exact key set equality against original test keys (only when key dtypes match test_keys_df)
    key_dtypes_match = (
        meter_dtype == test_keys_df.schema.get("METER_CODE")
        and ts_dtype == test_keys_df.schema.get("INTERVAL_END_TIME")
    )
    if key_dtypes_match:
        missing_keys = test_keys_df.join(preds_df.select(["METER_CODE", "INTERVAL_END_TIME"]), on=["METER_CODE", "INTERVAL_END_TIME"], how="anti").height
        extra_keys = preds_df.join(test_keys_df.select(["METER_CODE", "INTERVAL_END_TIME"]), on=["METER_CODE", "INTERVAL_END_TIME"], how="anti").height
        if missing_keys > 0 or extra_keys > 0:
            errors.append(f"Key alignment mismatch: missing_keys={missing_keys:,}, extra_keys={extra_keys:,}")
    else:
        missing_keys = test_keys_df.height
        extra_keys = preds_df.height

    pred_col = preds_df["pred_kwh_import"]
    if pred_col.null_count() > 0:
        errors.append(f"Null predictions found: {pred_col.null_count():,}")
    elif pred_dtype in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int16, pl.Int8, pl.UInt64, pl.UInt32):
        arr = pred_col.to_numpy()
        if not np.all(np.isfinite(arr)):
            errors.append("Non-finite predictions (NaN/Inf) found.")
        if np.any(arr < 0.0):
            errors.append("Negative predictions found.")

    return {
        "passed": len(errors) == 0,
        "row_count": preds_df.height,
        "duplicate_keys": dup_count,
        "missing_keys": missing_keys,
        "extra_keys": extra_keys,
        "errors": errors,
    }


def predict_october_with_cutoff(
    test_keys_df: pl.DataFrame,
    history_df: pl.DataFrame,
    master_df: pl.DataFrame,
    known_model: Any,
    cold_start_model: Any,
    cutoff_time: datetime = datetime(2026, 10, 1, 0, 0, 0),
    oct25_history_df: pl.DataFrame | None = None,
    interval_minutes: int = 15,
) -> pl.DataFrame:
    """
    Generate October predictions using strictly <= cutoff_time history and separating
    known-feeder vs cold-start inference paths.
    """
    if test_keys_df.columns != ["METER_CODE", "INTERVAL_END_TIME"] and set(test_keys_df.columns) != {"METER_CODE", "INTERVAL_END_TIME"}:
        # Ensure no target column is ever read/used from test keys
        test_keys_df = test_keys_df.select(["METER_CODE", "INTERVAL_END_TIME"])

    hist_pre = history_df.filter(pl.col("INTERVAL_END_TIME") <= cutoff_time)
    cat_enc = CategoryEncoder.fit(master_df)
    snaps = FeederHistorySnapshots.fit(
        history=hist_pre,
        master_df=master_df,
        cutoff_time=cutoff_time,
        oct25_history=oct25_history_df,
        interval_minutes=interval_minutes,
        category_encoder=cat_enc,
    )
    feats = build_feature_frame_for_slice(
        target_df=test_keys_df,
        snapshots=snaps,
        cutoff_time=cutoff_time,
        rolling_history_df=None,
        direct_history_df=hist_pre,
        interval_minutes=interval_minutes,
    )

    known_feats = feats.filter(pl.col("is_cold_start_feeder") == 0)
    cold_feats = feats.filter(pl.col("is_cold_start_feeder") == 1)

    parts: list[pl.DataFrame] = []
    if known_feats.height > 0:
        parts.append(known_model.predict(known_feats))
    if cold_feats.height > 0:
        parts.append(cold_start_model.predict(cold_feats))

    combined = pl.concat(parts, how="vertical") if parts else pl.DataFrame(
        schema={"METER_CODE": pl.String, "INTERVAL_END_TIME": pl.Datetime("us"), "pred_kwh_import": pl.Float64}
    )

    # Restore exact row order of test_keys_df
    return test_keys_df.select(["METER_CODE", "INTERVAL_END_TIME"]).join(
        combined,
        on=["METER_CODE", "INTERVAL_END_TIME"],
        how="left",
        maintain_order="left",
    )


def run_phase5b_october_inference(
    authorized: bool = False,
    config: PipelineConfig | None = None,
) -> Path:
    """
    Execute Phase 5B final October 2026 inference ONLY when explicitly authorized.

    Generates <TeamID>_S1_predictions.parquet under outputs/predictions/ and validates all 3,771,493 keys.
    """
    p5_cfg = load_phase5_config()
    if not authorized or not p5_cfg["toggles"].get("enable_phase5b_inference", False):
        raise PermissionError(
            "Phase 5B October inference is disabled by default. Explicit user approval "
            "(`authorized=True` and `enable_phase5b_inference: true`) is required before execution."
        )

    cfg = config or load_config()
    if cfg.team_id == "TEAM_GRIDPULSE":
        logger.warning(
            "GRIDPULSE_TEAM_ID is still using placeholder '%s'; "
            "confirm official registered Team ID before final hackathon submission.",
            cfg.team_id,
        )

    oct_cutoff = datetime.fromisoformat(p5_cfg["eval_cutoffs"]["test_oct"])
    manifest_path = cfg.artifacts_dir / "phase5" / "phase5_selection_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Phase 5A selection manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    master_df = load_feeder_master(cfg)
    cat_encoder = CategoryEncoder.fit(master_df)
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    all_hist_files = list_split_files("train", cfg) + list_split_files("val", cfg)

    known_cols = get_feature_columns(
        include_oct25=bool(p5_cfg["known_feeder_features"]["include_oct2025"]),
        include_multiplying_factor=bool(p5_cfg["known_feeder_features"]["include_multiplying_factor"]),
        lag_mode=str(p5_cfg["known_feeder_features"]["lag_mode"]),
    )
    day_ahead_cols = get_feature_columns(include_oct25=True, include_multiplying_factor=False, lag_mode="day_ahead_lags")

    best_obj = manifest["best_known_feeder_objective"]
    lgb_params = {**p5_cfg["base_lgbm_params"], **p5_cfg["objectives"][best_obj]}
    weights: dict[str, float] = manifest["selected_october_ensemble_weights"]

    # Stage 1: Build October training panel and fit all ML models BEFORE constructing test_feats
    # so oct_train_panel and the 3.77M-row test feature frame are never co-resident in RAM.
    logger.info("Phase 5B: Building October training panel (months=%s)...", p5_cfg["training"]["oct_train_months"])
    oct_train_panel = build_tagged_training_panel(
        cfg=cfg,
        master_df=master_df,
        cat_encoder=cat_encoder,
        months=p5_cfg["training"]["oct_train_months"],
        sample_stride_15m=int(p5_cfg["training"]["sample_stride_15m"]),
        recency_half_life_days=float(p5_cfg["training"]["recency_half_life_days"]),
        max_lookback_days=int(p5_cfg["training"]["snapshot_max_lookback_days"]),
    )

    m_lgb: LightGBMDemandModel | None = None
    m_xgb: XGBoostDemandModel | None = None
    m_cb: CatBoostDemandModel | None = None
    m_rec: LightGBMDemandModel | None = None
    m_seas: FeederSeasonalProfileBaseline | None = None

    if weights.get("lgbm_direct", 0.0) > 0.0:
        m_lgb = LightGBMDemandModel(name="oct_lgbm", feature_cols=known_cols, params=lgb_params).fit(oct_train_panel)
    if weights.get("xgb_direct", 0.0) > 0.0:
        m_xgb = XGBoostDemandModel(name="oct_xgb", feature_cols=known_cols, params=p5_cfg["base_xgb_params"]).fit(oct_train_panel)
    if CATBOOST_AVAILABLE and weights.get("catboost_direct", 0.0) > 0.0:
        m_cb = CatBoostDemandModel(name="oct_cb", feature_cols=known_cols, params=p5_cfg["base_catboost_params"]).fit(oct_train_panel)
    if weights.get("lgbm_day_ahead_recursive", 0.0) > 0.0:
        roll_panel = _swap_roll_lags_to_std_names(oct_train_panel)
        m_rec = LightGBMDemandModel(name="oct_rec", feature_cols=day_ahead_cols, params=lgb_params).fit(roll_panel)
        del roll_panel
        gc.collect()

    cs_model = build_cold_start_ml_model(include_multiplying_factor=True).fit(oct_train_panel)
    del oct_train_panel
    gc.collect()

    if weights.get("feeder_seasonal_profile", 0.0) > 0.0:
        hist_lf = load_split_joined(all_hist_files, columns=train_cols, join_master=True, sort_chronological=False, config=cfg, lazy=True)
        m_seas = FeederSeasonalProfileBaseline().fit(hist_lf, cfg.interval_minutes)
        del hist_lf
        gc.collect()

    # Stage 2: Fit pre-cutoff snapshots (<= 2026-10-01 00:00:00) and build 3.77M-row October features
    oct25_path = cfg.train_dir / "2025-10.parquet"
    oct25_lf = scan_load_survey(oct25_path, columns=train_cols, config=cfg) if oct25_path.exists() else None
    oct_snaps = FeederHistorySnapshots.fit(
        history=scan_load_survey(all_hist_files, columns=train_cols, config=cfg),
        master_df=master_df,
        cutoff_time=oct_cutoff,
        oct25_history=oct25_lf,
        interval_minutes=cfg.interval_minutes,
        recency_half_life_days=float(p5_cfg["training"]["recency_half_life_days"]),
        max_lookback_days=int(p5_cfg["training"]["snapshot_max_lookback_days"]),
        category_encoder=cat_encoder,
    )
    del oct25_lf, master_df, cat_encoder

    lag_start = oct_cutoff - timedelta(days=35)
    pre_oct_hist = scan_load_survey(all_hist_files[-2:], columns=train_cols, start_time=lag_start, end_time=oct_cutoff, config=cfg).collect()

    test_keys_df = pl.read_parquet(cfg.test_path, columns=["METER_CODE", "INTERVAL_END_TIME"])
    test_feats = build_feature_frame_for_slice(
        target_df=test_keys_df,
        snapshots=oct_snaps,
        cutoff_time=oct_cutoff,
        rolling_history_df=None,
        direct_history_df=pre_oct_hist,
        interval_minutes=cfg.interval_minutes,
    )
    del oct_snaps
    if m_rec is None:
        del pre_oct_hist
        pre_oct_hist = None
    gc.collect()

    known_mask = test_feats["is_cold_start_feeder"] == 0
    known_feats = test_feats.filter(known_mask)
    cold_feats = test_feats.filter(~known_mask)
    del test_feats, known_mask
    gc.collect()

    # Stage 3: Score known feeders with fitted ensemble components and free each component immediately
    comp_df = known_feats.select(["METER_CODE", "INTERVAL_END_TIME"])
    if m_lgb is not None:
        comp_df = comp_df.with_columns(m_lgb.predict(known_feats)["pred_kwh_import"].alias("lgbm_direct"))
        del m_lgb
        gc.collect()
    if m_xgb is not None:
        comp_df = comp_df.with_columns(m_xgb.predict(known_feats)["pred_kwh_import"].alias("xgb_direct"))
        del m_xgb
        gc.collect()
    if m_cb is not None:
        comp_df = comp_df.with_columns(m_cb.predict(known_feats)["pred_kwh_import"].alias("catboost_direct"))
        del m_cb
        gc.collect()
    if m_rec is not None and pre_oct_hist is not None:
        rec_eng = RecursiveLagEngine(lag_steps=(96, 672, 2688), interval_minutes=cfg.interval_minutes)
        p_rec = rec_eng.predict_recursive(known_feats, pre_oct_hist, oct_cutoff, day_ahead_cols, m_rec.predict_raw, step_size=96)
        comp_df = comp_df.join(p_rec.rename({"pred_kwh_import": "lgbm_day_ahead_recursive"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
        del m_rec, rec_eng, p_rec, pre_oct_hist
        gc.collect()
    if m_seas is not None:
        p_seas = m_seas.predict(known_feats.select(["METER_CODE", "INTERVAL_END_TIME", "circle", "division", "substation"]))
        comp_df = comp_df.join(p_seas.rename({"pred_kwh_import": "feeder_seasonal_profile"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
        del m_seas, p_seas
        gc.collect()

    known_pred_series = apply_weights_to_df(comp_df, weights)
    known_preds = comp_df.select(["METER_CODE", "INTERVAL_END_TIME"]).with_columns(known_pred_series.alias("pred_kwh_import"))
    del comp_df, known_feats, known_pred_series
    gc.collect()

    # Stage 4: Dedicated cold-start inference path for the 7 cold-start meters
    cold_preds = cs_model.predict(cold_feats)
    del cold_feats, cs_model
    gc.collect()

    combined_preds = pl.concat([known_preds, cold_preds], how="vertical")
    del known_preds, cold_preds
    all_preds = test_keys_df.join(
        combined_preds,
        on=["METER_CODE", "INTERVAL_END_TIME"],
        how="left",
        maintain_order="left",
    ).select(list(SUBMISSION_COLUMNS))
    del combined_preds
    gc.collect()

    val_rep = validate_submission_against_test_keys(all_preds, test_keys_df, expected_rows=cfg.expected_test_rows)
    if not val_rep["passed"]:
        raise RuntimeError(f"October submission validation failed: {val_rep['errors']}")

    pred_dir = ensure_output_dir("predictions")
    out_file = pred_dir / f"{cfg.team_id}_S1_predictions.parquet"
    ensure_parent_dir(out_file)
    all_preds.write_parquet(out_file)
    logger.info("Saved validated October submission to %s (%s rows)", out_file, f"{all_preds.height:,}")
    return out_file
