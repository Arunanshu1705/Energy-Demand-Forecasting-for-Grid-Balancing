"""Phase 4 Forecasting Framework: Protocol A/B Evaluation, ML Models, Ablation, Cold-Start & Ensembles."""

from __future__ import annotations

import gc
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
import yaml

from src.data.loader import (
    TARGET_COLUMN,
    identify_cold_start_feeders,
    list_split_files,
    load_feeder_master,
    load_split_joined,
    scan_load_survey,
)
from src.evaluation.metrics import compute_wape
from src.evaluation.protocols import (
    DEFAULT_PEAK_HOURS_IST,
    PROTOCOL_GUIDE_NOTES,
    ProtocolEvaluationResult,
    evaluate_protocol_predictions,
    measure_peak_memory_and_time,
    verify_fixed_origin_no_leakage,
)
from src.features.horizon_features import (
    CategoryEncoder,
    FeederHistorySnapshots,
    RecursiveLagEngine,
    add_cutoff_safe_lags_and_flags,
    get_feature_columns,
)
from src.features.profiles import HierarchicalProfiles
from src.models.baselines import (
    FeederSeasonalProfileBaseline,
    HistoricalTodDowBaseline,
    Previous28DayBaseline,
    PreviousWeekBaseline,
)
from src.models.catboost_model import CATBOOST_AVAILABLE, CatBoostDemandModel
from src.models.cold_start import (
    build_cold_start_ml_model,
    predict_hierarchy_fallback,
    select_simulated_cold_start_feeders,
)
from src.models.ensemble import combine_prediction_frames, optimize_blend_weights
from src.models.lgbm_model import LightGBMDemandModel
from src.models.xgb_model import XGBoostDemandModel
from src.utils.config import PipelineConfig, load_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_artifact_dir, ensure_dir, ensure_output_dir, ensure_parent_dir

logger = get_logger(__name__)


def load_phase4_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load configs/phase4.yaml settings."""
    repo_cfg = load_config()
    path = Path(config_path) if config_path else (repo_cfg.repo_root / "configs" / "phase4.yaml")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)["phase4"]


def _month_file_for_name(cfg: PipelineConfig, ym: str) -> Path:
    train_p = cfg.train_dir / f"{ym}.parquet"
    if train_p.exists():
        return train_p
    val_p = cfg.val_dir / f"{ym}.parquet"
    if val_p.exists():
        return val_p
    raise FileNotFoundError(f"Monthly parquet for {ym} not found in train/ or val/.")


def _list_history_files_before(cfg: PipelineConfig, target_ym: str) -> list[Path]:
    all_files = sorted(list(cfg.train_dir.glob("*.parquet")) + list(cfg.val_dir.glob("*.parquet")))
    return [p for p in all_files if p.stem < target_ym]


def _fold_cutoff_for_ym(ym: str) -> datetime:
    year, month = map(int, ym.split("-"))
    return datetime(year, month, 1, 0, 0, 0)


def build_feature_frame_for_slice(
    target_df: pl.DataFrame,
    snapshots: FeederHistorySnapshots,
    cutoff_time: datetime,
    rolling_history_df: pl.DataFrame | None = None,
    direct_history_df: pl.DataFrame | None = None,
    interval_minutes: int = 15,
) -> pl.DataFrame:
    """
    Build unified feature DataFrame for a target slice.

    Produces:
      - Calendar, horizon, metadata, multi-window, recency, and Oct 2025 features
      - Direct pre-cutoff lags (`lag_672`, `lag_2688`, `lag_*_is_missing`)
      - Optionally rolling actual lags (`roll_lag_1`, `roll_lag_4`, `roll_lag_96`, `roll_lag_672`, `roll_lag_2688`)
        strictly < target_ts for Protocol A / Recursive training.
    """
    feat_df = snapshots.transform(target_df, cutoff_time=cutoff_time)

    # Protocol B direct pre-cutoff lags (strictly <= cutoff_time)
    if direct_history_df is not None:
        feat_df = add_cutoff_safe_lags_and_flags(
            target_df=feat_df,
            history_df=direct_history_df,
            lag_steps=(672, 2688),
            interval_minutes=interval_minutes,
            cutoff_time=cutoff_time,
        )
    else:
        feat_df = feat_df.with_columns(
            pl.lit(None, dtype=pl.Float32).alias("lag_672"),
            pl.lit(None, dtype=pl.Float32).alias("lag_2688"),
            pl.lit(1, dtype=pl.Int8).alias("lag_672_is_missing"),
            pl.lit(1, dtype=pl.Int8).alias("lag_2688_is_missing"),
        )

    # Optional rolling lags (for Protocol A / Recursive training only; prefixed with roll_lag_)
    if rolling_history_df is not None:
        lagged = add_cutoff_safe_lags_and_flags(
            target_df=target_df.select(["METER_CODE", "INTERVAL_END_TIME"]),
            history_df=rolling_history_df,
            lag_steps=(1, 4, 96, 672, 2688),
            interval_minutes=interval_minutes,
            cutoff_time=None,
        )
        rename_map = {}
        for s in (1, 4, 96, 672, 2688):
            rename_map[f"lag_{s}"] = f"roll_lag_{s}"
            rename_map[f"lag_{s}_is_missing"] = f"roll_lag_{s}_is_missing"
        lagged = lagged.rename(rename_map)
        feat_df = feat_df.join(lagged, on=["METER_CODE", "INTERVAL_END_TIME"], how="left")

    return feat_df


def build_multi_origin_training_panel(
    cfg: PipelineConfig,
    master_df: pl.DataFrame,
    cat_encoder: CategoryEncoder,
    train_months: Sequence[str],
    sample_stride_15m: int = 6,
    recency_half_life_days: float = 21.0,
    max_lookback_days: int = 90,
) -> pl.DataFrame:
    """
    Build a memory-efficient multi-origin training dataset across chronological months.

    For each month `ym`, snapshots are fitted strictly <= first day of `ym`, and target rows
    are sampled deterministically with rotating slot stride `(slot_15m + month) % stride == 0`
    so every 15-minute slot is covered across folds while staying compact in RAM.
    """
    oct25_path = cfg.train_dir / "2025-10.parquet"
    oct25_lf = (
        scan_load_survey(oct25_path, columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN], config=cfg)
        if oct25_path.exists()
        else None
    )
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    fold_frames: list[pl.DataFrame] = []

    for ym in train_months:
        fold_cutoff = _fold_cutoff_for_ym(ym)
        hist_files = _list_history_files_before(cfg, ym)
        target_file = _month_file_for_name(cfg, ym)
        month_num = int(ym.split("-")[1])

        logger.info("Building training fold %s (cutoff=%s, hist_files=%d)...", ym, fold_cutoff, len(hist_files))
        hist_lf = scan_load_survey(hist_files, columns=train_cols, config=cfg)
        snaps = FeederHistorySnapshots.fit(
            history=hist_lf,
            master_df=master_df,
            cutoff_time=fold_cutoff,
            oct25_history=oct25_lf,
            interval_minutes=cfg.interval_minutes,
            recency_half_life_days=recency_half_life_days,
            max_lookback_days=max_lookback_days,
            category_encoder=cat_encoder,
        )

        # Load target month and sample deterministically by rotating 15m slot
        month_df = pl.read_parquet(target_file, columns=train_cols)
        start_expr = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)
        slot_expr = (start_expr.dt.hour().cast(pl.Int16) * 4) + (start_expr.dt.minute().cast(pl.Int16) // 15)
        sampled_df = (
            month_df.with_columns(slot_expr.alias("_slot"))
            .filter(((pl.col("_slot") + month_num) % sample_stride_15m) == 0)
            .drop("_slot")
        )

        # Trailing 35 days before fold_cutoff for exact pre-cutoff & rolling lags
        lag_start = fold_cutoff - timedelta(days=35)
        prev_hist = (
            scan_load_survey(hist_files[-2:], columns=train_cols, start_time=lag_start, end_time=fold_cutoff, config=cfg)
            .collect()
        )
        rolling_hist = pl.concat([prev_hist, month_df], how="vertical")

        fold_feat = build_feature_frame_for_slice(
            target_df=sampled_df,
            snapshots=snaps,
            cutoff_time=fold_cutoff,
            rolling_history_df=rolling_hist,
            direct_history_df=prev_hist,
            interval_minutes=cfg.interval_minutes,
        )
        fold_frames.append(fold_feat)
        del month_df, sampled_df, prev_hist, rolling_hist, snaps
        gc.collect()

    panel = pl.concat(fold_frames, how="vertical_relaxed")
    logger.info("Assembled multi-origin training panel: %s rows x %d cols", f"{panel.height:,}", len(panel.columns))
    return panel


def _swap_roll_lags_to_std_names(df: pl.DataFrame) -> pl.DataFrame:
    """Return view where roll_lag_* columns replace lag_* for Protocol A / Recursive training."""
    drop_existing = [c for c in ("lag_672", "lag_2688", "lag_672_is_missing", "lag_2688_is_missing") if c in df.columns]
    out = df.drop(drop_existing)
    rename_map = {
        f"roll_lag_{s}": f"lag_{s}" for s in (1, 4, 96, 672, 2688) if f"roll_lag_{s}" in out.columns
    }
    rename_map.update(
        {
            f"roll_lag_{s}_is_missing": f"lag_{s}_is_missing"
            for s in (1, 4, 96, 672, 2688)
            if f"roll_lag_{s}_is_missing" in out.columns
        }
    )
    return out.rename(rename_map)


def _evaluate_baselines_for_split(
    cfg: PipelineConfig,
    train_lf: pl.LazyFrame,
    eval_df: pl.DataFrame,
    rolling_hist: pl.DataFrame,
    direct_hist: pl.DataFrame,
    cutoff_time: datetime,
    split_label: str,
    peak_hours: Sequence[int],
    cold_start_meters: Sequence[str] | None = None,
) -> tuple[list[ProtocolEvaluationResult], dict[str, pl.DataFrame]]:
    """Benchmark all four Phase 2 baselines under both Protocol A and Protocol B."""
    profiles = HierarchicalProfiles.fit(train_lf, interval_minutes=cfg.interval_minutes)
    baselines = [
        PreviousWeekBaseline().fit(train_lf, cfg.interval_minutes, profiles=profiles),
        Previous28DayBaseline().fit(train_lf, cfg.interval_minutes, profiles=profiles),
        HistoricalTodDowBaseline().fit(train_lf, cfg.interval_minutes, profiles=profiles),
        FeederSeasonalProfileBaseline().fit(train_lf, cfg.interval_minutes, profiles=profiles),
    ]
    eval_targets = eval_df.drop(TARGET_COLUMN)
    records: list[ProtocolEvaluationResult] = []
    cached_preds: dict[str, pl.DataFrame] = {}

    for proto_name, hist_arg, use_cutoff in [
        ("Protocol_A_Rolling", rolling_hist, None),
        ("Protocol_B_FixedOrigin", direct_hist, cutoff_time),
    ]:
        for model in baselines:
            use_hist = hist_arg if isinstance(model, (PreviousWeekBaseline, Previous28DayBaseline)) else None
            preds, pred_s, mem_mb = measure_peak_memory_and_time(
                lambda m=model, h=use_hist, c=use_cutoff: m.predict(eval_targets, history_df=h, cutoff_time=c)
            )
            if proto_name == "Protocol_B_FixedOrigin":
                cached_preds[model.name] = preds
            res, _ = evaluate_protocol_predictions(
                eval_df=eval_df,
                preds_df=preds,
                protocol=proto_name,
                model_name=model.name,
                split_label=split_label,
                cutoff_time=use_cutoff,
                peak_hours=peak_hours,
                interval_minutes=cfg.interval_minutes,
                cold_start_meters=cold_start_meters,
                predict_seconds=pred_s,
                peak_memory_mb=mem_mb,
            )
            records.append(res)
    return records, cached_preds


def run_cold_start_benchmark(
    cfg: PipelineConfig,
    p4_cfg: dict[str, Any],
    master_df: pl.DataFrame,
    cat_encoder: CategoryEncoder,
    aug_train_panel: pl.DataFrame,
    aug_df: pl.DataFrame,
    aug_snaps_full: FeederHistorySnapshots,
    oct25_lf: pl.LazyFrame | None,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """
    Evaluate 7 cold-start strategies on 21 simulated cold-start feeders in val_aug
    (history strictly masked before snapshot fitting) and audit the 7 real Oct 2026 cold-start feeders.
    """
    aug_cutoff = datetime.fromisoformat(p4_cfg["eval_cutoffs"]["val_aug"])
    peak_hours = tuple(p4_cfg["peak_hours_ist"])
    n_sim = int(p4_cfg["cold_start"]["n_simulated_feeders"])
    sim_meters = select_simulated_cold_start_feeders(aug_df, n_feeders=n_sim, seed=cfg.random_seed)

    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    # Fit uncorrupted snapshots EXCLUDING the simulated cold-start meters from training history
    train_lf_masked = scan_load_survey("train", columns=train_cols, config=cfg).filter(
        ~pl.col("METER_CODE").is_in(sim_meters)
    )
    masked_snaps = FeederHistorySnapshots.fit(
        history=train_lf_masked,
        master_df=master_df,
        cutoff_time=aug_cutoff,
        oct25_history=oct25_lf,
        interval_minutes=cfg.interval_minutes,
        recency_half_life_days=float(p4_cfg["training"]["recency_half_life_days"]),
        max_lookback_days=int(p4_cfg["training"]["snapshot_max_lookback_days"]),
        category_encoder=cat_encoder,
    )

    sim_eval_df = aug_df.filter(pl.col("METER_CODE").is_in(sim_meters))
    sim_masked_feats = masked_snaps.transform(sim_eval_df.drop(TARGET_COLUMN), cutoff_time=aug_cutoff)
    sim_oracle_feats = aug_snaps_full.transform(sim_eval_df.drop(TARGET_COLUMN), cutoff_time=aug_cutoff)

    # Fit cold-start ML models (no feeder-specific history features) on full aug_train_panel
    cs_no_mf = build_cold_start_ml_model(include_multiplying_factor=False)
    cs_with_mf = build_cold_start_ml_model(include_multiplying_factor=True)

    _, fit_no_mf_s, _ = measure_peak_memory_and_time(lambda: cs_no_mf.fit(aug_train_panel, target_col=TARGET_COLUMN))
    _, fit_with_mf_s, _ = measure_peak_memory_and_time(lambda: cs_with_mf.fit(aug_train_panel, target_col=TARGET_COLUMN))
    cs_no_mf.save(artifacts_dir / "lgbm_cold_start_no_mf.joblib")
    cs_with_mf.save(artifacts_dir / "lgbm_cold_start_with_mf.joblib")

    cs_rows: list[dict[str, Any]] = []
    # 1. Oracle feeder-history reference
    oracle_preds = predict_hierarchy_fallback(sim_oracle_feats, "feeder_history_oracle")
    res_oracle, _ = evaluate_protocol_predictions(
        sim_eval_df, oracle_preds, "ColdStart_Sim_Aug", "feeder_history_oracle", "val_aug_sim21", aug_cutoff, peak_hours
    )
    cs_rows.append(res_oracle.to_dict())

    # 2-5. Hierarchy fallbacks on masked features
    for level in ["substation_fallback", "division_fallback", "circle_fallback", "global_slot_fallback"]:
        preds = predict_hierarchy_fallback(sim_masked_feats, level)
        res, _ = evaluate_protocol_predictions(
            sim_eval_df, preds, "ColdStart_Sim_Aug", level, "val_aug_sim21", aug_cutoff, peak_hours
        )
        cs_rows.append(res.to_dict())

    # 6-7. Cold-start LightGBM without vs with multiplying_factor
    for model, fit_s in [(cs_no_mf, fit_no_mf_s), (cs_with_mf, fit_with_mf_s)]:
        preds, pred_s, mem_mb = measure_peak_memory_and_time(lambda m=model: m.predict(sim_masked_feats))
        res, _ = evaluate_protocol_predictions(
            sim_eval_df,
            preds,
            "ColdStart_Sim_Aug",
            model.name,
            "val_aug_sim21",
            aug_cutoff,
            peak_hours,
            fit_seconds=fit_s,
            predict_seconds=pred_s,
            peak_memory_mb=mem_mb,
        )
        cs_rows.append(res.to_dict())

    # Audit actual 7 test cold-start meters on Oct 2026 under cutoff 2026-10-01 (no test labels used)
    oct_cutoff = datetime.fromisoformat(p4_cfg["eval_cutoffs"]["test_oct"])
    cold_report = identify_cold_start_feeders(cfg)
    real_cs_meters = list(cold_report.cold_start_meters)

    all_hist_files = list_split_files("train", cfg) + list_split_files("val", cfg)
    all_hist_lf = scan_load_survey(all_hist_files, columns=train_cols, config=cfg)
    oct_snaps = FeederHistorySnapshots.fit(
        history=all_hist_lf,
        master_df=master_df,
        cutoff_time=oct_cutoff,
        oct25_history=oct25_lf,
        interval_minutes=cfg.interval_minutes,
        recency_half_life_days=float(p4_cfg["training"]["recency_half_life_days"]),
        max_lookback_days=int(p4_cfg["training"]["snapshot_max_lookback_days"]),
        category_encoder=cat_encoder,
    )
    test_cs_df = scan_load_survey("test", meter_codes=real_cs_meters, config=cfg).collect()
    test_cs_feats = oct_snaps.transform(test_cs_df, cutoff_time=oct_cutoff)

    sub_cs = predict_hierarchy_fallback(test_cs_feats, "substation_fallback").rename({"pred_kwh_import": "pred_substation"})
    no_mf_cs = cs_no_mf.predict(test_cs_feats).rename({"pred_kwh_import": "pred_lgbm_no_mf"})
    with_mf_cs = cs_with_mf.predict(test_cs_feats).rename({"pred_kwh_import": "pred_lgbm_with_mf"})

    audit_joined = (
        test_cs_feats.select(["METER_CODE", "INTERVAL_END_TIME", "circle", "division", "substation", "multiplying_factor"])
        .join(sub_cs, on=["METER_CODE", "INTERVAL_END_TIME"])
        .join(no_mf_cs, on=["METER_CODE", "INTERVAL_END_TIME"])
        .join(with_mf_cs, on=["METER_CODE", "INTERVAL_END_TIME"])
    )
    audit_summary = (
        audit_joined.group_by(["METER_CODE", "circle", "division", "substation", "multiplying_factor"])
        .agg(
            pl.len().alias("test_rows"),
            pl.col("pred_substation").mean().alias("mean_substation_kwh"),
            pl.col("pred_lgbm_no_mf").mean().alias("mean_lgbm_no_mf_kwh"),
            pl.col("pred_lgbm_with_mf").mean().alias("mean_lgbm_with_mf_kwh"),
            pl.col("pred_lgbm_no_mf").quantile(0.95).alias("p95_lgbm_no_mf_kwh"),
            pl.col("pred_lgbm_with_mf").quantile(0.95).alias("p95_lgbm_with_mf_kwh"),
        )
        .sort("METER_CODE")
    )

    return {
        "simulated_cold_start_meters": sim_meters,
        "simulated_results": cs_rows,
        "real_cold_start_test_audit": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in audit_summary.to_dicts()
        ],
    }


def run_feature_ablation(
    cfg: PipelineConfig,
    p4_cfg: dict[str, Any],
    aug_train_panel: pl.DataFrame,
    aug_eval_feats: pl.DataFrame,
    aug_df: pl.DataFrame,
) -> list[dict[str, Any]]:
    """Controlled feature ablation using identical training panel and val_aug cutoff (2026-08-01)."""
    aug_cutoff = datetime.fromisoformat(p4_cfg["eval_cutoffs"]["val_aug"])
    peak_hours = tuple(p4_cfg["peak_hours_ist"])
    lgb_params = dict(p4_cfg["models"]["lightgbm"])
    lgb_params["n_estimators"] = min(int(lgb_params.get("n_estimators", 450)), 300)

    ablation_specs = [
        ("01_calendar_only", dict(include_calendar=True, include_horizon=True, include_recent_profiles=False, include_recency=False, include_oct25=False, include_metadata_cats=False, include_multiplying_factor=False, lag_mode="none")),
        ("02_plus_recent_profiles", dict(include_calendar=True, include_horizon=True, include_recent_profiles=True, include_recency=False, include_oct25=False, include_metadata_cats=False, include_multiplying_factor=False, lag_mode="none")),
        ("03_plus_recency_weighted", dict(include_calendar=True, include_horizon=True, include_recent_profiles=True, include_recency=True, include_oct25=False, include_metadata_cats=False, include_multiplying_factor=False, lag_mode="none")),
        ("04_plus_oct2025_seasonal", dict(include_calendar=True, include_horizon=True, include_recent_profiles=True, include_recency=True, include_oct25=True, include_metadata_cats=False, include_multiplying_factor=False, lag_mode="none")),
        ("05_plus_feeder_metadata", dict(include_calendar=True, include_horizon=True, include_recent_profiles=True, include_recency=True, include_oct25=True, include_metadata_cats=True, include_multiplying_factor=False, lag_mode="none")),
        ("06_plus_multiplying_factor", dict(include_calendar=True, include_horizon=True, include_recent_profiles=True, include_recency=True, include_oct25=True, include_metadata_cats=True, include_multiplying_factor=True, lag_mode="none")),
        ("07_full_plus_precutoff_lags", dict(include_calendar=True, include_horizon=True, include_recent_profiles=True, include_recency=True, include_oct25=True, include_metadata_cats=True, include_multiplying_factor=True, lag_mode="direct_precutoff")),
    ]

    rows: list[dict[str, Any]] = []
    for exp_name, spec in ablation_specs:
        feat_cols = get_feature_columns(**spec)
        cat_cols = ("circle_idx", "division_idx", "substation_idx") if spec["include_metadata_cats"] else ()
        model = LightGBMDemandModel(name=exp_name, feature_cols=feat_cols, categorical_cols=cat_cols, params=lgb_params)
        _, fit_s, _ = measure_peak_memory_and_time(lambda m=model: m.fit(aug_train_panel, target_col=TARGET_COLUMN))
        preds, pred_s, mem_mb = measure_peak_memory_and_time(lambda m=model: m.predict(aug_eval_feats))
        res, _ = evaluate_protocol_predictions(
            eval_df=aug_df,
            preds_df=preds,
            protocol="Protocol_B_FixedOrigin",
            model_name=exp_name,
            split_label="val_aug",
            cutoff_time=aug_cutoff,
            peak_hours=peak_hours,
            interval_minutes=cfg.interval_minutes,
            fit_seconds=fit_s,
            predict_seconds=pred_s,
            peak_memory_mb=mem_mb,
        )
        d = res.to_dict()
        d["n_features"] = len(feat_cols)
        rows.append(d)
        logger.info("[Ablation | %s] n_feat=%d | WAPE=%.5f | Peak WAPE=%.5f | Bias=%.5f", exp_name, len(feat_cols), res.wape, res.peak_wape or -1, res.bias)

    return rows


def run_phase4_experiments(config: PipelineConfig | None = None) -> dict[str, Any]:
    """Execute full Phase 4 pipeline: protocols, ML models, ablation, cold-start, and ensembles."""
    cfg = config or load_config()
    p4_cfg = load_phase4_config()
    out_dir = ensure_output_dir("phase4")
    art_dir = ensure_artifact_dir("phase4")

    peak_hours = tuple(p4_cfg["peak_hours_ist"])
    aug_cutoff = datetime.fromisoformat(p4_cfg["eval_cutoffs"]["val_aug"])
    sep_cutoff = datetime.fromisoformat(p4_cfg["eval_cutoffs"]["val_sep"])
    stride = int(p4_cfg["training"]["sample_stride_15m"])
    half_life = float(p4_cfg["training"]["recency_half_life_days"])
    lookback = int(p4_cfg["training"]["snapshot_max_lookback_days"])

    master_df = load_feeder_master(cfg)
    cat_encoder = CategoryEncoder.fit(master_df)
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    oct25_path = cfg.train_dir / "2025-10.parquet"
    oct25_lf = scan_load_survey(oct25_path, columns=train_cols, config=cfg) if oct25_path.exists() else None

    all_eval_records: list[dict[str, Any]] = []

    # =========================================================================
    # PART 1: AUGUST 2026 EVALUATION (Cutoff = 2026-08-01 00:00:00)
    # =========================================================================
    logger.info("=== PART 1: Building August 2026 training & validation panels (cutoff=%s) ===", aug_cutoff)
    aug_train_panel = build_multi_origin_training_panel(
        cfg=cfg,
        master_df=master_df,
        cat_encoder=cat_encoder,
        train_months=p4_cfg["training"]["val_aug_train_months"],
        sample_stride_15m=stride,
        recency_half_life_days=half_life,
        max_lookback_days=lookback,
    )

    train_lf_aug = load_split_joined("train", columns=train_cols, join_master=True, sort_chronological=False, config=cfg, lazy=True)
    aug_snaps = FeederHistorySnapshots.fit(
        history=scan_load_survey("train", columns=train_cols, config=cfg),
        master_df=master_df,
        cutoff_time=aug_cutoff,
        oct25_history=oct25_lf,
        interval_minutes=cfg.interval_minutes,
        recency_half_life_days=half_life,
        max_lookback_days=lookback,
        category_encoder=cat_encoder,
    )

    july_hist = load_split_joined(cfg.train_dir / "2026-07.parquet", columns=train_cols, join_master=False, sort_chronological=False, config=cfg, lazy=False)
    aug_df = load_split_joined("val_aug", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)
    aug_rolling_hist = pl.concat([july_hist, aug_df.select(train_cols)], how="vertical")

    logger.info("Building val_aug feature matrix (%s rows)...", f"{aug_df.height:,}")
    aug_eval_feats = build_feature_frame_for_slice(
        target_df=aug_df.drop(TARGET_COLUMN),
        snapshots=aug_snaps,
        cutoff_time=aug_cutoff,
        rolling_history_df=aug_rolling_hist,
        direct_history_df=july_hist,
        interval_minutes=cfg.interval_minutes,
    )
    aug_cs_meters = aug_eval_feats.filter(pl.col("is_cold_start_feeder") == 1)["METER_CODE"].unique().to_list()

    logger.info("Benchmarking Phase 2 baselines under Protocol A and Protocol B on val_aug...")
    aug_base_recs, aug_base_preds = _evaluate_baselines_for_split(
        cfg=cfg,
        train_lf=train_lf_aug,
        eval_df=aug_df,
        rolling_hist=aug_rolling_hist,
        direct_hist=july_hist,
        cutoff_time=aug_cutoff,
        split_label="val_aug",
        peak_hours=peak_hours,
        cold_start_meters=aug_cs_meters,
    )
    all_eval_records.extend(r.to_dict() for r in aug_base_recs)

    # Feature sets
    direct_cols = get_feature_columns(lag_mode="direct_precutoff")
    rolling_cols = get_feature_columns(include_horizon=False, lag_mode="all_lags")
    day_ahead_cols = get_feature_columns(lag_mode="day_ahead_lags")

    # 1A. Protocol B Direct Models: LightGBM, XGBoost, CatBoost
    aug_pred_store: dict[str, pl.DataFrame] = {}

    lgb_direct_aug = LightGBMDemandModel(name="lgbm_direct", feature_cols=direct_cols, params=p4_cfg["models"]["lightgbm"])
    _, lgb_fit_s, _ = measure_peak_memory_and_time(lambda: lgb_direct_aug.fit(aug_train_panel, target_col=TARGET_COLUMN))
    lgb_aug_preds, lgb_pred_s, lgb_mem = measure_peak_memory_and_time(lambda: lgb_direct_aug.predict(aug_eval_feats))
    lgb_direct_aug.save(art_dir / "lgbm_direct_aug.joblib")
    aug_pred_store["lgbm_direct"] = lgb_aug_preds
    res, pf_lgb_aug = evaluate_protocol_predictions(
        aug_df, lgb_aug_preds, "Protocol_B_FixedOrigin", "lgbm_direct", "val_aug", aug_cutoff, peak_hours,
        cold_start_meters=aug_cs_meters, fit_seconds=lgb_fit_s, predict_seconds=lgb_pred_s, peak_memory_mb=lgb_mem,
    )
    all_eval_records.append(res.to_dict())
    pf_lgb_aug.write_parquet(out_dir / "lgbm_direct_val_aug_per_feeder.parquet")
    lgb_importance = lgb_direct_aug.feature_importance()
    pl.DataFrame(lgb_importance).write_csv(out_dir / "lgbm_feature_importance.csv")
    logger.info("[val_aug | Protocol B | lgbm_direct] WAPE=%.5f | Peak=%.5f | Bias=%.5f", res.wape, res.peak_wape or -1, res.bias)

    # Verify strict Protocol B zero-leakage check on a 5k-row deterministic slice
    sample_verify = aug_df.head(5000).drop(TARGET_COLUMN)
    leak_ok = verify_fixed_origin_no_leakage(
        predict_fn=lambda t_df, h_df, c_ts: lgb_direct_aug.predict(
            build_feature_frame_for_slice(t_df, aug_snaps, c_ts, direct_history_df=h_df, interval_minutes=cfg.interval_minutes)
        ),
        target_df=sample_verify,
        full_history_df=aug_rolling_hist,
        cutoff_time=aug_cutoff,
    )
    if not leak_ok:
        raise RuntimeError("Protocol B fixed-origin leakage check FAILED!")
    logger.info("Verified Protocol B fixed-origin zero-leakage assertion passed.")

    xgb_direct_aug = XGBoostDemandModel(name="xgb_direct", feature_cols=direct_cols, params=p4_cfg["models"]["xgboost"])
    _, xgb_fit_s, _ = measure_peak_memory_and_time(lambda: xgb_direct_aug.fit(aug_train_panel, target_col=TARGET_COLUMN))
    xgb_aug_preds, xgb_pred_s, xgb_mem = measure_peak_memory_and_time(lambda: xgb_direct_aug.predict(aug_eval_feats))
    xgb_direct_aug.save(art_dir / "xgb_direct_aug.joblib")
    aug_pred_store["xgb_direct"] = xgb_aug_preds
    res, pf_xgb_aug = evaluate_protocol_predictions(
        aug_df, xgb_aug_preds, "Protocol_B_FixedOrigin", "xgb_direct", "val_aug", aug_cutoff, peak_hours,
        cold_start_meters=aug_cs_meters, fit_seconds=xgb_fit_s, predict_seconds=xgb_pred_s, peak_memory_mb=xgb_mem,
    )
    all_eval_records.append(res.to_dict())
    pf_xgb_aug.write_parquet(out_dir / "xgb_direct_val_aug_per_feeder.parquet")
    logger.info("[val_aug | Protocol B | xgb_direct] WAPE=%.5f | Peak=%.5f | Bias=%.5f", res.wape, res.peak_wape or -1, res.bias)

    if CATBOOST_AVAILABLE:
        cb_direct_aug = CatBoostDemandModel(name="catboost_direct", feature_cols=direct_cols, params=p4_cfg["models"]["catboost"])
        _, cb_fit_s, _ = measure_peak_memory_and_time(lambda: cb_direct_aug.fit(aug_train_panel, target_col=TARGET_COLUMN))
        cb_aug_preds, cb_pred_s, cb_mem = measure_peak_memory_and_time(lambda: cb_direct_aug.predict(aug_eval_feats))
        cb_direct_aug.save(art_dir / "catboost_direct_aug.joblib")
        aug_pred_store["catboost_direct"] = cb_aug_preds
        res, pf_cb_aug = evaluate_protocol_predictions(
            aug_df, cb_aug_preds, "Protocol_B_FixedOrigin", "catboost_direct", "val_aug", aug_cutoff, peak_hours,
            cold_start_meters=aug_cs_meters, fit_seconds=cb_fit_s, predict_seconds=cb_pred_s, peak_memory_mb=cb_mem,
        )
        all_eval_records.append(res.to_dict())
        pf_cb_aug.write_parquet(out_dir / "catboost_direct_val_aug_per_feeder.parquet")
        logger.info("[val_aug | Protocol B | catboost_direct] WAPE=%.5f | Peak=%.5f | Bias=%.5f", res.wape, res.peak_wape or -1, res.bias)

    # 1B. Protocol B Day-Ahead Recursive LightGBM (step_size=96)
    aug_train_roll_view = _swap_roll_lags_to_std_names(aug_train_panel)
    aug_eval_roll_view = _swap_roll_lags_to_std_names(aug_eval_feats)

    lgb_rec_aug = LightGBMDemandModel(name="lgbm_day_ahead_recursive", feature_cols=day_ahead_cols, params=p4_cfg["models"]["lightgbm"])
    _, rec_fit_s, _ = measure_peak_memory_and_time(lambda: lgb_rec_aug.fit(aug_train_roll_view, target_col=TARGET_COLUMN))
    rec_engine = RecursiveLagEngine(lag_steps=(96, 672, 2688), interval_minutes=cfg.interval_minutes)
    rec_aug_preds, rec_pred_s, rec_mem = measure_peak_memory_and_time(
        lambda: rec_engine.predict_recursive(
            base_features_df=aug_eval_feats,
            pre_cutoff_history_df=july_hist,
            cutoff_time=aug_cutoff,
            feature_cols=day_ahead_cols,
            predict_batch_fn=lgb_rec_aug.predict_raw,
            step_size=96,
        )
    )
    lgb_rec_aug.save(art_dir / "lgbm_day_ahead_recursive_aug.joblib")
    aug_pred_store["lgbm_day_ahead_recursive"] = rec_aug_preds
    res, pf_rec_aug = evaluate_protocol_predictions(
        aug_df, rec_aug_preds, "Protocol_B_FixedOrigin", "lgbm_day_ahead_recursive", "val_aug", aug_cutoff, peak_hours,
        cold_start_meters=aug_cs_meters, fit_seconds=rec_fit_s, predict_seconds=rec_pred_s, peak_memory_mb=rec_mem,
    )
    all_eval_records.append(res.to_dict())
    pf_rec_aug.write_parquet(out_dir / "lgbm_day_ahead_recursive_val_aug_per_feeder.parquet")
    logger.info("[val_aug | Protocol B | lgbm_day_ahead_recursive] WAPE=%.5f | Peak=%.5f", res.wape, res.peak_wape or -1)

    # 1C. Protocol A Rolling One-Step-Ahead LightGBM (evaluated strictly under Protocol A)
    lgb_pA_aug = LightGBMDemandModel(name="lgbm_rolling_pA", feature_cols=rolling_cols, params=p4_cfg["models"]["lightgbm"])
    _, pA_fit_s, _ = measure_peak_memory_and_time(lambda: lgb_pA_aug.fit(aug_train_roll_view, target_col=TARGET_COLUMN))
    pA_aug_preds, pA_pred_s, pA_mem = measure_peak_memory_and_time(lambda: lgb_pA_aug.predict(aug_eval_roll_view))
    res, _ = evaluate_protocol_predictions(
        aug_df, pA_aug_preds, "Protocol_A_Rolling", "lgbm_rolling_pA", "val_aug", None, peak_hours,
        fit_seconds=pA_fit_s, predict_seconds=pA_pred_s, peak_memory_mb=pA_mem,
    )
    all_eval_records.append(res.to_dict())
    logger.info("[val_aug | Protocol A | lgbm_rolling_pA] WAPE=%.5f | Peak=%.5f", res.wape, res.peak_wape or -1)

    del aug_train_roll_view, aug_eval_roll_view
    gc.collect()

    # 1D. Residual correction experiment (predicting y - best_feeder_profile_kwh)
    aug_train_res = aug_train_panel.with_columns(
        (pl.col(TARGET_COLUMN) - pl.col("best_feeder_profile_kwh")).alias("_residual_target")
    )
    lgb_resid_aug = LightGBMDemandModel(name="lgbm_residual_over_profile", feature_cols=direct_cols, params=p4_cfg["models"]["lightgbm"])
    _, resid_fit_s, _ = measure_peak_memory_and_time(lambda: lgb_resid_aug.fit(aug_train_res, target_col="_residual_target"))
    resid_raw, resid_pred_s, resid_mem = measure_peak_memory_and_time(lambda: lgb_resid_aug._predict_array(
        aug_eval_feats.select([pl.col(c).cast(pl.Float32) for c in direct_cols]).to_numpy().astype(np.float32, copy=False)
    ))
    resid_preds_df = aug_eval_feats.select(["METER_CODE", "INTERVAL_END_TIME"]).with_columns(
        pl.Series(
            "pred_kwh_import",
            np.clip(aug_eval_feats["best_feeder_profile_kwh"].to_numpy() + np.asarray(resid_raw, dtype=np.float64), 0.0, None),
            dtype=pl.Float64,
        )
    )
    aug_pred_store["lgbm_residual_over_profile"] = resid_preds_df
    res, _ = evaluate_protocol_predictions(
        aug_df, resid_preds_df, "Protocol_B_FixedOrigin", "lgbm_residual_over_profile", "val_aug", aug_cutoff, peak_hours,
        fit_seconds=resid_fit_s, predict_seconds=resid_pred_s, peak_memory_mb=resid_mem,
    )
    all_eval_records.append(res.to_dict())
    del aug_train_res
    gc.collect()

    # 1E. Cold-start benchmark & Feature Ablation on val_aug
    logger.info("Running cold-start benchmark (21 masked feeders + 7 real Oct test meters)...")
    cold_start_report = run_cold_start_benchmark(
        cfg=cfg,
        p4_cfg=p4_cfg,
        master_df=master_df,
        cat_encoder=cat_encoder,
        aug_train_panel=aug_train_panel,
        aug_df=aug_df,
        aug_snaps_full=aug_snaps,
        oct25_lf=oct25_lf,
        artifacts_dir=art_dir,
    )

    logger.info("Running controlled feature ablation experiments on val_aug...")
    ablation_rows = run_feature_ablation(
        cfg=cfg,
        p4_cfg=p4_cfg,
        aug_train_panel=aug_train_panel,
        aug_eval_feats=aug_eval_feats,
        aug_df=aug_df,
    )

    # 1F. Tune ensemble weights strictly on val_aug
    aug_pred_store["feeder_seasonal_profile"] = aug_base_preds["feeder_seasonal_profile"]

    # Ensure sorted alignment for weight search
    aug_sorted = aug_df.sort(["METER_CODE", "INTERVAL_END_TIME"])
    y_aug = aug_sorted[TARGET_COLUMN].to_numpy()
    aligned_store = {k: v.sort(["METER_CODE", "INTERVAL_END_TIME"])["pred_kwh_import"].to_numpy() for k, v in aug_pred_store.items()}

    ensemble_configs: list[tuple[str, list[str], list[float]]] = []
    w_lgb_xgb, _ = optimize_blend_weights(y_aug, [aligned_store["lgbm_direct"], aligned_store["xgb_direct"]], step=0.05)
    ensemble_configs.append(("ensemble_lgbm_xgb", ["lgbm_direct", "xgb_direct"], w_lgb_xgb))

    if "catboost_direct" in aligned_store:
        w_3, _ = optimize_blend_weights(y_aug, [aligned_store["lgbm_direct"], aligned_store["xgb_direct"], aligned_store["catboost_direct"]], step=0.05)
        ensemble_configs.append(("ensemble_lgbm_xgb_catboost", ["lgbm_direct", "xgb_direct", "catboost_direct"], w_3))

    w_prof, _ = optimize_blend_weights(y_aug, [aligned_store["lgbm_direct"], aligned_store["feeder_seasonal_profile"]], step=0.05)
    ensemble_configs.append(("ensemble_lgbm_seasonal_profile", ["lgbm_direct", "feeder_seasonal_profile"], w_prof))

    w_rec_dir, _ = optimize_blend_weights(y_aug, [aligned_store["lgbm_day_ahead_recursive"], aligned_store["lgbm_direct"]], step=0.05)
    ensemble_configs.append(("ensemble_recursive_plus_direct", ["lgbm_day_ahead_recursive", "lgbm_direct"], w_rec_dir))

    ensemble_rows: list[dict[str, Any]] = []
    for ens_name, members, weights in ensemble_configs:
        blend_df = combine_prediction_frames([aug_pred_store[m] for m in members], weights)
        res, _ = evaluate_protocol_predictions(
            aug_df, blend_df, "Protocol_B_FixedOrigin", ens_name, "val_aug", aug_cutoff, peak_hours
        )
        d = res.to_dict()
        d["members"] = members
        d["weights"] = weights
        ensemble_rows.append(d)
        all_eval_records.append(res.to_dict())

    # Free August heavy objects before loading September
    aug_hist_only = aug_df.select(train_cols)
    del aug_train_panel, aug_eval_feats, aug_df, aug_rolling_hist, july_hist, aug_pred_store, aligned_store, aug_sorted
    gc.collect()

    # =========================================================================
    # PART 2: SEPTEMBER 2026 EVALUATION (Cutoff = 2026-09-01 00:00:00)
    # =========================================================================
    logger.info("=== PART 2: Building September 2026 training & validation panels (cutoff=%s) ===", sep_cutoff)
    sep_train_panel = build_multi_origin_training_panel(
        cfg=cfg,
        master_df=master_df,
        cat_encoder=cat_encoder,
        train_months=p4_cfg["training"]["val_sep_train_months"],
        sample_stride_15m=stride,
        recency_half_life_days=half_life,
        max_lookback_days=lookback,
    )

    train_plus_aug_files = list_split_files("train", cfg) + [cfg.val_aug_path]
    train_plus_aug_lf = load_split_joined(train_plus_aug_files, columns=train_cols, join_master=True, sort_chronological=False, config=cfg, lazy=True)
    sep_snaps = FeederHistorySnapshots.fit(
        history=scan_load_survey(train_plus_aug_files, columns=train_cols, config=cfg),
        master_df=master_df,
        cutoff_time=sep_cutoff,
        oct25_history=oct25_lf,
        interval_minutes=cfg.interval_minutes,
        recency_half_life_days=half_life,
        max_lookback_days=lookback,
        category_encoder=cat_encoder,
    )

    sep_df = load_split_joined("val_sep", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)
    sep_rolling_hist = pl.concat([aug_hist_only, sep_df.select(train_cols)], how="vertical")

    sep_eval_feats = build_feature_frame_for_slice(
        target_df=sep_df.drop(TARGET_COLUMN),
        snapshots=sep_snaps,
        cutoff_time=sep_cutoff,
        rolling_history_df=sep_rolling_hist,
        direct_history_df=aug_hist_only,
        interval_minutes=cfg.interval_minutes,
    )
    sep_cs_meters = sep_eval_feats.filter(pl.col("is_cold_start_feeder") == 1)["METER_CODE"].unique().to_list()

    logger.info("Benchmarking Phase 2 baselines under Protocol A and Protocol B on val_sep...")
    sep_base_recs, sep_base_preds = _evaluate_baselines_for_split(
        cfg=cfg,
        train_lf=train_plus_aug_lf,
        eval_df=sep_df,
        rolling_hist=sep_rolling_hist,
        direct_hist=aug_hist_only,
        cutoff_time=sep_cutoff,
        split_label="val_sep",
        peak_hours=peak_hours,
        cold_start_meters=sep_cs_meters,
    )
    all_eval_records.extend(r.to_dict() for r in sep_base_recs)

    sep_pred_store: dict[str, pl.DataFrame] = {}

    lgb_direct_sep = LightGBMDemandModel(name="lgbm_direct", feature_cols=direct_cols, params=p4_cfg["models"]["lightgbm"])
    _, lgb_sep_fit_s, _ = measure_peak_memory_and_time(lambda: lgb_direct_sep.fit(sep_train_panel, target_col=TARGET_COLUMN))
    lgb_sep_preds, lgb_sep_pred_s, lgb_sep_mem = measure_peak_memory_and_time(lambda: lgb_direct_sep.predict(sep_eval_feats))
    lgb_direct_sep.save(art_dir / "lgbm_direct_sep.joblib")
    sep_pred_store["lgbm_direct"] = lgb_sep_preds
    res, pf_lgb_sep = evaluate_protocol_predictions(
        sep_df, lgb_sep_preds, "Protocol_B_FixedOrigin", "lgbm_direct", "val_sep", sep_cutoff, peak_hours,
        cold_start_meters=sep_cs_meters, fit_seconds=lgb_sep_fit_s, predict_seconds=lgb_sep_pred_s, peak_memory_mb=lgb_sep_mem,
    )
    all_eval_records.append(res.to_dict())
    pf_lgb_sep.write_parquet(out_dir / "lgbm_direct_val_sep_per_feeder.parquet")

    xgb_direct_sep = XGBoostDemandModel(name="xgb_direct", feature_cols=direct_cols, params=p4_cfg["models"]["xgboost"])
    _, xgb_sep_fit_s, _ = measure_peak_memory_and_time(lambda: xgb_direct_sep.fit(sep_train_panel, target_col=TARGET_COLUMN))
    xgb_sep_preds, xgb_sep_pred_s, xgb_sep_mem = measure_peak_memory_and_time(lambda: xgb_direct_sep.predict(sep_eval_feats))
    xgb_direct_sep.save(art_dir / "xgb_direct_sep.joblib")
    sep_pred_store["xgb_direct"] = xgb_sep_preds
    res, _ = evaluate_protocol_predictions(
        sep_df, xgb_sep_preds, "Protocol_B_FixedOrigin", "xgb_direct", "val_sep", sep_cutoff, peak_hours,
        cold_start_meters=sep_cs_meters, fit_seconds=xgb_sep_fit_s, predict_seconds=xgb_sep_pred_s, peak_memory_mb=xgb_sep_mem,
    )
    all_eval_records.append(res.to_dict())

    if CATBOOST_AVAILABLE:
        cb_direct_sep = CatBoostDemandModel(name="catboost_direct", feature_cols=direct_cols, params=p4_cfg["models"]["catboost"])
        _, cb_sep_fit_s, _ = measure_peak_memory_and_time(lambda: cb_direct_sep.fit(sep_train_panel, target_col=TARGET_COLUMN))
        cb_sep_preds, cb_sep_pred_s, cb_sep_mem = measure_peak_memory_and_time(lambda: cb_direct_sep.predict(sep_eval_feats))
        cb_direct_sep.save(art_dir / "catboost_direct_sep.joblib")
        sep_pred_store["catboost_direct"] = cb_sep_preds
        res, _ = evaluate_protocol_predictions(
            sep_df, cb_sep_preds, "Protocol_B_FixedOrigin", "catboost_direct", "val_sep", sep_cutoff, peak_hours,
            cold_start_meters=sep_cs_meters, fit_seconds=cb_sep_fit_s, predict_seconds=cb_sep_pred_s, peak_memory_mb=cb_sep_mem,
        )
        all_eval_records.append(res.to_dict())

    # Day-ahead recursive & Protocol A rolling on September
    sep_train_roll_view = _swap_roll_lags_to_std_names(sep_train_panel)
    sep_eval_roll_view = _swap_roll_lags_to_std_names(sep_eval_feats)

    lgb_rec_sep = LightGBMDemandModel(name="lgbm_day_ahead_recursive", feature_cols=day_ahead_cols, params=p4_cfg["models"]["lightgbm"])
    _, rec_sep_fit_s, _ = measure_peak_memory_and_time(lambda: lgb_rec_sep.fit(sep_train_roll_view, target_col=TARGET_COLUMN))
    rec_sep_engine = RecursiveLagEngine(lag_steps=(96, 672, 2688), interval_minutes=cfg.interval_minutes)
    rec_sep_preds, rec_sep_pred_s, rec_sep_mem = measure_peak_memory_and_time(
        lambda: rec_sep_engine.predict_recursive(
            base_features_df=sep_eval_feats,
            pre_cutoff_history_df=aug_hist_only,
            cutoff_time=sep_cutoff,
            feature_cols=day_ahead_cols,
            predict_batch_fn=lgb_rec_sep.predict_raw,
            step_size=96,
        )
    )
    lgb_rec_sep.save(art_dir / "lgbm_day_ahead_recursive_sep.joblib")
    sep_pred_store["lgbm_day_ahead_recursive"] = rec_sep_preds
    res, pf_rec_sep = evaluate_protocol_predictions(
        sep_df, rec_sep_preds, "Protocol_B_FixedOrigin", "lgbm_day_ahead_recursive", "val_sep", sep_cutoff, peak_hours,
        cold_start_meters=sep_cs_meters, fit_seconds=rec_sep_fit_s, predict_seconds=rec_sep_pred_s, peak_memory_mb=rec_sep_mem,
    )
    all_eval_records.append(res.to_dict())
    pf_rec_sep.write_parquet(out_dir / "lgbm_day_ahead_recursive_val_sep_per_feeder.parquet")

    lgb_pA_sep = LightGBMDemandModel(name="lgbm_rolling_pA", feature_cols=rolling_cols, params=p4_cfg["models"]["lightgbm"])
    _, pA_sep_fit_s, _ = measure_peak_memory_and_time(lambda: lgb_pA_sep.fit(sep_train_roll_view, target_col=TARGET_COLUMN))
    pA_sep_preds, pA_sep_pred_s, pA_sep_mem = measure_peak_memory_and_time(lambda: lgb_pA_sep.predict(sep_eval_roll_view))
    res, _ = evaluate_protocol_predictions(
        sep_df, pA_sep_preds, "Protocol_A_Rolling", "lgbm_rolling_pA", "val_sep", None, peak_hours,
        fit_seconds=pA_sep_fit_s, predict_seconds=pA_sep_pred_s, peak_memory_mb=pA_sep_mem,
    )
    all_eval_records.append(res.to_dict())

    # Apply val_aug-tuned ensemble weights to val_sep without refitting weights on Sep labels!
    sep_pred_store["feeder_seasonal_profile"] = sep_base_preds["feeder_seasonal_profile"]
    for ens_name, members, weights in ensemble_configs:
        blend_df = combine_prediction_frames([sep_pred_store[m] for m in members], weights)
        res, _ = evaluate_protocol_predictions(
            sep_df, blend_df, "Protocol_B_FixedOrigin", ens_name, "val_sep", sep_cutoff, peak_hours
        )
        d = res.to_dict()
        d["members"] = members
        d["weights"] = weights
        ensemble_rows.append(d)
        all_eval_records.append(res.to_dict())

    # Save tabular reports
    comp_df = pl.DataFrame(all_eval_records)
    comp_df.write_csv(out_dir / "model_comparison.csv")
    comp_df.write_parquet(out_dir / "model_comparison.parquet")
    pl.DataFrame(ablation_rows).write_csv(out_dir / "feature_ablation.csv")
    pl.DataFrame(cold_start_report["simulated_results"]).write_csv(out_dir / "cold_start_comparison.csv")
    pl.DataFrame(cold_start_report["real_cold_start_test_audit"]).write_csv(out_dir / "cold_start_test_meters_audit.csv")
    pl.DataFrame(ensemble_rows).drop(["members", "weights"], strict=False).write_csv(out_dir / "ensemble_comparison.csv")

    report = {
        "protocol_notes": PROTOCOL_GUIDE_NOTES,
        "peak_hours_ist": list(peak_hours),
        "model_comparison": all_eval_records,
        "feature_ablation": ablation_rows,
        "cold_start": cold_start_report,
        "ensembles": ensemble_rows,
        "top_lgbm_features_aug": lgb_importance[:20],
        "catboost_available": CATBOOST_AVAILABLE,
    }
    report_path = out_dir / "phase4_report.json"
    ensure_parent_dir(report_path)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("Phase 4 complete! Saved report to %s", report_path)
    return report
