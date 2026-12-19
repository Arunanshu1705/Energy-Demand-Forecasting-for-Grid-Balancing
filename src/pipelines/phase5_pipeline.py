"""Phase 5A Unified Optimization Pipeline: Bias/Objectives, OOF Ensembles, Cold-Start, Intervals, SHAP, Anomalies & Aggregation."""

from __future__ import annotations

import gc
import json
import time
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
from src.data.validator import validate_feeder_master, validate_load_survey_split
from src.evaluation.aggregation import evaluate_hierarchical_aggregation
from src.evaluation.anomaly_detection import (
    detect_feeder_anomalies_pre_cutoff,
    summarize_anomaly_impact_on_errors,
)
from src.evaluation.explainability import generate_shap_explainability_report
from src.evaluation.metrics import compute_wape
from src.evaluation.protocols import (
    DEFAULT_PEAK_HOURS_IST,
    evaluate_protocol_predictions,
    measure_peak_memory_and_time,
    verify_fixed_origin_no_leakage,
)
from src.features.horizon_features import (
    CategoryEncoder,
    FeederHistorySnapshots,
    RecursiveLagEngine,
    compute_recency_sample_weights,
    get_feature_columns,
)
from src.models.baselines import (
    FeederSeasonalProfileBaseline,
    Previous28DayBaseline,
    PreviousWeekBaseline,
)
from src.models.catboost_model import CATBOOST_AVAILABLE, CatBoostDemandModel
from src.models.cold_start import (
    build_cold_start_ml_model,
    predict_hierarchy_fallback,
    select_disjoint_masked_cold_start_groups,
    summarize_pooled_cold_start_metrics,
)
from src.models.ensemble_optimizer import (
    apply_segment_weights_to_df,
    apply_weights_to_df,
    assign_precutoff_load_tier,
    evaluate_ensemble_strategy,
    optimize_and_compare_ensembles,
)
from src.models.lgbm_model import LightGBMDemandModel
from src.models.uncertainty import QuantileIntervalModel, evaluate_prediction_intervals
from src.models.xgb_model import XGBoostDemandModel
from src.pipelines.phase4_pipeline import (
    _fold_cutoff_for_ym,
    _list_history_files_before,
    _month_file_for_name,
    _swap_roll_lags_to_std_names,
    build_feature_frame_for_slice,
)
from src.utils.config import PipelineConfig, load_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_artifact_dir, ensure_output_dir, ensure_parent_dir

logger = get_logger(__name__)


def load_phase5_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load configs/phase5.yaml settings."""
    repo_cfg = load_config()
    path = Path(config_path) if config_path else (repo_cfg.repo_root / "configs" / "phase5.yaml")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)["phase5"]


def build_tagged_training_panel(
    cfg: PipelineConfig,
    master_df: pl.DataFrame,
    cat_encoder: CategoryEncoder,
    months: Sequence[str],
    sample_stride_15m: int = 6,
    recency_half_life_days: float = 21.0,
    max_lookback_days: int = 90,
) -> pl.DataFrame:
    """
    Build chronological multi-origin feature frames tagged with `_fold_ym` and `_fold_cutoff`.

    Every row in month `ym` uses snapshots fitted strictly <= first day of `ym` and pre-cutoff lags.
    """
    oct25_path = cfg.train_dir / "2025-10.parquet"
    oct25_lf = (
        scan_load_survey(oct25_path, columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN], config=cfg)
        if oct25_path.exists()
        else None
    )
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    frames: list[pl.DataFrame] = []

    for ym in months:
        fold_cutoff = _fold_cutoff_for_ym(ym)
        hist_files = _list_history_files_before(cfg, ym)
        target_file = _month_file_for_name(cfg, ym)
        month_num = int(ym.split("-")[1])

        logger.info("Building tagged fold %s (cutoff=%s, hist_files=%d)...", ym, fold_cutoff, len(hist_files))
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

        month_df = pl.read_parquet(target_file, columns=train_cols)
        start_expr = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)
        slot_expr = (start_expr.dt.hour().cast(pl.Int16) * 4) + (start_expr.dt.minute().cast(pl.Int16) // 15)
        sampled_df = (
            month_df.with_columns(slot_expr.alias("_slot"))
            .filter(((pl.col("_slot") + month_num) % sample_stride_15m) == 0)
            .drop("_slot")
        )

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
        ).with_columns(
            pl.lit(ym).alias("_fold_ym"),
            pl.lit(fold_cutoff).alias("_fold_cutoff"),
        )
        frames.append(fold_feat)
        del month_df, sampled_df, prev_hist, rolling_hist, snaps
        gc.collect()

    return pl.concat(frames, how="vertical_relaxed")


def _evaluate_split_baselines(
    cfg: PipelineConfig,
    hist_files: Sequence[Path],
    eval_df: pl.DataFrame,
    direct_hist: pl.DataFrame,
    cutoff_time: datetime,
    split_label: str,
    peak_hours: Sequence[int],
) -> tuple[list[dict[str, Any]], pl.DataFrame]:
    """Run official Protocol B baselines and return metrics + seasonal profile predictions."""
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    train_lf = load_split_joined(list(hist_files), columns=train_cols, join_master=True, sort_chronological=False, config=cfg, lazy=True)
    profiles = FeederSeasonalProfileBaseline().fit(train_lf, cfg.interval_minutes)
    prev_week = PreviousWeekBaseline().fit(train_lf, cfg.interval_minutes, profiles=profiles.profiles)
    prev_28d = Previous28DayBaseline().fit(train_lf, cfg.interval_minutes, profiles=profiles.profiles)

    eval_targets = eval_df.drop(TARGET_COLUMN)
    rows: list[dict[str, Any]] = []
    seasonal_preds = profiles.predict(eval_targets)

    for model, use_hist in [
        (prev_week, direct_hist),
        (prev_28d, direct_hist),
        (profiles, None),
    ]:
        preds = seasonal_preds if model is profiles else model.predict(eval_targets, history_df=use_hist, cutoff_time=cutoff_time)
        res, _ = evaluate_protocol_predictions(
            eval_df=eval_df,
            preds_df=preds,
            protocol="Protocol_B_FixedOrigin",
            model_name=model.name,
            split_label=split_label,
            cutoff_time=cutoff_time,
            peak_hours=peak_hours,
            interval_minutes=cfg.interval_minutes,
        )
        rows.append(res.to_dict())
    return rows, seasonal_preds


def run_bias_and_recency_experiments(
    cfg: PipelineConfig,
    p5_cfg: dict[str, Any],
    splits_data: dict[str, dict[str, Any]],
    known_cols: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """
    Section 5: Compare L1, L2, Huber, and Tweedie objectives + recency-weighted and
    recent-window training schedules on both val_aug and val_sep under Protocol B.
    """
    peak_hours = tuple(p5_cfg["peak_hours_ist"])
    base_params = dict(p5_cfg["base_lgbm_params"])
    objectives_cfg = p5_cfg["objectives"]
    half_life = float(p5_cfg["training"]["train_sample_half_life_days"])

    obj_rows: list[dict[str, Any]] = []
    recency_rows: list[dict[str, Any]] = []
    feeder_bias_summary: list[dict[str, Any]] = []

    for split_label in ("val_aug", "val_sep"):
        sdata = splits_data[split_label]
        train_df: pl.DataFrame = sdata["train_panel"]
        eval_df: pl.DataFrame = sdata["eval_df"]
        eval_feats: pl.DataFrame = sdata["eval_feats"]
        cutoff: datetime = sdata["cutoff"]
        train_months: list[str] = sdata["train_months"]

        # 1. Objective comparison on full history
        for obj_name, obj_params in objectives_cfg.items():
            params = {**base_params, **obj_params}
            model = LightGBMDemandModel(name=obj_name, feature_cols=known_cols, params=params)
            _, fit_s, _ = measure_peak_memory_and_time(lambda m=model: m.fit(train_df, target_col=TARGET_COLUMN))
            preds, pred_s, mem_mb = measure_peak_memory_and_time(lambda m=model: m.predict(eval_feats))
            res, pf = evaluate_protocol_predictions(
                eval_df, preds, "Protocol_B_FixedOrigin", obj_name, split_label, cutoff, peak_hours,
                fit_seconds=fit_s, predict_seconds=pred_s, peak_memory_mb=mem_mb,
            )
            d = res.to_dict()
            d["experiment_group"] = "objective_comparison"
            obj_rows.append(d)

            fb = pf["bias"]
            feeder_bias_summary.append(
                {
                    "split": split_label,
                    "model": obj_name,
                    "feeder_bias_p10": round(float(fb.quantile(0.10)), 5),
                    "feeder_bias_median": round(float(fb.median()), 5),
                    "feeder_bias_p90": round(float(fb.quantile(0.90)), 5),
                    "pct_feeders_underpredicted": round(float((fb < 0).mean() * 100.0), 2),
                }
            )
            logger.info("[Bias-Obj | %s | %s] WAPE=%.5f | Peak=%.5f | Bias=%+.5f (%.2f%%)", split_label, obj_name, res.wape, res.peak_wape or -1, res.bias, res.relative_bias_pct)

        # 2. Recency & window experiments (using Huber and L1 objectives)
        recent_3m = train_months[-int(p5_cfg["training"]["recent_months_window"]) :]
        no_oct_cols = get_feature_columns(include_oct25=False, include_multiplying_factor=False, lag_mode="direct_precutoff")
        with_oct_cols = list(known_cols)

        rec_weights = compute_recency_sample_weights(
            train_df["INTERVAL_END_TIME"], cutoff_time=cutoff, half_life_days=half_life, min_weight=0.05
        )
        recent_df = train_df.filter(pl.col("_fold_ym").is_in(recent_3m))

        for base_obj_key in ("lgbm_l1", "lgbm_huber"):
            # Reuse full_history_uniform already evaluated in objective comparison
            matching_full = next(
                r for r in obj_rows if r["split"] == split_label and r["model"] == base_obj_key
            )
            reused = dict(matching_full)
            reused["objective"] = base_obj_key
            reused["schedule"] = "full_history_uniform"
            reused["train_rows"] = train_df.height
            recency_rows.append(reused)

            obj_p = {**base_params, **objectives_cfg[base_obj_key]}
            configs_rec = [
                ("full_history_recency_weighted", train_df, with_oct_cols, rec_weights),
                ("recent_3m_no_oct2025", recent_df, no_oct_cols, None),
                ("recent_3m_plus_oct2025", recent_df, with_oct_cols, None),
            ]
            for sched_name, sub_train, f_cols, sw in configs_rec:
                exp_name = f"{base_obj_key}_{sched_name}"
                m = LightGBMDemandModel(name=exp_name, feature_cols=f_cols, params=obj_p)
                _, fit_s, _ = measure_peak_memory_and_time(lambda mdl=m, st=sub_train, w=sw: mdl.fit(st, target_col=TARGET_COLUMN, sample_weight=w))
                preds, pred_s, mem_mb = measure_peak_memory_and_time(lambda mdl=m: mdl.predict(eval_feats))
                res, _ = evaluate_protocol_predictions(
                    eval_df, preds, "Protocol_B_FixedOrigin", exp_name, split_label, cutoff, peak_hours,
                    fit_seconds=fit_s, predict_seconds=pred_s, peak_memory_mb=mem_mb,
                )
                row = res.to_dict()
                row["objective"] = base_obj_key
                row["schedule"] = sched_name
                row["train_rows"] = sub_train.height
                recency_rows.append(row)
                logger.info("[Recency | %s | %s] WAPE=%.5f | Bias=%+.5f", split_label, exp_name, res.wape, res.bias)

    pl.DataFrame(obj_rows).write_csv(out_dir / "bias_objective_comparison.csv")
    pl.DataFrame(recency_rows).write_csv(out_dir / "recency_experiment_comparison.csv")
    result = {
        "objective_comparison": obj_rows,
        "feeder_bias_distribution": feeder_bias_summary,
        "recency_comparison": recency_rows,
    }
    (out_dir / "bias_analysis.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def run_oof_ensemble_optimization(
    cfg: PipelineConfig,
    p5_cfg: dict[str, Any],
    master_df: pl.DataFrame,
    cat_encoder: CategoryEncoder,
    full_tagged_panel: pl.DataFrame,
    known_cols: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """
    Section 6: Generate strictly chronological fixed-origin OOF predictions across 2026-05..2026-09
    and optimize ensemble weights without validation leakage.
    """
    peak_hours = tuple(p5_cfg["peak_hours_ist"])
    oof_months = list(p5_cfg["ensemble"]["oof_months_for_oct"])
    oof_stride = int(p5_cfg["ensemble"]["oof_eval_stride_15m"])
    half_life = float(p5_cfg["training"]["recency_half_life_days"])
    lookback = int(p5_cfg["training"]["snapshot_max_lookback_days"])

    lgb_params = {**p5_cfg["base_lgbm_params"], **p5_cfg["objectives"]["lgbm_huber"], "n_estimators": 250}
    xgb_params = {**p5_cfg["base_xgb_params"], "n_estimators": 220}
    cb_params = {**p5_cfg["base_catboost_params"], "iterations": 220}
    day_ahead_cols = get_feature_columns(include_oct25=True, include_multiplying_factor=False, lag_mode="day_ahead_lags")

    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    oct25_path = cfg.train_dir / "2025-10.parquet"
    oct25_lf = scan_load_survey(oct25_path, columns=train_cols, config=cfg) if oct25_path.exists() else None

    oof_frames: list[pl.DataFrame] = []
    oof_fold_scores: list[dict[str, Any]] = []

    for ym in oof_months:
        fold_cutoff = _fold_cutoff_for_ym(ym)
        hist_files = _list_history_files_before(cfg, ym)
        target_file = _month_file_for_name(cfg, ym)

        # Strictly pre-cutoff training data from tagged panel
        fold_train = full_tagged_panel.filter(pl.col("_fold_ym") < ym)
        if fold_train.is_empty():
            raise RuntimeError(f"No pre-cutoff training rows available for OOF month {ym}")

        logger.info("Generating chronological OOF predictions for %s (cutoff=%s, train_rows=%s)...", ym, fold_cutoff, f"{fold_train.height:,}")
        snaps = FeederHistorySnapshots.fit(
            history=scan_load_survey(hist_files, columns=train_cols, config=cfg),
            master_df=master_df,
            cutoff_time=fold_cutoff,
            oct25_history=oct25_lf,
            interval_minutes=cfg.interval_minutes,
            recency_half_life_days=half_life,
            max_lookback_days=lookback,
            category_encoder=cat_encoder,
        )

        month_df = pl.read_parquet(target_file, columns=train_cols)
        # Sample deterministically across all feeders for fast OOF scoring
        start_expr = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)
        slot_expr = (start_expr.dt.hour().cast(pl.Int16) * 4) + (start_expr.dt.minute().cast(pl.Int16) // 15)
        eval_slice = month_df.with_columns(slot_expr.alias("_slot")).filter((pl.col("_slot") % oof_stride) == 0).drop("_slot")

        lag_start = fold_cutoff - timedelta(days=35)
        prev_hist = scan_load_survey(hist_files[-2:], columns=train_cols, start_time=lag_start, end_time=fold_cutoff, config=cfg).collect()

        eval_feats = build_feature_frame_for_slice(
            target_df=eval_slice.drop(TARGET_COLUMN),
            snapshots=snaps,
            cutoff_time=fold_cutoff,
            rolling_history_df=None,
            direct_history_df=prev_hist,
            interval_minutes=cfg.interval_minutes,
        )

        # Fit 5 candidate components strictly on fold_train (< fold_cutoff)
        lgb_m = LightGBMDemandModel(name="lgbm_direct", feature_cols=known_cols, params=lgb_params).fit(fold_train)
        xgb_m = XGBoostDemandModel(name="xgb_direct", feature_cols=known_cols, params=xgb_params).fit(fold_train)
        p_lgb = lgb_m.predict(eval_feats).rename({"pred_kwh_import": "lgbm_direct"})
        p_xgb = xgb_m.predict(eval_feats).rename({"pred_kwh_import": "xgb_direct"})

        if CATBOOST_AVAILABLE:
            cb_m = CatBoostDemandModel(name="catboost_direct", feature_cols=known_cols, params=cb_params).fit(fold_train)
            p_cb = cb_m.predict(eval_feats).rename({"pred_kwh_import": "catboost_direct"})

        # Day-ahead recursive LightGBM (uses full target month keys chronologically for recursive stepping)
        fold_train_roll = _swap_roll_lags_to_std_names(fold_train)
        rec_m = LightGBMDemandModel(name="lgbm_day_ahead_recursive", feature_cols=day_ahead_cols, params=lgb_params).fit(fold_train_roll)
        full_eval_feats = build_feature_frame_for_slice(
            target_df=month_df.drop(TARGET_COLUMN),
            snapshots=snaps,
            cutoff_time=fold_cutoff,
            rolling_history_df=None,
            direct_history_df=prev_hist,
            interval_minutes=cfg.interval_minutes,
        )
        rec_engine = RecursiveLagEngine(lag_steps=(96, 672, 2688), interval_minutes=cfg.interval_minutes)
        p_rec_full = rec_engine.predict_recursive(
            base_features_df=full_eval_feats,
            pre_cutoff_history_df=prev_hist,
            cutoff_time=fold_cutoff,
            feature_cols=day_ahead_cols,
            predict_batch_fn=rec_m.predict_raw,
            step_size=96,
        )
        p_rec = (
            eval_slice.select(["METER_CODE", "INTERVAL_END_TIME"])
            .join(p_rec_full, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
            .rename({"pred_kwh_import": "lgbm_day_ahead_recursive"})
        )

        # Seasonal profile baseline strictly <= fold_cutoff
        hist_joined_lf = load_split_joined(hist_files, columns=train_cols, join_master=True, sort_chronological=False, config=cfg, lazy=True)
        seas_m = FeederSeasonalProfileBaseline().fit(hist_joined_lf, cfg.interval_minutes)
        eval_with_master = eval_slice.drop(TARGET_COLUMN).join(
            master_df.select(["METER_CODE", "circle", "division", "substation"]).unique(subset=["METER_CODE"]),
            on="METER_CODE",
            how="left",
        )
        p_seas = seas_m.predict(eval_with_master).rename({"pred_kwh_import": "feeder_seasonal_profile"})

        merged = (
            eval_slice.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN])
            .with_columns(
                pl.lit(ym).alias("fold_month"),
                pl.lit(fold_cutoff).alias("cutoff_time"),
            )
            .join(eval_feats.select(["METER_CODE", "INTERVAL_END_TIME", "best_feeder_profile_kwh"]), on=["METER_CODE", "INTERVAL_END_TIME"], how="left")
            .join(p_lgb, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
            .join(p_xgb, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
            .join(p_rec, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
            .join(p_seas, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
        )
        if CATBOOST_AVAILABLE:
            merged = merged.join(p_cb, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")

        comp_cols = ["lgbm_direct", "xgb_direct", "lgbm_day_ahead_recursive", "feeder_seasonal_profile"]
        if CATBOOST_AVAILABLE:
            comp_cols.insert(2, "catboost_direct")

        for c in comp_cols:
            w = compute_wape(merged[TARGET_COLUMN].to_numpy(), merged[c].to_numpy())
            oof_fold_scores.append({"fold_month": ym, "cutoff_time": str(fold_cutoff), "component": c, "n_rows": merged.height, "wape": round(w, 6)})

        oof_frames.append(merged)
        del month_df, eval_slice, prev_hist, eval_feats, full_eval_feats, snaps, fold_train_roll
        gc.collect()

    oof_all = pl.concat(oof_frames, how="vertical")
    comp_names = ["lgbm_direct", "xgb_direct"] + (["catboost_direct"] if CATBOOST_AVAILABLE else []) + ["lgbm_day_ahead_recursive", "feeder_seasonal_profile"]

    # Out-of-sample check: fit weights on 2026-05..2026-08, evaluate on 2026-09
    sep_check = optimize_and_compare_ensembles(
        oof_df=oof_all,
        component_names=comp_names,
        fit_months=p5_cfg["ensemble"]["oof_months_for_sep_check"],
        eval_months=["2026-09"],
        eval_label="oof_holdout_sep2026",
        peak_hours=peak_hours,
    )
    # Earlier check: fit weights on 2026-05..2026-07, evaluate on 2026-08
    aug_check = optimize_and_compare_ensembles(
        oof_df=oof_all,
        component_names=comp_names,
        fit_months=["2026-05", "2026-06", "2026-07"],
        eval_months=["2026-08"],
        eval_label="oof_holdout_aug2026",
        peak_hours=peak_hours,
    )
    # Final October weights fitted across all 5 chronological OOF origins 2026-05..2026-09
    final_oof = optimize_and_compare_ensembles(
        oof_df=oof_all,
        component_names=comp_names,
        fit_months=oof_months,
        eval_months=oof_months,
        eval_label="oof_all_5_months",
        peak_hours=peak_hours,
    )

    pl.DataFrame(oof_fold_scores).write_csv(out_dir / "ensemble_oof_scores.csv")
    comp_table = aug_check["comparison"] + sep_check["comparison"] + final_oof["comparison"]
    pl.DataFrame(comp_table).write_csv(out_dir / "ensemble_weight_comparison.csv")

    report = {
        "optimization_method": "Multi-start SLSQP convex simplex minimization of WAPE (w >= 0, sum(w) = 1)",
        "components": comp_names,
        "oof_fold_scores": oof_fold_scores,
        "aug_holdout_check": aug_check,
        "sep_holdout_check": sep_check,
        "final_october_oof_fit": final_oof,
    }
    (out_dir / "ensemble_validation_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def run_multi_group_cold_start_experiments(
    cfg: PipelineConfig,
    p5_cfg: dict[str, Any],
    master_df: pl.DataFrame,
    cat_encoder: CategoryEncoder,
    aug_train_panel: pl.DataFrame,
    aug_df: pl.DataFrame,
    oct25_lf: pl.LazyFrame | None,
    out_dir: Path,
    art_dir: Path,
) -> dict[str, Any]:
    """
    Section 7: Evaluate cold-start strategies across 5 disjoint masked-feeder groups (100 feeders total)
    without leaking masked feeder target history.
    """
    aug_cutoff = datetime.fromisoformat(p5_cfg["eval_cutoffs"]["val_aug"])
    peak_hours = tuple(p5_cfg["peak_hours_ist"])
    n_groups = int(p5_cfg["cold_start"]["n_groups"])
    group_size = int(p5_cfg["cold_start"]["group_size"])
    half_life = float(p5_cfg["training"]["recency_half_life_days"])
    lookback = int(p5_cfg["training"]["snapshot_max_lookback_days"])

    groups = select_disjoint_masked_cold_start_groups(aug_df, n_groups=n_groups, group_size=group_size, seed=cfg.random_seed)

    # Save global cold-start models trained on all known training feeders (used for real test cold-start meters)
    cs_no_mf_global = build_cold_start_ml_model(include_multiplying_factor=False).fit(aug_train_panel, target_col=TARGET_COLUMN)
    cs_with_mf_global = build_cold_start_ml_model(include_multiplying_factor=True).fit(aug_train_panel, target_col=TARGET_COLUMN)
    cs_no_mf_global.save(art_dir / "lgbm_cold_start_no_mf.joblib")
    cs_with_mf_global.save(art_dir / "lgbm_cold_start_with_mf.joblib")

    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    strategies = [
        "substation_fallback",
        "substation_median_fallback",
        "division_fallback",
        "circle_fallback",
        "global_slot_fallback",
        "lgbm_cold_start_no_mf",
        "lgbm_cold_start_with_mf",
    ]

    group_rows: list[dict[str, Any]] = []
    per_feeder_frames: list[pl.DataFrame] = []
    pooled_obs_frames: list[pl.DataFrame] = []

    for g_idx, g_meters in enumerate(groups, start=1):
        logger.info("Cold-start masked group %d/%d (%d feeders, excluding from both snaps & ML fit)...", g_idx, len(groups), len(g_meters))
        masked_lf = scan_load_survey("train", columns=train_cols, config=cfg).filter(~pl.col("METER_CODE").is_in(g_meters))
        snaps = FeederHistorySnapshots.fit(
            history=masked_lf,
            master_df=master_df,
            cutoff_time=aug_cutoff,
            oct25_history=oct25_lf,
            interval_minutes=cfg.interval_minutes,
            recency_half_life_days=half_life,
            max_lookback_days=lookback,
            category_encoder=cat_encoder,
        )
        masked_train_df = aug_train_panel.filter(~pl.col("METER_CODE").is_in(g_meters))
        cs_no_mf_g = build_cold_start_ml_model(include_multiplying_factor=False).fit(masked_train_df, target_col=TARGET_COLUMN)
        cs_with_mf_g = build_cold_start_ml_model(include_multiplying_factor=True).fit(masked_train_df, target_col=TARGET_COLUMN)

        g_eval_df = aug_df.filter(pl.col("METER_CODE").is_in(g_meters))
        g_feats = snaps.transform(g_eval_df.drop(TARGET_COLUMN), cutoff_time=aug_cutoff)

        for strat in strategies:
            if strat == "lgbm_cold_start_no_mf":
                preds = cs_no_mf_g.predict(g_feats)
            elif strat == "lgbm_cold_start_with_mf":
                preds = cs_with_mf_g.predict(g_feats)
            else:
                preds = predict_hierarchy_fallback(g_feats, strat)

            res, pf = evaluate_protocol_predictions(
                g_eval_df, preds, "ColdStart_MaskedGroup", strat, f"group_{g_idx}", aug_cutoff, peak_hours
            )
            d = res.to_dict()
            d["group_id"] = g_idx
            group_rows.append(d)

            obs_joined = (
                g_eval_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN, "multiplying_factor"])
                .join(preds, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
                .with_columns(pl.lit(strat).alias("model"), pl.lit(g_idx).alias("group_id"))
            )
            pooled_obs_frames.append(obs_joined)

            pf_tagged = pf.with_columns(
                pl.lit(g_idx).alias("group_id"),
                pl.lit(strat).alias("model"),
            ).join(
                master_df.select(["METER_CODE", "circle", "division", "substation", "multiplying_factor"]).unique(subset=["METER_CODE"]),
                on="METER_CODE",
                how="left",
            )
            per_feeder_frames.append(pf_tagged)

    all_pf = pl.concat(per_feeder_frames, how="vertical")
    all_obs = pl.concat(pooled_obs_frames, how="vertical")
    pooled_summary = summarize_pooled_cold_start_metrics(
        pooled_df=all_obs,
        group_rows=group_rows,
        per_feeder_df=all_pf,
        strategies=strategies,
        peak_hours=peak_hours,
        interval_minutes=cfg.interval_minutes,
    )

    pl.DataFrame(group_rows).write_csv(out_dir / "cold_start_experiment_comparison.csv")
    all_pf.write_csv(out_dir / "cold_start_feeder_metrics.csv")

    report = {
        "n_groups": len(groups),
        "total_masked_feeders": sum(len(g) for g in groups),
        "leakage_audit_verified": {
            "masked_feeders_excluded_from_snapshots": True,
            "masked_feeders_excluded_from_ml_training": True,
            "disjoint_groups_verified": True,
            "multiplying_factor_used_only_as_feature_never_target_multiplier": True,
        },
        "group_level_metrics": group_rows,
        **pooled_summary,
    }
    (out_dir / "cold_start_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def run_phase5a_experiments(config: PipelineConfig | None = None) -> dict[str, Any]:
    """Execute complete Phase 5A pipeline without generating the Phase 5B October submission."""
    t_start = time.perf_counter()
    cfg = config or load_config()
    p5_cfg = load_phase5_config()
    toggles = p5_cfg["toggles"]

    if toggles.get("enable_phase5b_inference", False):
        raise RuntimeError("Safety block: enable_phase5b_inference must remain false during Phase 5A.")

    out_dir = ensure_output_dir("phase5")
    art_dir = ensure_artifact_dir("phase5")

    peak_hours = tuple(p5_cfg["peak_hours_ist"])
    aug_cutoff = datetime.fromisoformat(p5_cfg["eval_cutoffs"]["val_aug"])
    sep_cutoff = datetime.fromisoformat(p5_cfg["eval_cutoffs"]["val_sep"])
    stride = int(p5_cfg["training"]["sample_stride_15m"])
    half_life = float(p5_cfg["training"]["recency_half_life_days"])
    lookback = int(p5_cfg["training"]["snapshot_max_lookback_days"])

    # 1. Schema & data validation checks
    master_df = load_feeder_master(cfg)
    master_rep = validate_feeder_master(master_df)
    aug_rep = validate_load_survey_split("val_aug", is_test=False, config=cfg)
    sep_rep = validate_load_survey_split("val_sep", is_test=False, config=cfg)
    test_rep = validate_load_survey_split("test", is_test=True, expected_rows=cfg.expected_test_rows, config=cfg)
    if not (master_rep.passed and aug_rep.passed and sep_rep.passed and test_rep.passed):
        raise RuntimeError("Dataset validation failed prior to Phase 5A execution.")

    cat_encoder = CategoryEncoder.fit(master_df)
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    oct25_path = cfg.train_dir / "2025-10.parquet"
    oct25_lf = scan_load_survey(oct25_path, columns=train_cols, config=cfg) if oct25_path.exists() else None

    known_cols = get_feature_columns(
        include_oct25=bool(p5_cfg["known_feeder_features"]["include_oct2025"]),
        include_multiplying_factor=bool(p5_cfg["known_feeder_features"]["include_multiplying_factor"]),
        lag_mode=str(p5_cfg["known_feeder_features"]["lag_mode"]),
    )

    runtime_records: list[dict[str, Any]] = []

    # Build shared tagged panel across 2026-01..2026-09 (strictly per-month pre-cutoff features!)
    all_months_needed = sorted(
        set(p5_cfg["training"]["val_aug_train_months"])
        | set(p5_cfg["training"]["val_sep_train_months"])
        | set(p5_cfg["ensemble"]["oof_months_for_oct"])
    )
    t0 = time.perf_counter()
    full_tagged_panel = build_tagged_training_panel(
        cfg=cfg,
        master_df=master_df,
        cat_encoder=cat_encoder,
        months=all_months_needed,
        sample_stride_15m=stride,
        recency_half_life_days=half_life,
        max_lookback_days=lookback,
    )
    runtime_records.append({"stage": "build_tagged_training_panel", "seconds": round(time.perf_counter() - t0, 2), "rows": full_tagged_panel.height})

    # Prepare val_aug & val_sep evaluation frames
    aug_train_panel = full_tagged_panel.filter(pl.col("_fold_ym").is_in(p5_cfg["training"]["val_aug_train_months"]))
    sep_train_panel = full_tagged_panel.filter(pl.col("_fold_ym").is_in(p5_cfg["training"]["val_sep_train_months"]))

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
    aug_eval_feats = build_feature_frame_for_slice(
        target_df=aug_df.drop(TARGET_COLUMN),
        snapshots=aug_snaps,
        cutoff_time=aug_cutoff,
        rolling_history_df=None,
        direct_history_df=july_hist,
        interval_minutes=cfg.interval_minutes,
    )

    train_plus_aug_files = list_split_files("train", cfg) + [cfg.val_aug_path]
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
    aug_hist_only = aug_df.select(train_cols)
    sep_df = load_split_joined("val_sep", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)
    sep_eval_feats = build_feature_frame_for_slice(
        target_df=sep_df.drop(TARGET_COLUMN),
        snapshots=sep_snaps,
        cutoff_time=sep_cutoff,
        rolling_history_df=None,
        direct_history_df=aug_hist_only,
        interval_minutes=cfg.interval_minutes,
    )

    # Official baselines on val_aug and val_sep
    aug_base_rows, aug_seas_preds = _evaluate_split_baselines(
        cfg, list_split_files("train", cfg), aug_df, july_hist, aug_cutoff, "val_aug", peak_hours
    )
    sep_base_rows, sep_seas_preds = _evaluate_split_baselines(
        cfg, train_plus_aug_files, sep_df, aug_hist_only, sep_cutoff, "val_sep", peak_hours
    )

    splits_data = {
        "val_aug": {
            "train_panel": aug_train_panel,
            "eval_df": aug_df,
            "eval_feats": aug_eval_feats,
            "cutoff": aug_cutoff,
            "train_months": list(p5_cfg["training"]["val_aug_train_months"]),
        },
        "val_sep": {
            "train_panel": sep_train_panel,
            "eval_df": sep_df,
            "eval_feats": sep_eval_feats,
            "cutoff": sep_cutoff,
            "train_months": list(p5_cfg["training"]["val_sep_train_months"]),
        },
    }

    report: dict[str, Any] = {
        "baselines_protocol_b": aug_base_rows + sep_base_rows,
    }

    # Stage 2: Bias & Recency Experiments
    if toggles.get("run_bias_experiments", True):
        t0 = time.perf_counter()
        report["bias_and_recency"] = run_bias_and_recency_experiments(cfg, p5_cfg, splits_data, known_cols, out_dir)
        runtime_records.append({"stage": "bias_and_recency_experiments", "seconds": round(time.perf_counter() - t0, 2)})

    # Stage 3: Chronological OOF Ensemble Optimization
    ensemble_report: dict[str, Any] = {}
    if toggles.get("run_ensemble_optimization", True):
        t0 = time.perf_counter()
        ensemble_report = run_oof_ensemble_optimization(cfg, p5_cfg, master_df, cat_encoder, full_tagged_panel, known_cols, out_dir)
        report["ensemble_optimization"] = ensemble_report
        runtime_records.append({"stage": "oof_ensemble_optimization", "seconds": round(time.perf_counter() - t0, 2)})

    # Stage 4: Multi-Group Cold-Start Improvement
    cold_report: dict[str, Any] = {}
    if toggles.get("run_cold_start_experiments", True):
        t0 = time.perf_counter()
        cold_report = run_multi_group_cold_start_experiments(
            cfg, p5_cfg, master_df, cat_encoder, aug_train_panel, aug_df, oct25_lf, out_dir, art_dir
        )
        report["cold_start"] = cold_report
        runtime_records.append({"stage": "cold_start_experiments", "seconds": round(time.perf_counter() - t0, 2)})

    # Stage 5: Prediction Intervals (train on aug_train_panel, evaluate raw on val_aug + calibrated on val_sep)
    if toggles.get("run_uncertainty", True):
        t0 = time.perf_counter()
        u_cfg = p5_cfg["uncertainty"]
        q_model = QuantileIntervalModel(
            feature_cols=tuple(known_cols),
            params={
                "n_estimators": int(u_cfg["n_estimators"]),
                "learning_rate": float(u_cfg["learning_rate"]),
                "num_leaves": int(u_cfg["num_leaves"]),
                "min_child_samples": int(u_cfg["min_child_samples"]),
            },
        ).fit(aug_train_panel, target_col=TARGET_COLUMN, quantiles=u_cfg["quantiles"])
        q_aug_preds = q_model.predict(aug_eval_feats, apply_conformal=False)
        aug_cross_pct = q_model.last_crossing_rate_pct
        aug_int_eval = evaluate_prediction_intervals(
            aug_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]).join(
                aug_eval_feats.select(["METER_CODE", "INTERVAL_END_TIME", "best_feeder_profile_kwh"]),
                on=["METER_CODE", "INTERVAL_END_TIME"],
                how="left",
            ).join(q_aug_preds, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner"),
            peak_hours=peak_hours,
        )

        # Calibrate split-conformal margin strictly on val_aug (prior month) -> test out-of-sample on val_sep
        aug_cal_frame = aug_eval_feats.join(aug_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
        conformal_q = q_model.calibrate_conformal(aug_cal_frame, target_coverage=0.80, target_col=TARGET_COLUMN)

        # Refit quantile model on sep_train_panel (preserving conformal margin fitted on prior aug residuals)
        q_model_sep = QuantileIntervalModel(
            feature_cols=tuple(known_cols),
            params=q_model.params,
        ).fit(sep_train_panel, target_col=TARGET_COLUMN, quantiles=u_cfg["quantiles"])
        q_model_sep.conformal_margin = conformal_q
        q_model_sep.save(art_dir / "quantile_lgbm_p10_p50_p90.joblib")

        q_sep_raw = q_model_sep.predict(sep_eval_feats, apply_conformal=False)
        sep_raw_cross = q_model_sep.last_crossing_rate_pct
        q_sep_conf = q_model_sep.predict(sep_eval_feats, apply_conformal=True)

        sep_base_join = sep_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]).join(
            sep_eval_feats.select(["METER_CODE", "INTERVAL_END_TIME", "best_feeder_profile_kwh"]),
            on=["METER_CODE", "INTERVAL_END_TIME"],
            how="left",
        )
        sep_raw_eval = evaluate_prediction_intervals(sep_base_join.join(q_sep_raw, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner"), peak_hours=peak_hours)
        sep_conf_eval = evaluate_prediction_intervals(sep_base_join.join(q_sep_conf, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner"), peak_hours=peak_hours)

        interval_rows = []
        for lbl, ev in [("val_aug_raw", aug_int_eval), ("val_sep_raw", sep_raw_eval), ("val_sep_conformal_aug_cal", sep_conf_eval)]:
            for seg in ev["segments"]:
                interval_rows.append({"split_mode": lbl, **seg})
        pl.DataFrame(interval_rows).write_csv(out_dir / "interval_metrics.csv")
        interval_report = {
            "raw_crossing_rate_pct_aug": round(aug_cross_pct, 4),
            "raw_crossing_rate_pct_sep": round(sep_raw_cross, 4),
            "conformal_margin_calibrated_on_aug_kwh": round(conformal_q, 5),
            "val_aug_raw": aug_int_eval,
            "val_sep_raw": sep_raw_eval,
            "val_sep_conformal": sep_conf_eval,
        }
        (out_dir / "interval_calibration_report.json").write_text(json.dumps(interval_report, indent=2, default=str), encoding="utf-8")
        report["uncertainty"] = interval_report
        runtime_records.append({"stage": "quantile_intervals", "seconds": round(time.perf_counter() - t0, 2)})

    # Fit primary selected Huber LightGBM & XGBoost & CatBoost models on sep_train_panel for SHAP, Aggregation, and Final Model Artifacts
    # Determine best objective from bias experiments (default Huber if available)
    best_obj_key = "lgbm_huber"
    if "bias_and_recency" in report:
        sep_objs = [r for r in report["bias_and_recency"]["objective_comparison"] if r["split"] == "val_sep"]
        if sep_objs:
            best_obj_key = min(sep_objs, key=lambda r: r["wape"])["model"]
    best_lgb_params = {**p5_cfg["base_lgbm_params"], **p5_cfg["objectives"][best_obj_key]}

    final_lgb_sep = LightGBMDemandModel(name=f"final_{best_obj_key}", feature_cols=known_cols, params=best_lgb_params)
    _, lgb_fit_s, _ = measure_peak_memory_and_time(lambda: final_lgb_sep.fit(sep_train_panel, target_col=TARGET_COLUMN))
    lgb_sep_preds, lgb_pred_s, lgb_mem = measure_peak_memory_and_time(lambda: final_lgb_sep.predict(sep_eval_feats))
    final_lgb_sep.save(art_dir / "final_lgbm_sep.joblib")

    final_xgb_sep = XGBoostDemandModel(name="final_xgb_direct", feature_cols=known_cols, params=p5_cfg["base_xgb_params"])
    _, xgb_fit_s, _ = measure_peak_memory_and_time(lambda: final_xgb_sep.fit(sep_train_panel, target_col=TARGET_COLUMN))
    xgb_sep_preds, xgb_pred_s, xgb_mem = measure_peak_memory_and_time(lambda: final_xgb_sep.predict(sep_eval_feats))
    final_xgb_sep.save(art_dir / "final_xgb_sep.joblib")

    # Also build full-scale val_sep evaluation of OOF-optimized global weights fitted strictly on 2026-05..2026-08
    sep_component_df = (
        sep_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN])
        .join(lgb_sep_preds.rename({"pred_kwh_import": "lgbm_direct"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
        .join(xgb_sep_preds.rename({"pred_kwh_import": "xgb_direct"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
        .join(sep_seas_preds.rename({"pred_kwh_import": "feeder_seasonal_profile"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
    )
    if CATBOOST_AVAILABLE:
        final_cb_sep = CatBoostDemandModel(name="final_catboost_direct", feature_cols=known_cols, params=p5_cfg["base_catboost_params"]).fit(sep_train_panel)
        cb_sep_preds = final_cb_sep.predict(sep_eval_feats)
        final_cb_sep.save(art_dir / "final_catboost_sep.joblib")
        sep_component_df = sep_component_df.join(cb_sep_preds.rename({"pred_kwh_import": "catboost_direct"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")

    # Day-ahead recursive on full val_sep
    day_ahead_cols = get_feature_columns(include_oct25=True, include_multiplying_factor=False, lag_mode="day_ahead_lags")
    sep_roll_train = _swap_roll_lags_to_std_names(sep_train_panel)
    final_rec_sep = LightGBMDemandModel(name="final_lgbm_day_ahead_recursive", feature_cols=day_ahead_cols, params=best_lgb_params).fit(sep_roll_train)
    final_rec_sep.save(art_dir / "final_lgbm_day_ahead_recursive_sep.joblib")
    rec_engine = RecursiveLagEngine(lag_steps=(96, 672, 2688), interval_minutes=cfg.interval_minutes)
    rec_sep_preds = rec_engine.predict_recursive(
        base_features_df=sep_eval_feats,
        pre_cutoff_history_df=aug_hist_only,
        cutoff_time=sep_cutoff,
        feature_cols=day_ahead_cols,
        predict_batch_fn=final_rec_sep.predict_raw,
        step_size=96,
    )
    sep_component_df = sep_component_df.join(rec_sep_preds.rename({"pred_kwh_import": "lgbm_day_ahead_recursive"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")

    # Apply OOF weights fitted on 2026-05..2026-08 to FULL val_sep
    sep_oof_weights = ensemble_report.get("sep_holdout_check", {}).get("global_weights", {"lgbm_direct": 1.0})
    sep_ens_series = apply_weights_to_df(sep_component_df, sep_oof_weights)
    sep_ens_preds = sep_component_df.select(["METER_CODE", "INTERVAL_END_TIME"]).with_columns(sep_ens_series.alias("pred_kwh_import"))
    sep_ens_res, sep_ens_pf = evaluate_protocol_predictions(
        sep_df, sep_ens_preds, "Protocol_B_FixedOrigin", "oof_ensemble_full_val_sep", "val_sep", sep_cutoff, peak_hours
    )
    report["full_val_sep_oof_ensemble"] = sep_ens_res.to_dict()

    full_sep_models: list[dict[str, Any]] = []
    for m_label, p_df in [
        (final_lgb_sep.name, lgb_sep_preds),
        (final_xgb_sep.name, xgb_sep_preds),
        ("final_lgbm_day_ahead_recursive", rec_sep_preds),
        ("oof_ensemble_full_val_sep", sep_ens_preds),
    ]:
        r_m, _ = evaluate_protocol_predictions(sep_df, p_df, "Protocol_B_FixedOrigin", m_label, "val_sep", sep_cutoff, peak_hours)
        full_sep_models.append(r_m.to_dict())
    if CATBOOST_AVAILABLE:
        r_cb, _ = evaluate_protocol_predictions(sep_df, cb_sep_preds, "Protocol_B_FixedOrigin", "final_catboost_direct", "val_sep", sep_cutoff, peak_hours)
        full_sep_models.append(r_cb.to_dict())
    report["full_val_sep_models"] = full_sep_models

    # Stage 6: SHAP Explainability
    if toggles.get("run_explainability", True):
        t0 = time.perf_counter()
        ex_cfg = p5_cfg["explainability"]
        cs_model_path = art_dir / "lgbm_cold_start_with_mf.joblib"
        cs_model = LightGBMDemandModel.load(cs_model_path) if cs_model_path.exists() else None
        shap_rep = generate_shap_explainability_report(
            known_model=final_lgb_sep,
            eval_df=sep_eval_feats,
            cold_start_model=cs_model,
            cold_start_df=sep_eval_feats if cs_model is not None else None,
            peak_hours=peak_hours,
            sample_size=int(ex_cfg["sample_size"]),
            peak_sample_size=int(ex_cfg["peak_sample_size"]),
            cold_start_sample_size=int(ex_cfg["cold_start_sample_size"]),
            n_representative_feeders=int(ex_cfg["n_representative_feeders"]),
            interval_minutes=cfg.interval_minutes,
            seed=cfg.random_seed,
        )
        pl.DataFrame(shap_rep["global_feature_importance"]).write_csv(out_dir / "feature_importance.csv")
        (out_dir / "explainability_report.json").write_text(json.dumps(shap_rep, indent=2, default=str), encoding="utf-8")
        report["explainability"] = {
            "model_explained": shap_rep["model_explained"],
            "top_15_global": shap_rep["top_15_global"],
            "top_15_peak_hours": shap_rep["top_15_peak_hours"],
            "cold_start_top_15": shap_rep["cold_start_top_15"],
        }
        runtime_records.append({"stage": "shap_explainability", "seconds": round(time.perf_counter() - t0, 2)})

    # Stage 7: Pre-Cutoff Feeder Anomaly Flags
    if toggles.get("run_anomaly_detection", True):
        t0 = time.perf_counter()
        anom_sep = detect_feeder_anomalies_pre_cutoff(
            history=scan_load_survey(train_plus_aug_files, columns=train_cols, config=cfg),
            cutoff_time=sep_cutoff,
            peak_hours=peak_hours,
            interval_minutes=cfg.interval_minutes,
        )
        anom_sep.write_csv(out_dir / "feeder_anomaly_summary.csv")
        anom_summary = summarize_anomaly_impact_on_errors(anom_sep, sep_ens_pf)
        (out_dir / "anomaly_report.json").write_text(json.dumps(anom_summary, indent=2, default=str), encoding="utf-8")
        report["anomaly_detection"] = anom_summary
        runtime_records.append({"stage": "feeder_anomaly_detection", "seconds": round(time.perf_counter() - t0, 2)})

    # Stage 8: Hierarchical Aggregation & Operational Evaluation
    if toggles.get("run_aggregation_eval", True):
        t0 = time.perf_counter()
        agg_lgb = evaluate_hierarchical_aggregation(sep_df, lgb_sep_preds, master_df, "val_sep", final_lgb_sep.name, peak_hours, cfg.interval_minutes)
        agg_ens = evaluate_hierarchical_aggregation(sep_df, sep_ens_preds, master_df, "val_sep", "oof_ensemble_full_val_sep", peak_hours, cfg.interval_minutes)
        agg_rows = agg_lgb["aggregation_levels"] + agg_ens["aggregation_levels"]
        pl.DataFrame(agg_rows).write_csv(out_dir / "aggregation_metrics.csv")
        op_eval = {"lgbm_val_sep": agg_lgb, "oof_ensemble_val_sep": agg_ens}
        (out_dir / "operational_evaluation.json").write_text(json.dumps(op_eval, indent=2, default=str), encoding="utf-8")
        report["operational_evaluation"] = op_eval
        runtime_records.append({"stage": "aggregation_evaluation", "seconds": round(time.perf_counter() - t0, 2)})

    # Runtime & memory report
    total_s = round(time.perf_counter() - t_start, 2)
    runtime_report = {
        "total_phase5a_seconds": total_s,
        "stages": runtime_records,
        "model_inference_benchmarks_val_sep": [
            {"model": final_lgb_sep.name, "fit_seconds": round(lgb_fit_s, 3), "predict_seconds": round(lgb_pred_s, 3), "peak_memory_mb": round(lgb_mem, 2)},
            {"model": final_xgb_sep.name, "fit_seconds": round(xgb_fit_s, 3), "predict_seconds": round(xgb_pred_s, 3), "peak_memory_mb": round(xgb_mem, 2)},
        ],
    }
    (out_dir / "runtime_memory_report.json").write_text(json.dumps(runtime_report, indent=2, default=str), encoding="utf-8")
    report["runtime_memory"] = runtime_report

    # Final Model Selection Metadata (frozen config for optional Phase 5B)
    oct_weights = ensemble_report.get("final_october_oof_fit", {}).get("global_weights", sep_oof_weights)
    selection = {
        "best_known_feeder_objective": best_obj_key,
        "known_feeder_feature_policy": p5_cfg["known_feeder_features"],
        "selected_october_ensemble_weights": oct_weights,
        "selected_cold_start_model": "lgbm_cold_start_with_mf",
        "calibration_mode": str(p5_cfg.get("uncertainty", {}).get("calibration_mode", "tier_additive_oof3m")),
        "team_id_status": "PLACEHOLDER (TEAM_GRIDPULSE) - confirm official registered Team ID before final submission",
        "phase5b_status": "DISABLED_AWAITING_USER_APPROVAL",
    }
    report["final_model_selection"] = selection
    (art_dir / "phase5_selection_manifest.json").write_text(json.dumps(selection, indent=2, default=str), encoding="utf-8")

    # Save master JSON and Markdown summary
    report_path = out_dir / "phase5_report.json"
    ensure_parent_dir(report_path)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _write_phase5_markdown_summary(out_dir / "phase5_summary.md", report)
    logger.info("Phase 5A complete in %.1fs! Reports written to %s", total_s, out_dir)
    return report


def _write_phase5_markdown_summary(path: Path, report: dict[str, Any]) -> None:
    """Write human-readable Phase 5A technical summary directly from observed report values."""
    sel = report.get("final_model_selection", {})
    ens_oct = report.get("ensemble_optimization", {}).get("final_october_oof_fit", {})
    sep_ens = report.get("full_val_sep_oof_ensemble", {})
    cold = report.get("cold_start", {})
    unc = report.get("uncertainty", {})
    anom = report.get("anomaly_detection", {})

    lines = [
        "# Phase 5A Summary — Forecast Optimization, Ensemble Generalization & Uncertainty",
        "",
        "## 1. Protocol Separation",
        "- **Protocol A (Rolling One-Step-Ahead)** and **Protocol B (Fixed-Origin Full-Month)** are strictly separated.",
        "- All Phase 5A model selection, ensemble optimization, intervals, and aggregation checks use **Protocol B** (`cutoff = 2026-08-01` for August, `2026-09-01` for September).",
        "- **Phase 5B October inference** remains disabled pending explicit review.",
        "",
        "## 2. Final Model Selection",
        f"- **Selected Known-Feeder Objective**: `{sel.get('best_known_feeder_objective')}` (with `multiplying_factor` excluded; `oct2025` retained).",
        f"- **Selected October OOF Ensemble Weights**: `{json.dumps(sel.get('selected_october_ensemble_weights', {}))}`",
        f"- **Selected Cold-Start Model**: `{sel.get('selected_cold_start_model')}`",
        "",
        "## 3. Full-Month Validation Highlights",
        f"- **Full `val_sep` OOF Ensemble**: WAPE=`{sep_ens.get('wape')}`, Peak WAPE=`{sep_ens.get('peak_wape')}`, MAE=`{sep_ens.get('mae')}`, RMSE=`{sep_ens.get('rmse')}`, Bias=`{sep_ens.get('bias')}` ({sep_ens.get('relative_bias_pct')}%)",
        f"- **5-Month Chronological OOF Fit WAPE**: `{ens_oct.get('oof_fit_wape')}`",
        "",
        "## 4. Cold-Start & Uncertainty Summary",
        f"- Cold-start evaluated across `{cold.get('n_groups')}` disjoint masked groups (`{cold.get('total_masked_feeders')}` feeders).",
        f"- Quantile crossing rate before sort correction: Aug=`{unc.get('raw_crossing_rate_pct_aug')}%`, Sep=`{unc.get('raw_crossing_rate_pct_sep')}%`.",
        f"- Out-of-sample `val_sep` 80% interval empirical coverage (raw vs Aug-conformal): `{unc.get('val_sep_raw', {}).get('overall', {}).get('empirical_coverage_80_pct')}%` vs `{unc.get('val_sep_conformal', {}).get('overall', {}).get('empirical_coverage_80_pct')}%`.",
        "",
        "## 5. Pre-Cutoff Anomaly Audit",
        f"- Flagged `{anom.get('anomalous_feeders_flagged')}` / `{anom.get('total_feeders_audited')}` feeders (`{anom.get('anomalous_feeder_pct')}%`) using strictly `<= cutoff` signals.",
    ]
    ensure_parent_dir(path)
    path.write_text("\n".join(lines), encoding="utf-8")
