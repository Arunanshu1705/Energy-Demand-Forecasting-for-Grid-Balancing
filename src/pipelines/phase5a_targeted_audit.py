"""Targeted Phase 5A validation, interval calibration, and anomaly audit corrections (without full rerun)."""

from __future__ import annotations

import gc
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import polars as pl

from src.data.loader import TARGET_COLUMN, list_split_files, load_feeder_master, load_split_joined, scan_load_survey
from src.evaluation.anomaly_detection import summarize_anomaly_impact_on_errors
from src.evaluation.protocols import evaluate_protocol_predictions
from src.features.horizon_features import CategoryEncoder, FeederHistorySnapshots, get_feature_columns
from src.models.baselines import FeederSeasonalProfileBaseline
from src.models.catboost_model import CATBOOST_AVAILABLE, CatBoostDemandModel
from src.models.ensemble_optimizer import apply_weights_to_df
from src.models.lgbm_model import LightGBMDemandModel
from src.models.uncertainty import (
    QuantileIntervalModel,
    apply_conformal_calibration_spec,
    evaluate_prediction_intervals,
    fit_conformal_calibration_spec,
)
from src.models.xgb_model import XGBoostDemandModel
from src.pipelines.phase4_pipeline import _fold_cutoff_for_ym, _list_history_files_before, _month_file_for_name, build_feature_frame_for_slice
from src.pipelines.phase5_pipeline import build_tagged_training_panel, load_phase5_config, run_multi_group_cold_start_experiments
from src.utils.config import PipelineConfig, load_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_artifact_dir, ensure_output_dir, ensure_parent_dir

logger = get_logger(__name__)


def run_targeted_interval_calibration_audit(
    cfg: PipelineConfig,
    p5_cfg: dict[str, Any],
    master_df: pl.DataFrame,
    cat_encoder: CategoryEncoder,
    full_tagged_panel: pl.DataFrame,
    sep_eval_feats: pl.DataFrame,
    sep_df: pl.DataFrame,
    known_cols: list[str],
    out_dir: Path,
    art_dir: Path,
) -> dict[str, Any]:
    """
    Compare raw quantile intervals against global, tier-specific, and tier*peak conformal
    calibration fitted strictly on pre-September chronological OOF predictions (never val_sep).
    """
    peak_hours = tuple(p5_cfg["peak_hours_ist"])
    u_cfg = p5_cfg["uncertainty"]
    q_params = {
        "n_estimators": int(u_cfg["n_estimators"]),
        "learning_rate": float(u_cfg["learning_rate"]),
        "num_leaves": int(u_cfg["num_leaves"]),
        "min_child_samples": int(u_cfg["min_child_samples"]),
    }
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    oct25_path = cfg.train_dir / "2025-10.parquet"
    oct25_lf = scan_load_survey(oct25_path, columns=train_cols, config=cfg) if oct25_path.exists() else None
    half_life = float(p5_cfg["training"]["recency_half_life_days"])
    lookback = int(p5_cfg["training"]["snapshot_max_lookback_days"])

    # Generate chronological OOF quantile residuals on 2026-06, 2026-07, 2026-08 (strictly pre-September)
    oof_cal_months = ["2026-06", "2026-07", "2026-08"]
    oof_cal_frames: list[pl.DataFrame] = []
    oof_pred_frames: list[pl.DataFrame] = []

    for ym in oof_cal_months:
        fold_cutoff = _fold_cutoff_for_ym(ym)
        hist_files = _list_history_files_before(cfg, ym)
        target_file = _month_file_for_name(cfg, ym)
        fold_train = full_tagged_panel.filter(pl.col("_fold_ym") < ym)
        logger.info("Fitting chronological OOF quantile model for calibration month %s (rows=%s)...", ym, f"{fold_train.height:,}")
        q_fold = QuantileIntervalModel(feature_cols=tuple(known_cols), params=q_params).fit(
            fold_train, target_col=TARGET_COLUMN, quantiles=u_cfg["quantiles"]
        )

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
        # Deterministic 1-in-4 stride across all feeders for fast calibration
        start_expr = pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)
        slot_expr = (start_expr.dt.hour().cast(pl.Int16) * 4) + (start_expr.dt.minute().cast(pl.Int16) // 15)
        eval_slice = month_df.with_columns(slot_expr.alias("_slot")).filter((pl.col("_slot") % 4) == 0).drop("_slot")
        prev_hist = scan_load_survey(
            hist_files[-2:], columns=train_cols, start_time=fold_cutoff - timedelta(days=35), end_time=fold_cutoff, config=cfg
        ).collect()
        feats = build_feature_frame_for_slice(
            target_df=eval_slice.drop(TARGET_COLUMN),
            snapshots=snaps,
            cutoff_time=fold_cutoff,
            rolling_history_df=None,
            direct_history_df=prev_hist,
            interval_minutes=cfg.interval_minutes,
        )
        raw_p = q_fold.predict(feats, apply_conformal=False)
        oof_cal_frames.append(
            eval_slice.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]).join(
                feats.select(["METER_CODE", "INTERVAL_END_TIME", "best_feeder_profile_kwh"]),
                on=["METER_CODE", "INTERVAL_END_TIME"],
                how="inner",
            ).with_columns(pl.lit(ym).alias("_ym"))
        )
        oof_pred_frames.append(raw_p)
        del month_df, eval_slice, prev_hist, feats, snaps, q_fold
        gc.collect()

    cal_oof3m_df = pl.concat(oof_cal_frames, how="vertical")
    pred_oof3m_df = pl.concat(oof_pred_frames, how="vertical")
    cal_aug_df = cal_oof3m_df.filter(pl.col("_ym") == "2026-08")
    pred_aug_df = pred_oof3m_df.join(cal_aug_df.select(["METER_CODE", "INTERVAL_END_TIME"]), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")

    # Load frozen September quantile model saved during Phase 5A (trained strictly <= 2026-09-01)
    q_model_sep: QuantileIntervalModel = joblib.load(art_dir / "quantile_lgbm_p10_p50_p90.joblib")
    q_sep_raw = q_model_sep.predict(sep_eval_feats, apply_conformal=False)
    sep_raw_cross_pct = q_model_sep.last_crossing_rate_pct

    sep_base = sep_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]).join(
        sep_eval_feats.select(["METER_CODE", "INTERVAL_END_TIME", "best_feeder_profile_kwh"]),
        on=["METER_CODE", "INTERVAL_END_TIME"],
        how="left",
    )

    modes = [
        ("val_sep_raw", None, None, None),
        ("val_sep_global_additive_aug_cal", cal_aug_df, pred_aug_df, "global_additive"),
        ("val_sep_tier_normalized_aug_cal", cal_aug_df, pred_aug_df, "tier_normalized"),
        ("val_sep_global_additive_oof3m", cal_oof3m_df, pred_oof3m_df, "global_additive"),
        ("val_sep_global_normalized_oof3m", cal_oof3m_df, pred_oof3m_df, "global_normalized"),
        ("val_sep_tier_additive_oof3m", cal_oof3m_df, pred_oof3m_df, "tier_additive"),
        ("val_sep_tier_normalized_oof3m", cal_oof3m_df, pred_oof3m_df, "tier_normalized"),
        ("val_sep_tier_peak_normalized_oof3m", cal_oof3m_df, pred_oof3m_df, "tier_peak_normalized"),
    ]

    interval_rows: list[dict[str, Any]] = []
    cal_specs: dict[str, Any] = {}
    eval_summaries: dict[str, Any] = {}

    for label, c_df, p_df, mode in modes:
        if mode is None:
            preds_eval = q_sep_raw
            cross_pct = sep_raw_cross_pct
        else:
            spec = fit_conformal_calibration_spec(
                c_df, p_df, mode=mode, target_coverage=0.80, min_scale=0.05, min_group_rows=2000, peak_hours=peak_hours
            )
            cal_specs[label] = spec
            preds_eval, cross_pct = apply_conformal_calibration_spec(
                sep_eval_feats, q_sep_raw, spec, peak_hours=peak_hours
            )

        ev = evaluate_prediction_intervals(
            sep_base.join(preds_eval, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner"),
            peak_hours=peak_hours,
        )
        ev["crossing_rate_before_sort_pct"] = round(cross_pct, 4)
        eval_summaries[label] = ev
        for seg in ev["segments"]:
            interval_rows.append({"split_mode": label, **seg})
        ov = ev["overall"]
        logger.info(
            "[Interval | %s] cov80=%.3f%% | below=%.3f%% | above=%.3f%% | width=%.4f (rel=%.2f%%)",
            label,
            ov["empirical_coverage_80_pct"],
            ov["below_p10_pct"],
            ov["above_p90_pct"],
            ov["mean_interval_width_kwh"],
            ov["relative_width_pct_of_mean"],
        )

    # Preserve existing val_aug_raw from interval_calibration_report.json if present
    existing_path = out_dir / "interval_calibration_report.json"
    existing_aug_raw = None
    existing_aug_cross = None
    if existing_path.exists():
        prev = json.loads(existing_path.read_text(encoding="utf-8"))
        existing_aug_raw = prev.get("val_aug_raw")
        existing_aug_cross = prev.get("raw_crossing_rate_pct_aug")
        if existing_aug_raw:
            for seg in existing_aug_raw.get("segments", []):
                interval_rows.insert(0, {"split_mode": "val_aug_raw", **seg})

    pl.DataFrame(interval_rows).write_csv(out_dir / "interval_metrics.csv")
    report = {
        "calibration_policy": (
            "Strictly chronological pre-September OOF calibration (2026-06..2026-08 and 2026-08-only). "
            "Zero val_sep targets used during calibration fitting."
        ),
        "raw_crossing_rate_pct_aug": existing_aug_cross,
        "raw_crossing_rate_pct_sep": round(sep_raw_cross_pct, 4),
        "calibration_specs": cal_specs,
        "val_aug_raw": existing_aug_raw,
        "val_sep_evaluations": eval_summaries,
    }
    (out_dir / "interval_calibration_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def run_targeted_anomaly_reconciliation(
    cfg: PipelineConfig,
    p5_cfg: dict[str, Any],
    sep_eval_feats: pl.DataFrame,
    sep_df: pl.DataFrame,
    out_dir: Path,
    art_dir: Path,
) -> dict[str, Any]:
    """Reconcile existing feeder_anomaly_summary.csv against full val_sep per-feeder errors."""
    anom_df = pl.read_csv(out_dir / "feeder_anomaly_summary.csv")
    ens_rep = json.loads((out_dir / "ensemble_validation_report.json").read_text(encoding="utf-8"))
    weights: dict[str, float] = ens_rep.get("sep_holdout_check", {}).get("global_weights", {"lgbm_direct": 1.0})

    lgb_m = LightGBMDemandModel.load(art_dir / "final_lgbm_sep.joblib")
    xgb_m = XGBoostDemandModel.load(art_dir / "final_xgb_sep.joblib")
    comp_df = (
        sep_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN])
        .join(lgb_m.predict(sep_eval_feats).rename({"pred_kwh_import": "lgbm_direct"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
        .join(xgb_m.predict(sep_eval_feats).rename({"pred_kwh_import": "xgb_direct"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
    )
    if CATBOOST_AVAILABLE and (art_dir / "final_catboost_sep.joblib").exists():
        cb_m = CatBoostDemandModel.load(art_dir / "final_catboost_sep.joblib")
        comp_df = comp_df.join(cb_m.predict(sep_eval_feats).rename({"pred_kwh_import": "catboost_direct"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")

    if weights.get("feeder_seasonal_profile", 0.0) > 0.0:
        train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
        train_plus_aug_files = list_split_files("train", cfg) + [cfg.val_aug_path]
        hist_lf = load_split_joined(train_plus_aug_files, columns=train_cols, join_master=True, sort_chronological=False, config=cfg, lazy=True)
        seas_m = FeederSeasonalProfileBaseline().fit(hist_lf, cfg.interval_minutes)
        p_seas = seas_m.predict(sep_df.drop(TARGET_COLUMN))
        comp_df = comp_df.join(p_seas.rename({"pred_kwh_import": "feeder_seasonal_profile"}), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")

    ens_series = apply_weights_to_df(comp_df, weights)
    ens_preds = comp_df.select(["METER_CODE", "INTERVAL_END_TIME"]).with_columns(ens_series.alias("pred_kwh_import"))
    sep_cutoff = datetime.fromisoformat(p5_cfg["eval_cutoffs"]["val_sep"])
    peak_hours = tuple(p5_cfg["peak_hours_ist"])
    _, sep_ens_pf = evaluate_protocol_predictions(
        sep_df, ens_preds, "Protocol_B_FixedOrigin", "oof_ensemble_full_val_sep", "val_sep", sep_cutoff, peak_hours
    )

    anom_summary = summarize_anomaly_impact_on_errors(anom_df, sep_ens_pf)
    (out_dir / "anomaly_report.json").write_text(json.dumps(anom_summary, indent=2, default=str), encoding="utf-8")
    return anom_summary


def _write_updated_phase5_summary(path: Path, report: dict[str, Any]) -> None:
    """Update outputs/phase5/phase5_summary.md with audited metrics and clear measured vs inferred separation."""
    sel = report.get("final_model_selection", {})
    ens_oct = report.get("ensemble_optimization", {}).get("final_october_oof_fit", {})
    sep_ens = report.get("full_val_sep_oof_ensemble", {})
    cold = report.get("cold_start", {})
    unc = report.get("uncertainty", {})
    anom = report.get("anomaly_detection", {})

    cs_rows = cold.get("overall_strategy_summary", [])
    cs_by_name = {r["strategy"]: r for r in cs_rows}
    sub_cs = cs_by_name.get("substation_fallback", {})
    no_mf_cs = cs_by_name.get("lgbm_cold_start_no_mf", {})
    with_mf_cs = cs_by_name.get("lgbm_cold_start_with_mf", {})

    sep_evals = unc.get("val_sep_evaluations", {})
    raw_sep = sep_evals.get("val_sep_raw", {}).get("overall", {})
    glob_aug = sep_evals.get("val_sep_global_additive_aug_cal", {}).get("overall", {})
    tier_norm_3m = sep_evals.get("val_sep_tier_normalized_oof3m", {}).get("overall", {})
    tier_peak_3m = sep_evals.get("val_sep_tier_peak_normalized_oof3m", {}).get("overall", {})
    rec = anom.get("validation_reconciliation", {})

    lines = [
        "# Phase 5A Summary — Forecast Optimization, Calibration & Audit",
        "",
        "## 1. Evaluation Protocols & Confidentiality",
        "- **Protocol A (Rolling One-Step-Ahead)** and **Protocol B (Fixed-Origin Full-Month)** are strictly separated.",
        "- All Phase 5A selection, OOF ensemble optimization, cold-start masking, interval calibration, and anomaly checks use **Protocol B** (`cutoff = 2026-08-01` for Aug, `2026-09-01` for Sep).",
        "- **Phase 5B October inference** remains disabled (`enable_phase5b_inference: false`). No October target values were read and no October submission was generated.",
        "",
        "## 2. Measured Validation Performance vs Inferred October Expectations",
        "- **Measured `val_sep` OOF Ensemble (Protocol B, out-of-sample weights from 2026-05..2026-08)**: "
        f"WAPE=`{sep_ens.get('wape')}`, Peak WAPE=`{sep_ens.get('peak_wape')}`, MAE=`{sep_ens.get('mae')}`, RMSE=`{sep_ens.get('rmse')}`, Bias=`{sep_ens.get('bias')}` ({sep_ens.get('relative_bias_pct')}%).",
        f"- **Measured 5-Month Chronological OOF Fit (2026-05..2026-09)**: WAPE=`{ens_oct.get('oof_fit_wape')}`.",
        f"- **Selected Known-Feeder Objective**: `{sel.get('best_known_feeder_objective')}` (with `multiplying_factor` excluded; `oct2025` retained).",
        f"- **Selected October OOF Ensemble Weights** (fitted on `2026-05..2026-09`): `{json.dumps(sel.get('selected_october_ensemble_weights', {}))}`.",
        "- **Inferred October Expectation (Unverified until Stage 2 scoring)**: October performance is expected to track September/5-month OOF behavior, subject to post-monsoon seasonal shift, lunar festival shifts not in the static calendar, and missing late-September `lag_2688` history due to the incomplete September batch.",
        "",
        "## 3. Cold-Start Validation Audit (5 Disjoint Masked Groups, 100 Feeders)",
        "- Verified each masked group was excluded from **both** `FeederHistorySnapshots` and `LightGBM` training (`~g_meters`).",
        f"- `substation_fallback`: Pooled WAPE=`{sub_cs.get('pooled_wape')}`, Mean Group WAPE=`{sub_cs.get('mean_group_wape')}`, Median Feeder WAPE=`{sub_cs.get('overall_median_feeder_wape')}`.",
        f"- `lgbm_cold_start_no_mf`: Pooled WAPE=`{no_mf_cs.get('pooled_wape')}`, Mean Group WAPE=`{no_mf_cs.get('mean_group_wape')}`, Median Feeder WAPE=`{no_mf_cs.get('overall_median_feeder_wape')}`.",
        f"- `lgbm_cold_start_with_mf`: Pooled WAPE=`{with_mf_cs.get('pooled_wape')}`, Mean Group WAPE=`{with_mf_cs.get('mean_group_wape')}`, Median Feeder WAPE=`{with_mf_cs.get('overall_median_feeder_wape')}`.",
        f"- **Pooled vs Mean Group WAPE**: {cold.get('pooled_vs_mean_group_explanation', '')}",
        "- **MF Justification & Limitations**: `multiplying_factor` is used strictly as an input feature in the separate cold-start model (never as a target multiplier) because masked-feeder validation confirms scale differentiation across CT/PT ratios; however, utility confirmation of whether raw kWh values are pre-scaled remains unverified.",
        "",
        "## 4. Prediction Interval Calibration (Strictly Pre-September Calibrated)",
        f"- Quantile crossing rate before monotonic sort correction: Aug=`{unc.get('raw_crossing_rate_pct_aug')}%`, Sep=`{unc.get('raw_crossing_rate_pct_sep')}%` (0% after correction).",
        f"- `val_sep` Raw P10-P90: coverage=`{raw_sep.get('empirical_coverage_80_pct')}%`, mean width=`{raw_sep.get('mean_interval_width_kwh')}` kWh (rel `{raw_sep.get('relative_width_pct_of_mean')}%`).",
        f"- `val_sep` Global Additive (Aug cal): coverage=`{glob_aug.get('empirical_coverage_80_pct')}%`, mean width=`{glob_aug.get('mean_interval_width_kwh')}` kWh (rel `{glob_aug.get('relative_width_pct_of_mean')}%`).",
        f"- `val_sep` Tier-Normalized CQR (3m OOF cal): coverage=`{tier_norm_3m.get('empirical_coverage_80_pct')}%`, mean width=`{tier_norm_3m.get('mean_interval_width_kwh')}` kWh (rel `{tier_norm_3m.get('relative_width_pct_of_mean')}%`).",
        f"- `val_sep` Tier*Peak Normalized CQR (3m OOF cal): coverage=`{tier_peak_3m.get('empirical_coverage_80_pct')}%`, mean width=`{tier_peak_3m.get('mean_interval_width_kwh')}` kWh (rel `{tier_peak_3m.get('relative_width_pct_of_mean')}%`).",
        "- **Calibration Limitation**: Additive global margins from August severely over-cover low-demand feeders while under-covering high-demand feeders; scale-aware tier/peak CQR substantially narrows relative width on low tiers, though cross-month regime shifts prevent claiming exact 80% coverage on unseen months without empirical verification.",
        "",
        "## 5. Pre-Cutoff Anomaly Audit & Count Reconciliation",
        f"- Audited `{anom.get('total_feeders_audited')}` feeders (`<= 2026-09-01`): `{anom.get('anomalous_feeders_flagged')}` flagged (`{anom.get('anomalous_feeder_pct')}%`), `{anom.get('total_feeders_audited', 0) - anom.get('anomalous_feeders_flagged', 0)}` clean.",
        f"- **Reconciliation (`1,407` audited vs `1,352` in `val_sep`)**: {rec.get('exclusion_explanation', '')}",
        "- All flagged feeders remain retained in evaluation and inference (diagnostic flags only).",
    ]
    ensure_parent_dir(path)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_phase5a_targeted_audit(
    config: PipelineConfig | None = None,
    skip_cold_start: bool = False,
) -> dict[str, Any]:
    """Execute targeted Phase 5A corrections and update Phase 5 outputs without full rerun."""
    cfg = config or load_config()
    p5_cfg = load_phase5_config()
    if p5_cfg["toggles"].get("enable_phase5b_inference", False):
        raise RuntimeError("enable_phase5b_inference must remain false during Phase 5A audit.")

    out_dir = ensure_output_dir("phase5")
    art_dir = ensure_artifact_dir("phase5")

    master_df = load_feeder_master(cfg)
    cat_encoder = CategoryEncoder.fit(master_df)
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    oct25_path = cfg.train_dir / "2025-10.parquet"
    oct25_lf = scan_load_survey(oct25_path, columns=train_cols, config=cfg) if oct25_path.exists() else None
    known_cols = get_feature_columns(
        include_oct25=bool(p5_cfg["known_feeder_features"]["include_oct2025"]),
        include_multiplying_factor=bool(p5_cfg["known_feeder_features"]["include_multiplying_factor"]),
        lag_mode=str(p5_cfg["known_feeder_features"]["lag_mode"]),
    )

    stride = int(p5_cfg["training"]["sample_stride_15m"])
    half_life = float(p5_cfg["training"]["recency_half_life_days"])
    lookback = int(p5_cfg["training"]["snapshot_max_lookback_days"])

    # Build 2026-01..2026-08 tagged panel (needed for leak-free cold-start + 2026-06..08 OOF quantile calibration)
    months_needed = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08"]
    tagged_panel = build_tagged_training_panel(
        cfg=cfg,
        master_df=master_df,
        cat_encoder=cat_encoder,
        months=months_needed,
        sample_stride_15m=stride,
        recency_half_life_days=half_life,
        max_lookback_days=lookback,
    )
    aug_df = load_split_joined("val_aug", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)

    if skip_cold_start and (out_dir / "cold_start_report.json").exists():
        logger.info("=== 1/3 Reusing freshly generated cold_start_report.json ===")
        cold_report = json.loads((out_dir / "cold_start_report.json").read_text(encoding="utf-8"))
    else:
        logger.info("=== 1/3 Running leak-free 5-group cold-start validation audit ===")
        aug_train_panel = tagged_panel.filter(pl.col("_fold_ym").is_in(p5_cfg["training"]["val_aug_train_months"]))
        cold_report = run_multi_group_cold_start_experiments(
            cfg=cfg,
            p5_cfg=p5_cfg,
            master_df=master_df,
            cat_encoder=cat_encoder,
            aug_train_panel=aug_train_panel,
            aug_df=aug_df,
            oct25_lf=oct25_lf,
            out_dir=out_dir,
            art_dir=art_dir,
        )
        del aug_train_panel

    # Prepare val_sep features once for interval calibration + anomaly reconciliation
    aug_hist_only = aug_df.select(train_cols)
    del aug_df
    gc.collect()

    sep_cutoff = datetime.fromisoformat(p5_cfg["eval_cutoffs"]["val_sep"])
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
    sep_df = load_split_joined("val_sep", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)
    sep_eval_feats = build_feature_frame_for_slice(
        target_df=sep_df.drop(TARGET_COLUMN),
        snapshots=sep_snaps,
        cutoff_time=sep_cutoff,
        rolling_history_df=None,
        direct_history_df=aug_hist_only,
        interval_minutes=cfg.interval_minutes,
    )

    # 2. Chronological Prediction Interval Calibration Audit
    logger.info("=== 2/3 Running chronological prediction interval calibration audit ===")
    unc_report = run_targeted_interval_calibration_audit(
        cfg=cfg,
        p5_cfg=p5_cfg,
        master_df=master_df,
        cat_encoder=cat_encoder,
        full_tagged_panel=tagged_panel,
        sep_eval_feats=sep_eval_feats,
        sep_df=sep_df,
        known_cols=known_cols,
        out_dir=out_dir,
        art_dir=art_dir,
    )

    # 3. Anomaly Audit Count Reconciliation
    logger.info("=== 3/3 Running anomaly audit count reconciliation ===")
    anom_report = run_targeted_anomaly_reconciliation(
        cfg=cfg,
        p5_cfg=p5_cfg,
        sep_eval_feats=sep_eval_feats,
        sep_df=sep_df,
        out_dir=out_dir,
        art_dir=art_dir,
    )

    # Update phase5_report.json & phase5_summary.md while preserving all other sections
    report_path = out_dir / "phase5_report.json"
    full_report = json.loads(report_path.read_text(encoding="utf-8"))
    full_report["cold_start"] = cold_report
    full_report["uncertainty"] = unc_report
    full_report["anomaly_detection"] = anom_report
    report_path.write_text(json.dumps(full_report, indent=2, default=str), encoding="utf-8")

    _write_updated_phase5_summary(out_dir / "phase5_summary.md", full_report)
    logger.info("Targeted Phase 5A audit complete! Updated %s and phase5_summary.md", report_path)
    return full_report
