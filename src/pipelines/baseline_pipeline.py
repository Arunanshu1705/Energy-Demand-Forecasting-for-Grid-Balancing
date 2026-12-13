"""Phase 2 data validation and baseline forecasting workflow."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.data.loader import (
    TARGET_COLUMN,
    identify_cold_start_feeders,
    load_feeder_master,
    load_split_joined,
)
from src.data.validator import (
    validate_feeder_master,
    validate_load_survey_split,
    validate_prediction_schema,
)
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.splits import summarize_september_completeness, verify_chronological_split
from src.features.profiles import HierarchicalProfiles
from src.models.baselines import (
    FeederSeasonalProfileBaseline,
    HistoricalTodDowBaseline,
    Previous28DayBaseline,
    PreviousWeekBaseline,
)
from src.utils.config import PipelineConfig, load_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_dir, ensure_parent_dir

logger = get_logger(__name__)


def run_data_validation_suite(config: PipelineConfig | None = None) -> dict[str, Any]:
    """Run Phase 2 schema, key, chronological, and cold-start validation across all splits."""
    cfg = config or load_config()
    logger.info("Validating feeder_master...")
    master_df = load_feeder_master(cfg)
    master_rep = validate_feeder_master(master_df)

    logger.info("Validating train split...")
    train_rep = validate_load_survey_split("train", is_test=False, config=cfg)

    logger.info("Validating val_aug (2026-08)...")
    aug_rep = validate_load_survey_split("val_aug", is_test=False, config=cfg)

    logger.info("Validating val_sep (2026-09)...")
    sep_rep = validate_load_survey_split("val_sep", is_test=False, config=cfg)

    logger.info("Validating test (2026-10)...")
    test_rep = validate_load_survey_split(
        "test",
        is_test=True,
        expected_rows=cfg.expected_test_rows,
        config=cfg,
    )

    logger.info("Checking cold-start meters and September completeness...")
    cold_start = identify_cold_start_feeders(cfg)
    sep_completeness = summarize_september_completeness(cfg)

    train_max = datetime.fromisoformat(train_rep.checks["max_ts"])
    aug_min = datetime.fromisoformat(aug_rep.checks["min_ts"])
    sep_min = datetime.fromisoformat(sep_rep.checks["min_ts"])
    test_min = datetime.fromisoformat(test_rep.checks["min_ts"])

    chrono_aug = verify_chronological_split(pl.Series([train_max]), pl.Series([aug_min]))
    chrono_sep = verify_chronological_split(pl.Series([train_max]), pl.Series([sep_min]))
    chrono_test = verify_chronological_split(
        pl.Series([datetime.fromisoformat(sep_rep.checks["max_ts"])]),
        pl.Series([test_min]),
    )

    return {
        "reports": {
            "feeder_master": asdict(master_rep),
            "train": asdict(train_rep),
            "val_aug": asdict(aug_rep),
            "val_sep": asdict(sep_rep),
            "test": asdict(test_rep),
        },
        "cold_start": asdict(cold_start),
        "september_completeness": sep_completeness,
        "chronological_checks": {
            "train_before_val_aug": asdict(chrono_aug),
            "train_before_val_sep": asdict(chrono_sep),
            "val_before_test": asdict(chrono_test),
        },
    }


def _evaluate_model_on_slice(
    model: Any,
    eval_df: pl.DataFrame,
    history_df: pl.DataFrame | None,
    split_label: str,
    cutoff_time: datetime | None,
    outputs_dir: Path,
) -> dict[str, Any]:
    """Run predictions, verify prediction schema, compute metrics, and save per-feeder summary."""
    preds = model.predict(eval_df.drop(TARGET_COLUMN), history_df=history_df, cutoff_time=cutoff_time)
    schema_report = validate_prediction_schema(preds, eval_df.select(["METER_CODE", "INTERVAL_END_TIME"]))
    if not schema_report.passed:
        raise RuntimeError(f"Prediction schema failed for {model.name} on {split_label}: {schema_report.errors}")

    joined = eval_df.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]).join(
        preds,
        on=["METER_CODE", "INTERVAL_END_TIME"],
        how="inner",
    )
    agg, per_feeder = evaluate_predictions(joined)
    output_path = outputs_dir / f"{model.name}_{split_label}_per_feeder.parquet"
    ensure_parent_dir(output_path)
    per_feeder.write_parquet(output_path)

    result = agg.to_dict()
    result["model"] = model.name
    result["split"] = split_label
    if hasattr(model, "last_exact_lag_coverage_pct"):
        result["exact_lag_coverage_pct"] = model.last_exact_lag_coverage_pct
    return result


def run_phase2_baselines(config: PipelineConfig | None = None) -> dict[str, Any]:
    """
    Execute Phase 2 data validation and evaluate all four baseline models on August and September 2026.

    Training profiles are fitted strictly on train/ (Oct 2025 - Jul 2026).
    August and September 2026 are evaluated separately.
    """
    cfg = config or load_config()
    out_dir = cfg.outputs_dir / "phase2"
    ensure_dir(out_dir)

    validation_summary = run_data_validation_suite(cfg)

    logger.info("Scanning train history lazily (3 columns + master join) for profile fitting...")
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    train_lf = load_split_joined(
        "train",
        columns=train_cols,
        join_master=True,
        sort_chronological=False,
        config=cfg,
        lazy=True,
    )

    logger.info("Fitting baseline models strictly on training split (<= 2026-08-01 00:00:00)...")
    shared_profiles = HierarchicalProfiles.fit(train_lf, interval_minutes=cfg.interval_minutes)
    prev_week = PreviousWeekBaseline().fit(train_lf, cfg.interval_minutes, profiles=shared_profiles)
    prev_28d = Previous28DayBaseline().fit(train_lf, cfg.interval_minutes, profiles=shared_profiles)
    tod_dow = HistoricalTodDowBaseline().fit(train_lf, cfg.interval_minutes, profiles=shared_profiles)
    seasonal = FeederSeasonalProfileBaseline().fit(train_lf, cfg.interval_minutes, profiles=shared_profiles)

    july_path = cfg.train_dir / "2026-07.parquet"
    july_hist = load_split_joined(july_path, columns=train_cols, join_master=False, sort_chronological=False, config=cfg, lazy=False)

    logger.info("Loading val_aug (2026-08)...")
    aug_df = load_split_joined("val_aug", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)
    aug_lag_history = pl.concat([july_hist, aug_df.select(train_cols)], how="vertical")
    del july_hist

    results: list[dict[str, Any]] = []
    logger.info("Evaluating baselines on val_aug (%s rows)...", f"{aug_df.height:,}")
    for model in [prev_week, prev_28d, tod_dow, seasonal]:
        use_hist = aug_lag_history if isinstance(model, (PreviousWeekBaseline, Previous28DayBaseline)) else None
        metrics = _evaluate_model_on_slice(
            model=model,
            eval_df=aug_df,
            history_df=use_hist,
            split_label="val_aug",
            cutoff_time=None,
            outputs_dir=out_dir,
        )
        results.append(metrics)
        logger.info(
            "[val_aug | %s] WAPE=%.4f | MAE=%.4f | RMSE=%.4f | Bias=%.4f",
            model.name,
            metrics["wape"],
            metrics["mae"],
            metrics["rmse"],
            metrics["bias"],
        )

    del aug_lag_history
    aug_hist_only = aug_df.select(train_cols)
    del aug_df

    logger.info("Loading val_sep (2026-09)...")
    sep_df = load_split_joined("val_sep", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)
    sep_lag_history = pl.concat([aug_hist_only, sep_df.select(train_cols)], how="vertical")
    del aug_hist_only

    logger.info("Evaluating baselines on val_sep (%s rows)...", f"{sep_df.height:,}")
    for model in [prev_week, prev_28d, tod_dow, seasonal]:
        use_hist = sep_lag_history if isinstance(model, (PreviousWeekBaseline, Previous28DayBaseline)) else None
        metrics = _evaluate_model_on_slice(
            model=model,
            eval_df=sep_df,
            history_df=use_hist,
            split_label="val_sep",
            cutoff_time=None,
            outputs_dir=out_dir,
        )
        results.append(metrics)
        logger.info(
            "[val_sep | %s] WAPE=%.4f | MAE=%.4f | RMSE=%.4f | Bias=%.4f",
            model.name,
            metrics["wape"],
            metrics["mae"],
            metrics["rmse"],
            metrics["bias"],
        )

    report = {
        "validation": validation_summary,
        "baseline_results": results,
    }
    report_path = out_dir / "phase2_baseline_report.json"
    ensure_parent_dir(report_path)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("Saved Phase 2 baseline report to %s", report_path)
    return report
