"""Feature deep-dive: availability audit, leakage review, correlation, and quality diagnostics."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from src.data.loader import TARGET_COLUMN, load_split_joined
from src.features.pipeline import WITHHELD_TEST_MEASUREMENT_COLUMNS, build_features
from src.features.profiles import HierarchicalProfiles
from src.utils.config import PipelineConfig


def build_feature_catalog() -> list[dict[str, Any]]:
    """
    Document every proposed feature: calculation, test-time availability,
    cold-start coverage, missing-history handling, and leakage assessment.
    """
    return [
        {
            "feature_group": "Calendar & Cyclical",
            "features": ["hour", "minute", "slot_15m", "day_of_week", "is_weekend", "month", "quarter", "day_of_year", "season_code", "slot_sin", "slot_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"],
            "calculation": "Derived from interval_start_time = INTERVAL_END_TIME - 15 minutes.",
            "available_at_test_time": True,
            "available_for_cold_start": True,
            "missing_history_handling": "Always non-null; no historical dependency.",
            "leakage_risk": "None (deterministic timestamp function).",
        },
        {
            "feature_group": "Exact Short/Medium Lags",
            "features": ["lag_1 (15m)", "lag_4 (1h)", "lag_96 (24h)", "lag_672 (7d)"],
            "calculation": "Exact join on (METER_CODE, INTERVAL_END_TIME - k*15m) from known history <= cutoff.",
            "available_at_test_time": "Rolling / Recursive only (not directly observed past Oct 1/7 in fixed-origin full-month test).",
            "available_for_cold_start": False,
            "missing_history_handling": "Preserved as null (never filled with 0); tree models handle NaN natively or recursive forecasts fill step-by-step.",
            "leakage_risk": "Low if strictly bounded by cutoff_time; must use predicted values recursively for multi-step Oct horizon.",
        },
        {
            "feature_group": "28-Day Exact Lag",
            "features": ["lag_2688 (28d)"],
            "calculation": "Exact join on (METER_CODE, INTERVAL_END_TIME - 28 days) from September 2026 history.",
            "available_at_test_time": "Directly observed for Oct 1-28 (except Sep batch dropouts); Oct 29-31 require recursive/profile fallback.",
            "available_for_cold_start": False,
            "missing_history_handling": "Preserved as null when September batch is missing; ~95% coverage on active Sep feeders, 0% on missing Sep batch.",
            "leakage_risk": "None for Oct 1-28 (strictly pre-Oct 1 history).",
        },
        {
            "feature_group": "Recent Trailing Feeder Stats",
            "features": ["recent_7d_mean", "recent_28d_mean", "recent_60d_mean", "recent_28d_std", "recent_28d_p95"],
            "calculation": "Per-feeder summary computed over trailing 7d / 28d / 60d window strictly before forecast origin (Aug-Sep 2026 for Oct test).",
            "available_at_test_time": True,
            "available_for_cold_start": "No direct feeder stats; falls back to substation/division recent stats.",
            "missing_history_handling": "Coalesce recent_28d -> recent_60d -> full_train -> substation recent_60d.",
            "leakage_risk": "None when fitted strictly <= cutoff_time.",
        },
        {
            "feature_group": "Historical TOD x DOW & Hierarchical Profiles",
            "features": ["prof_feeder_slot_dow_mean", "prof_feeder_slot_mean", "prof_substation_slot_dow_mean", "prof_division_slot_dow_mean", "prof_circle_slot_mean", "hierarchical_profile_kwh", "is_cold_start_feeder"],
            "calculation": "Mean Int-kWh-I grouped by feeder/substation/division/circle x slot_15m x day_of_week strictly <= cutoff_time.",
            "available_at_test_time": True,
            "available_for_cold_start": True,
            "missing_history_handling": "Coalesce hierarchy from feeder down to substation -> division -> circle -> global slot.",
            "leakage_risk": "None when fitted strictly on pre-cutoff training fold.",
        },
        {
            "feature_group": "Prior-Year Same-Month Profile (Oct 2025)",
            "features": ["oct2025_feeder_slot_mean", "oct2025_feeder_mean", "oct2025_substation_slot_mean"],
            "calculation": "Feeder/substation profile computed exclusively from 2025-10.parquet (same post-monsoon month 1 year prior).",
            "available_at_test_time": True,
            "available_for_cold_start": "Via substation/division fallback.",
            "missing_history_handling": "Coalesce oct2025_feeder_slot_mean -> recent_60d_slot_mean -> substation.",
            "leakage_risk": "None for Aug/Sep/Oct 2026 (strictly historical 2025 data).",
        },
        {
            "feature_group": "Static Asset Metadata",
            "features": ["circle", "division", "substation", "multiplying_factor"],
            "calculation": "Joined 1:1 from reference/feeder_master.parquet via METER_CODE (100% coverage).",
            "available_at_test_time": True,
            "available_for_cold_start": True,
            "missing_history_handling": "Zero nulls across all 1,477 master rows.",
            "leakage_risk": "None (static metadata; multiplying_factor NEVER used to rescale Int-kWh-I).",
        },
        {
            "feature_group": "Contemporaneous Meter Readings (EXCLUDED)",
            "features": sorted(WITHHELD_TEST_MEASUREMENT_COLUMNS - {"Int-kWh-I"}),
            "calculation": "Withheld entirely in test/2026-10.parquet.",
            "available_at_test_time": False,
            "available_for_cold_start": False,
            "missing_history_handling": "N/A - forbidden at target timestamp.",
            "leakage_risk": "SEVERE if used contemporaneously; strictly excluded from inference features.",
        },
    ]


def run_feature_quality_diagnostics(cfg: PipelineConfig) -> dict[str, Any]:
    """
    Evaluate null rates, cardinality, near-constant checks, and target/pairwise correlations
    on a deterministic sample of val_aug (using strictly pre-Aug history + Aug rolling lags).
    """
    train_cols = ["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]
    train_lf = load_split_joined("train", columns=train_cols, join_master=True, sort_chronological=False, config=cfg, lazy=True)
    profiles = HierarchicalProfiles.fit(train_lf, interval_minutes=cfg.interval_minutes)

    # Compute Oct 2025 profile & recent 60-day (Jun-Jul 2026) profile from train
    oct25_lf = load_split_joined(cfg.train_dir / "2025-10.parquet", columns=train_cols, join_master=True, sort_chronological=False, config=cfg, lazy=True)
    oct25_profiles = HierarchicalProfiles.fit(oct25_lf, interval_minutes=cfg.interval_minutes)

    recent_60d_lf = load_split_joined(
        [cfg.train_dir / "2026-06.parquet", cfg.train_dir / "2026-07.parquet"],
        columns=train_cols,
        join_master=True,
        sort_chronological=False,
        config=cfg,
        lazy=True,
    )
    recent_profiles = HierarchicalProfiles.fit(recent_60d_lf, interval_minutes=cfg.interval_minutes)

    july_hist = load_split_joined(cfg.train_dir / "2026-07.parquet", columns=train_cols, join_master=False, sort_chronological=False, config=cfg, lazy=False)
    aug_df = load_split_joined("val_aug", columns=train_cols, join_master=True, sort_chronological=True, config=cfg, lazy=False)

    # Sample every 16th row chronologically (~230k rows covering all 1,282 Aug feeders) for correlation diagnostics
    aug_sample = aug_df.gather_every(16)
    aug_hist = pl.concat([july_hist, aug_df.select(train_cols)], how="vertical")

    feats = build_features(
        target_df=aug_sample.drop(TARGET_COLUMN),
        history_df=aug_hist,
        profiles=profiles,
        lag_steps=cfg.lag_steps_15m,
        include_rolling_on_history=False,
    )

    # Add Oct 2025 & recent 60d feeder slot means for correlation inspection
    feats = feats.join(
        oct25_profiles.feeder_slot.rename({"prof_feeder_slot_mean": "oct25_feeder_slot_mean"}),
        on=["METER_CODE", "slot_15m"],
        how="left",
    ).join(
        recent_profiles.feeder_slot.rename({"prof_feeder_slot_mean": "recent_60d_feeder_slot_mean"}),
        on=["METER_CODE", "slot_15m"],
        how="left",
    )
    joined = feats.join(aug_sample.select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN]), on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")

    numeric_cols = [
        c
        for c, dt in joined.schema.items()
        if dt.is_numeric() and c not in {TARGET_COLUMN}
    ]
    cat_cols = ["circle", "division", "substation", "METER_CODE"]

    quality_rows: list[dict[str, Any]] = []
    target_series = joined[TARGET_COLUMN].cast(pl.Float64)

    for col in numeric_cols:
        s = joined[col].cast(pl.Float64)
        null_pct = round(float(s.null_count() * 100.0 / joined.height), 2)
        non_null = s.drop_nulls()
        n_unique = int(non_null.n_unique())
        std_val = float(non_null.std() or 0.0) if non_null.len() > 1 else 0.0
        # Top-value concentration check for near-constant features
        top_freq_pct = round(float(non_null.value_counts(sort=True)["count"][0] * 100.0 / max(non_null.len(), 1)), 2) if non_null.len() > 0 else 100.0

        corr_val = None
        if std_val > 0 and non_null.len() > 10:
            pair = joined.select([col, TARGET_COLUMN]).drop_nulls()
            if pair.height > 10:
                corr_val = round(float(pair.select(pl.corr(col, TARGET_COLUMN)).item()), 4)

        quality_rows.append(
            {
                "feature": col,
                "null_pct": null_pct,
                "cardinality": n_unique,
                "std": round(std_val, 4),
                "top_value_pct": top_freq_pct,
                "near_constant": bool(std_val == 0.0 or top_freq_pct >= 99.0),
                "pearson_corr_with_target": corr_val,
            }
        )

    cardinality_categorical = {c: int(joined[c].n_unique()) for c in cat_cols if c in joined.columns}

    # Check highly correlated numeric feature pairs (|r| >= 0.95)
    corr_candidates = [r["feature"] for r in quality_rows if not r["near_constant"] and r["null_pct"] < 50.0]
    high_corr_pairs: list[dict[str, Any]] = []
    mat_df = joined.select(corr_candidates).drop_nulls()
    if mat_df.height > 100 and len(corr_candidates) > 1:
        arr = mat_df.to_numpy().astype(np.float64)
        stds = np.std(arr, axis=0)
        keep_idx = [i for i, sd in enumerate(stds) if sd > 1e-12]
        if len(keep_idx) > 1:
            corr_mat = np.corrcoef(arr[:, keep_idx], rowvar=False)
            kept_names = [corr_candidates[i] for i in keep_idx]
            for i in range(len(kept_names)):
                for j in range(i + 1, len(kept_names)):
                    r_val = float(corr_mat[i, j])
                    if abs(r_val) >= 0.95:
                        high_corr_pairs.append(
                            {"feature_a": kept_names[i], "feature_b": kept_names[j], "pearson_r": round(r_val, 4)}
                        )

    return {
        "sample_rows": joined.height,
        "categorical_cardinality": cardinality_categorical,
        "numeric_feature_quality": sorted(quality_rows, key=lambda x: abs(x["pearson_corr_with_target"] or 0.0), reverse=True),
        "highly_correlated_pairs_ge_0_95": high_corr_pairs,
        "feature_catalog": build_feature_catalog(),
    }
