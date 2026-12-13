"""Phase 3 reproducible EDA, distribution-shift, baseline error, and feature diagnostic pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.data.loader import TARGET_COLUMN, load_split_joined
from src.evaluation.baseline_error_analysis import (
    analyze_phase2_per_feeder_errors,
    evaluate_time_period_and_protocol_comparison,
)
from src.evaluation.eda_analysis import (
    analyze_cold_start_feeders,
    compute_distribution_shift,
    compute_hierarchy_and_feeder_profiles,
    compute_overall_and_monthly_distributions,
    compute_temporal_profiles,
)
from src.features.diagnostics import run_feature_quality_diagnostics
from src.utils.config import PipelineConfig, load_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_dir, ensure_parent_dir

logger = get_logger(__name__)

plt.rcParams.update(
    {
        "figure.facecolor": "#0B1220",
        "axes.facecolor": "#111A2E",
        "axes.edgecolor": "#2A3B5F",
        "axes.labelcolor": "#E2E8F0",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "text.color": "#F8FAFC",
        "grid.color": "#1E293B",
        "grid.alpha": 0.7,
        "legend.facecolor": "#0F172A",
        "legend.edgecolor": "#334155",
    }
)


def _save_fig(fig: plt.Figure, out_dir: Path, name: str) -> str:
    path = out_dir / name
    ensure_parent_dir(path)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def generate_phase3_plots(
    out_dir: Path,
    dist_data: dict[str, Any],
    temporal_data: dict[str, pl.DataFrame],
    hierarchy_data: dict[str, pl.DataFrame],
    shift_data: dict[str, Any],
    err_analysis: dict[str, Any],
    feat_diag: dict[str, Any],
    cfg: PipelineConfig,
) -> list[str]:
    """Generate and save Phase 3 diagnostic charts under outputs/phase3/."""
    saved: list[str] = []

    # 1. Target distribution (sampled safely) & Monthly Demand Trend
    aug_sample = (
        load_split_joined("val_aug", columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN], join_master=False, sort_chronological=False, config=cfg, lazy=False)
        .gather_every(10)[TARGET_COLUMN]
        .to_numpy()
    )
    monthly = dist_data["monthly_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    clipped = np.clip(aug_sample, 0.0, 10.0)
    axes[0].hist(clipped, bins=50, color="#14B8A6", alpha=0.85, edgecolor="#0F172A")
    axes[0].set_title("Int-kWh-I Distribution (Val Aug Sample, clipped at 10 kWh)")
    axes[0].set_xlabel("15-min Energy Imported (kWh)")
    axes[0].set_ylabel("Interval Count")
    axes[0].grid(True, axis="y")

    months = monthly["start_month"].to_list()
    mean_kwh = monthly["mean_kwh"].to_list()
    p95_kwh = monthly["p95_kwh"].to_list()
    x = np.arange(len(months))
    axes[1].plot(x, mean_kwh, marker="o", color="#38BDF8", linewidth=2.2, label="Mean kWh")
    axes[1].plot(x, p95_kwh, marker="s", color="#F59E0B", linewidth=1.8, linestyle="--", label="P95 kWh")
    axes[1].axvspan(len(months) - 1.4, len(months) - 0.6, color="#EF4444", alpha=0.18, label="Incomplete Sep Batch")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(months, rotation=45, ha="right")
    axes[1].set_title("Monthly Demand Profile (Oct 2025 - Sep 2026)")
    axes[1].set_ylabel("kWh per 15-min Interval")
    axes[1].legend()
    axes[1].grid(True)
    saved.append(_save_fig(fig, out_dir, "01_kwh_distribution_and_monthly_trend.png"))

    # 2. 15-minute diurnal curve & Weekday vs Weekend hourly profile
    slot_df = temporal_data["slot_15m"]
    hw_df = temporal_data["hourly_weekend"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    slots = slot_df["slot_15m"].to_numpy()
    axes[0].plot(slots / 4.0, slot_df["mean_kwh"].to_numpy(), color="#38BDF8", linewidth=2.2, label="Mean")
    axes[0].plot(slots / 4.0, slot_df["median_kwh"].to_numpy(), color="#10B981", linewidth=2.0, label="Median")
    axes[0].fill_between(slots / 4.0, slot_df["median_kwh"].to_numpy(), slot_df["p95_kwh"].to_numpy(), color="#38BDF8", alpha=0.15, label="Median-P95 Band")
    axes[0].set_title("15-Minute Diurnal Demand Curve (All History)")
    axes[0].set_xlabel("Hour of Day (IST)")
    axes[0].set_ylabel("Int-kWh-I (kWh)")
    axes[0].set_xlim(0, 24)
    axes[0].legend()
    axes[0].grid(True)

    wkday = hw_df.filter(pl.col("is_weekend") == 0)
    wknd = hw_df.filter(pl.col("is_weekend") == 1)
    axes[1].plot(wkday["hour"].to_numpy(), wkday["mean_kwh"].to_numpy(), marker="o", color="#22D3EE", label="Weekday Mean")
    axes[1].plot(wknd["hour"].to_numpy(), wknd["mean_kwh"].to_numpy(), marker="s", color="#A855F7", label="Weekend Mean")
    axes[1].set_title("Hourly Demand: Weekday vs Weekend")
    axes[1].set_xlabel("Hour of Day (IST)")
    axes[1].set_ylabel("Mean Int-kWh-I (kWh)")
    axes[1].legend()
    axes[1].grid(True)
    saved.append(_save_fig(fig, out_dir, "02_diurnal_15min_and_weekday_weekend.png"))

    # 3. Daily Total kWh & Active Meter Coverage
    daily_df = temporal_data["daily"]
    dates = daily_df["interval_date"].to_list()
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(dates, daily_df["total_kwh"].to_numpy() / 1000.0, color="#38BDF8", linewidth=1.2)
    axes[0].set_title("Daily Total Energy Imported (MWh across Monitored Feeders)")
    axes[0].set_ylabel("Total MWh / day")
    axes[0].grid(True)

    axes[1].plot(dates, daily_df["active_feeders"].to_numpy(), color="#10B981", linewidth=1.3)
    axes[1].set_title("Daily Active Feeders Reporting (Highlighting Sep 2026 Batch & Single-Day Dropouts)")
    axes[1].set_ylabel("Active Feeders")
    axes[1].set_xlabel("Date")
    axes[1].grid(True)
    saved.append(_save_fig(fig, out_dir, "03_daily_demand_and_missing_coverage.png"))

    # 4. Circle Total Demand, Top 10 Divisions, Top 10 Feeders, Feeder Mean vs CV
    circle_df = hierarchy_data["circle"]
    top_feeders = hierarchy_data["feeder"].head(10)
    feeder_valid = hierarchy_data["feeder"].filter(pl.col("cv").is_not_null())
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].barh(circle_df["circle"].to_list()[::-1], (circle_df["total_kwh"].to_numpy() / 1e6)[::-1], color="#0EA5E9")
    axes[0].set_title("Total Energy by Circle (GWh)")
    axes[0].set_xlabel("GWh")
    axes[0].grid(True, axis="x")

    axes[1].barh(top_feeders["METER_CODE"].to_list()[::-1], top_feeders["mean_kwh"].to_numpy()[::-1], color="#14B8A6")
    axes[1].set_title("Top 10 Feeders by Mean 15-min Demand")
    axes[1].set_xlabel("Mean kWh / 15-min")
    axes[1].grid(True, axis="x")

    axes[2].scatter(
        feeder_valid["mean_kwh"].to_numpy(),
        np.clip(feeder_valid["cv"].to_numpy(), 0, 8),
        c=feeder_valid["zero_pct"].to_numpy(),
        cmap="plasma",
        s=14,
        alpha=0.7,
    )
    axes[2].set_title("Feeder Mean kWh vs Variability (CV, colored by Zero %)")
    axes[2].set_xlabel("Mean kWh")
    axes[2].set_ylabel("Coefficient of Variation (clipped at 8)")
    axes[2].grid(True)
    saved.append(_save_fig(fig, out_dir, "04_hierarchy_and_feeder_profiles.png"))

    # 5. Distribution Shift Heterogeneity Across Feeders
    regime_df = shift_data["regime_df"]
    jj_aug = (
        regime_df.filter((pl.col("mean_jun_jul") > 0.05) & pl.col("mean_aug26").is_not_null())
        .select(((pl.col("mean_aug26") - pl.col("mean_jun_jul")) / pl.col("mean_jun_jul") * 100.0))
        .to_series()
        .to_numpy()
    )
    oct_aug = (
        regime_df.filter((pl.col("mean_oct25") > 0.05) & pl.col("mean_aug26").is_not_null())
        .select(((pl.col("mean_aug26") - pl.col("mean_oct25")) / pl.col("mean_oct25") * 100.0))
        .to_series()
        .to_numpy()
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(np.clip(jj_aug, -80, 120), bins=45, color="#F59E0B", alpha=0.85, edgecolor="#0F172A")
    axes[0].axvline(0, color="#F8FAFC", linestyle="--", linewidth=1.2)
    axes[0].axvline(float(np.median(jj_aug)), color="#38BDF8", linestyle="-", linewidth=2, label=f"Median: {np.median(jj_aug):.1f}%")
    axes[0].set_title("Feeder-Level % Change: Jun-Jul 2026 -> Aug 2026")
    axes[0].set_xlabel("% Change in Mean Demand (clipped [-80, 120])")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].hist(np.clip(oct_aug, -80, 120), bins=45, color="#A855F7", alpha=0.85, edgecolor="#0F172A")
    axes[1].axvline(0, color="#F8FAFC", linestyle="--", linewidth=1.2)
    axes[1].axvline(float(np.median(oct_aug)), color="#38BDF8", linestyle="-", linewidth=2, label=f"Median: {np.median(oct_aug):.1f}%")
    axes[1].set_title("Feeder-Level % Change: Oct 2025 -> Aug 2026")
    axes[1].set_xlabel("% Change in Mean Demand (clipped [-80, 120])")
    axes[1].legend()
    axes[1].grid(True)
    saved.append(_save_fig(fig, out_dir, "05_distribution_shift_heterogeneity.png"))

    # 6. Hourly Baseline WAPE & Rolling vs Fixed-Origin Protocol Comparison
    hr_df = pl.DataFrame(err_analysis["hourly_wape"])
    proto_df = pl.DataFrame(err_analysis["protocol_comparison_val_aug"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for m, col in [("prev_week_same_interval", "#22D3EE"), ("prev_28d_same_interval", "#F59E0B"), ("hist_tod_dow_avg", "#A855F7"), ("feeder_seasonal_profile", "#10B981")]:
        sub = hr_df.filter((pl.col("split") == "val_aug") & (pl.col("model") == m)).sort("hour")
        if sub.height > 0:
            axes[0].plot(sub["hour"].to_numpy(), sub["wape"].to_numpy(), marker="o", markersize=3.5, label=m, color=col)
    axes[0].set_title("Hourly WAPE Profile on Val Aug 2026 (Protocol A)")
    axes[0].set_xlabel("Hour of Day (IST)")
    axes[0].set_ylabel("WAPE")
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    models_order = ["prev_week_same_interval", "prev_28d_same_interval", "hist_tod_dow_avg", "feeder_seasonal_profile"]
    roll_wapes = [float(proto_df.filter((pl.col("protocol") == "A_rolling_lagged") & (pl.col("model") == m))["wape"][0]) for m in models_order]
    fixed_wapes = [float(proto_df.filter((pl.col("protocol") == "B_fixed_origin_full_month") & (pl.col("model") == m))["wape"][0]) for m in models_order]
    idx = np.arange(len(models_order))
    w = 0.36
    axes[1].bar(idx - w / 2, roll_wapes, width=w, label="Protocol A: Rolling Lagged", color="#38BDF8")
    axes[1].bar(idx + w / 2, fixed_wapes, width=w, label="Protocol B: Fixed-Origin Full Month", color="#F43F5E")
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels(["Prev Week", "Prev 28d", "Hist TODxDOW", "Seasonal Prof"], rotation=20)
    axes[1].set_ylabel("WAPE (Lower is Better)")
    axes[1].set_title("Val Aug 2026: Rolling vs Fixed-Origin Evaluation Protocol")
    axes[1].legend()
    axes[1].grid(True, axis="y")
    saved.append(_save_fig(fig, out_dir, "06_baseline_error_and_protocol_comparison.png"))

    # 7. Feature-Target Pearson Correlations
    fq = [r for r in feat_diag["numeric_feature_quality"] if r["pearson_corr_with_target"] is not None][:15]
    if fq:
        fig, ax = plt.subplots(figsize=(10, 6))
        names = [r["feature"] for r in fq][::-1]
        corrs = [r["pearson_corr_with_target"] for r in fq][::-1]
        colors = ["#14B8A6" if c >= 0 else "#F59E0B" for c in corrs]
        ax.barh(names, corrs, color=colors)
        ax.set_title("Top Candidate Features by Correlation with Int-kWh-I (Val Aug Sample)")
        ax.set_xlabel("Pearson r")
        ax.grid(True, axis="x")
        saved.append(_save_fig(fig, out_dir, "07_feature_target_correlations.png"))

    return saved


def assess_october_festivals_and_protocol(shift_data: dict[str, Any]) -> dict[str, Any]:
    """
    Inspect Oct 2025 daily demand behavior around major October calendar milestones
    and document the forecast protocol clearly from supplied documentation.
    """
    oct25 = shift_data["oct25_daily"]
    mean_total = float(oct25["total_kwh"].mean() or 0.0)
    oct25_days = []
    for row in oct25.iter_rows(named=True):
        pct_diff = ((row["total_kwh"] - mean_total) / mean_total * 100.0) if mean_total else 0.0
        oct25_days.append(
            {
                "date": str(row["interval_date"]),
                "dow": int(row["dow"]),
                "active_feeders": int(row["active_feeders"]),
                "total_kwh": round(float(row["total_kwh"]), 2),
                "mean_kwh": round(float(row["mean_kwh"]), 4),
                "pct_vs_oct25_mean": round(pct_diff, 2),
            }
        )

    top_low_days = sorted(oct25_days, key=lambda r: r["pct_vs_oct25_mean"])[:5]
    top_high_days = sorted(oct25_days, key=lambda r: r["pct_vs_oct25_mean"], reverse=True)[:5]

    return {
        "oct2025_mean_daily_total_kwh": round(mean_total, 2),
        "oct2025_lowest_5_days": top_low_days,
        "oct2025_highest_5_days": top_high_days,
        "external_festival_weather_policy": {
            "local_guides_found": ["data/statement_1/README.md", "data/statement_1/DATA_DICTIONARY.md"],
            "pdf_guides_present": False,
            "fixed_calendar_holiday_verified": "October 2 (Gandhi Jayanti) is a recurring fixed national holiday in India.",
            "lunar_festivals_note": (
                "Lunar Odisha festivals (Durga Puja / Maha Ashtami / Dussehra / Diwali) shift calendar dates between "
                "2025 and 2026; exact 2026 Odisha gazetted holiday dates must be verified from an official notification "
                "before enabling optional holiday flags. External weather/holiday features will remain optional and decoupled."
            ),
        },
        "evaluation_protocol_assessment": {
            "supplied_docs_checked": ["data/statement_1/README.md", "data/statement_1/DATA_DICTIONARY.md"],
            "applicant_and_data_guide_pdfs_present": False,
            "observed_test_structure": (
                "test/2026-10.parquet provides all 3,771,493 keys for 2026-10-01 00:15:00 through "
                "2026-10-31 23:45:00 with all 22 measured variables withheld."
            ),
            "ambiguity_documented": (
                "Because Applicant Guide and Data Guide PDFs are not present in the local repository, whether the "
                "organizer's baseline WAPE (~0.28 for 28-day lag) was computed under rolling multi-day lags or fixed-origin "
                "month-ahead lags cannot be confirmed from local PDFs alone. In practice, full-month October 2026 scoring "
                "must execute under Protocol B (Fixed-Origin / Recursive Multi-Step from cutoff 2026-10-01 00:00:00, using "
                "direct Sep lags where t-28d exists and recursive/profile features beyond). We report Protocol A and Protocol B separately."
            ),
        },
    }


def run_phase3_eda(config: PipelineConfig | None = None) -> dict[str, Any]:
    """Execute full Phase 3 EDA, distribution-shift, baseline error, and feature quality diagnostics."""
    cfg = config or load_config()
    out_dir = cfg.outputs_dir / "phase3"
    ensure_dir(out_dir)

    logger.info("1/6 Computing overall and monthly Int-kWh-I distributions...")
    dist_data = compute_overall_and_monthly_distributions(cfg)

    logger.info("2/6 Computing temporal (15m, hourly, weekday/weekend, daily) profiles...")
    temporal_data = compute_temporal_profiles(cfg)

    logger.info("3/6 Computing hierarchy (circle, division, substation) & feeder profiles...")
    hierarchy_data = compute_hierarchy_and_feeder_profiles(cfg)

    logger.info("4/6 Computing seasonal and concept-drift analysis...")
    shift_data = compute_distribution_shift(cfg)
    cold_start_data = analyze_cold_start_feeders(cfg)

    logger.info("5/6 Running Phase 2 baseline error & Protocol A vs B analysis...")
    phase2_feeder_err = analyze_phase2_per_feeder_errors(cfg)
    protocol_err = evaluate_time_period_and_protocol_comparison(cfg)

    logger.info("6/6 Running candidate feature quality & correlation diagnostics...")
    feat_diag = run_feature_quality_diagnostics(cfg)
    festival_protocol = assess_october_festivals_and_protocol(shift_data)

    # Save tabular CSV/Parquet summaries under outputs/phase3/
    dist_data["monthly_summary"].write_csv(out_dir / "monthly_summary.csv")
    temporal_data["slot_15m"].write_csv(out_dir / "slot_15m_profile.csv")
    temporal_data["hourly_weekend"].write_csv(out_dir / "hourly_weekday_weekend.csv")
    temporal_data["daily"].write_csv(out_dir / "daily_summary.csv")
    hierarchy_data["circle"].write_csv(out_dir / "circle_summary.csv")
    hierarchy_data["division"].write_csv(out_dir / "division_summary.csv")
    hierarchy_data["substation"].write_csv(out_dir / "substation_summary.csv")
    hierarchy_data["feeder"].write_parquet(out_dir / "feeder_profiles.parquet")
    shift_data["regime_df"].write_parquet(out_dir / "feeder_regime_shifts.parquet")
    shift_data["oct25_daily"].write_csv(out_dir / "oct2025_daily.csv")

    logger.info("Generating Phase 3 visualizations...")
    plot_paths = generate_phase3_plots(
        out_dir=out_dir,
        dist_data=dist_data,
        temporal_data=temporal_data,
        hierarchy_data=hierarchy_data,
        shift_data=shift_data,
        err_analysis=protocol_err,
        feat_diag=feat_diag,
        cfg=cfg,
    )

    feeder_df = hierarchy_data["feeder"]
    anomalous_counts = {
        "total_historical_feeders": feeder_df.height,
        "feeders_gt_20pct_zeros": int(feeder_df.filter(pl.col("zero_pct") > 20.0).height),
        "feeders_gt_50pct_zeros": int(feeder_df.filter(pl.col("zero_pct") > 50.0).height),
        "feeders_gt_5pct_nonzero_flatline": int(feeder_df.filter(pl.col("nonzero_flatline_pct") > 5.0).height),
        "feeders_with_gap_events": int(feeder_df.filter(pl.col("gap_events") > 0).height),
        "top_10_feeders_by_mean_kwh": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in feeder_df.sort("mean_kwh", descending=True)
            .head(10)
            .select(["METER_CODE", "circle", "division", "substation", "obs_count", "mean_kwh", "p95_kwh", "max_kwh", "zero_pct"])
            .to_dicts()
        ],
        "bottom_10_active_feeders_by_mean_kwh": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in feeder_df.filter(pl.col("obs_count") >= 1000)
            .sort("mean_kwh")
            .head(10)
            .select(["METER_CODE", "circle", "division", "substation", "obs_count", "mean_kwh", "p95_kwh", "zero_pct"])
            .to_dicts()
        ],
    }

    report = {
        "distributions": dist_data["split_stats"],
        "monthly_summary": [
            {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            for r in dist_data["monthly_summary"].to_dicts()
        ],
        "temporal_highlights": {
            "peak_slot_15m": temporal_data["slot_15m"].sort("mean_kwh", descending=True).head(3).to_dicts(),
            "trough_slot_15m": temporal_data["slot_15m"].sort("mean_kwh").head(3).to_dicts(),
            "day_of_week": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                for r in temporal_data["day_of_week"].to_dicts()
            ],
        },
        "hierarchy_summary": {
            "circles": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                for r in hierarchy_data["circle"].to_dicts()
            ],
            "top_5_divisions": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                for r in hierarchy_data["division"].head(5).to_dicts()
            ],
            "top_5_substations": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                for r in hierarchy_data["substation"].head(5).to_dicts()
            ],
            "feeder_anomalies_and_extremes": anomalous_counts,
        },
        "distribution_shift": shift_data["shift_summary"],
        "cold_start": cold_start_data,
        "baseline_error_analysis": {
            "per_feeder_summary": phase2_feeder_err,
            "time_period_and_protocols": protocol_err,
        },
        "feature_diagnostics": feat_diag,
        "festival_and_protocol_notes": festival_protocol,
        "visualizations": plot_paths,
    }

    report_path = out_dir / "phase3_report.json"
    ensure_parent_dir(report_path)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("Saved Phase 3 EDA report to %s", report_path)
    return report
