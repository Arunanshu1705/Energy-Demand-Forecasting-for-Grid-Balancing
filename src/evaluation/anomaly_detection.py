"""Pre-cutoff feeder anomaly detection (strictly read-only diagnostic flags)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Sequence

import polars as pl

from src.data.loader import TARGET_COLUMN
from src.evaluation.protocols import DEFAULT_PEAK_HOURS_IST

ANOMALY_FLAG_DEFINITIONS: dict[str, dict[str, Any]] = {
    "flag_high_missing_28d": {
        "threshold": "missing_pct_28d > 25.0%",
        "definition": "More than 25% of the expected 2,688 15-minute intervals are absent in the 28 days strictly before cutoff_time.",
    },
    "flag_prolonged_zero_streak": {
        "threshold": "max_zero_streak_28d >= 16 intervals (4 hours)",
        "definition": "At least 16 consecutive observed intervals with Int-kWh-I == 0.0 within the trailing 28 days <= cutoff_time.",
    },
    "flag_sudden_level_shift": {
        "threshold": "level_shift_ratio_7d_vs_28d >= 0.50",
        "definition": "|mean_7d_kwh - mean_28d_kwh| / max(mean_28d_kwh, 0.05) >= 0.50 strictly before cutoff_time.",
    },
    "flag_abnormal_spikes_28d": {
        "threshold": "spike_rate_28d_pct >= 1.0%",
        "definition": "At least 1.0% of trailing 28d observations exceed hist_mean_kwh + 5.0 * hist_std_kwh (with hist_std_kwh > 0).",
    },
    "flag_unusual_peak_ratio": {
        "threshold": "peak_ratio_shift >= 0.35",
        "definition": "|(peak_mean_28d / max(offpeak_mean_28d, 0.05)) - (hist_peak_mean / max(hist_offpeak_mean, 0.05))| >= 0.35.",
    },
}


def detect_feeder_anomalies_pre_cutoff(
    history: pl.DataFrame | pl.LazyFrame,
    cutoff_time: datetime,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    interval_minutes: int = 15,
    target_col: str = TARGET_COLUMN,
) -> pl.DataFrame:
    """
    Identify suspicious feeder patterns using ONLY historical observations <= cutoff_time.

    Flags:
      - high_missing_28d: missing > 25% of expected 2,688 intervals in trailing 28 days
      - prolonged_zero_streak: >= 16 consecutive zero intervals (4 hours) in trailing 28 days
      - sudden_level_shift: |recent_7d_mean - recent_28d_mean| / max(recent_28d_mean, 0.05) >= 0.50
      - abnormal_spike_28d: spike rate (> hist_mean + 5*hist_std) >= 1.0% in trailing 28 days
      - unusual_peak_ratio_shift: |recent_28d_peak_ratio - hist_peak_ratio| >= 0.35
    """
    lf = history.lazy() if isinstance(history, pl.DataFrame) else history
    t_7d = cutoff_time - timedelta(days=7)
    t_28d = cutoff_time - timedelta(days=28)
    expected_28d_intervals = 28 * (24 * 60 // interval_minutes)

    base = (
        lf.select(["METER_CODE", "INTERVAL_END_TIME", target_col])
        .filter((pl.col("INTERVAL_END_TIME") <= cutoff_time) & pl.col(target_col).is_not_null())
        .with_columns(
            (pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)).dt.hour().is_in(list(peak_hours)).alias("_is_peak")
        )
    )

    hist_stats = base.group_by("METER_CODE").agg(
        pl.len().alias("hist_obs_count"),
        pl.col(target_col).mean().alias("hist_mean_kwh"),
        pl.col(target_col).std().fill_null(0.0).alias("hist_std_kwh"),
        pl.col(target_col).filter(pl.col("_is_peak")).mean().alias("hist_peak_mean"),
        pl.col(target_col).filter(~pl.col("_is_peak")).mean().alias("hist_offpeak_mean"),
    )

    recent_28 = (
        base.filter(pl.col("INTERVAL_END_TIME") > t_28d)
        .group_by("METER_CODE")
        .agg(
            pl.len().alias("obs_28d"),
            pl.col(target_col).mean().alias("mean_28d_kwh"),
            (pl.col(target_col) == 0).mean().alias("zero_rate_28d"),
            pl.col(target_col).max().alias("max_28d_kwh"),
            pl.col(target_col).filter(pl.col("_is_peak")).mean().alias("peak_mean_28d"),
            pl.col(target_col).filter(~pl.col("_is_peak")).mean().alias("offpeak_mean_28d"),
        )
    )

    recent_7 = (
        base.filter(pl.col("INTERVAL_END_TIME") > t_7d)
        .group_by("METER_CODE")
        .agg(
            pl.len().alias("obs_7d"),
            pl.col(target_col).mean().alias("mean_7d_kwh"),
            (pl.col(target_col) == 0).mean().alias("zero_rate_7d"),
        )
    )

    # Spike counts and zero run lengths on trailing 28d materialized once per feeder
    r28_df = (
        base.filter(pl.col("INTERVAL_END_TIME") > t_28d)
        .join(hist_stats.select(["METER_CODE", "hist_mean_kwh", "hist_std_kwh"]), on="METER_CODE", how="left")
        .sort(["METER_CODE", "INTERVAL_END_TIME"])
        .collect(engine="streaming")
    )

    if r28_df.is_empty():
        return pl.DataFrame(
            schema={
                "METER_CODE": pl.String,
                "anomaly_flag_count": pl.Int8,
                "is_anomalous_feeder": pl.Int8,
            }
        )

    # Compute consecutive zero streaks and spike rate cleanly
    streak_spike = (
        r28_df.with_columns(
            (pl.col(target_col) == 0).cast(pl.Int8).alias("_is_zero"),
            (
                (pl.col("hist_std_kwh") > 0.0)
                & (pl.col(target_col) > (pl.col("hist_mean_kwh") + 5.0 * pl.col("hist_std_kwh")))
            )
            .cast(pl.Int8)
            .alias("_is_spike"),
        )
        .with_columns(
            (pl.col("_is_zero") != pl.col("_is_zero").shift(1).over("METER_CODE"))
            .fill_null(True)
            .cum_sum()
            .over("METER_CODE")
            .alias("_run_id")
        )
    )

    zero_streaks = (
        streak_spike.filter(pl.col("_is_zero") == 1)
        .group_by(["METER_CODE", "_run_id"])
        .agg(pl.len().alias("_run_len"))
        .group_by("METER_CODE")
        .agg(pl.col("_run_len").max().alias("max_zero_streak_28d"))
    )
    spike_rates = streak_spike.group_by("METER_CODE").agg(
        (pl.col("_is_spike").mean() * 100.0).alias("spike_rate_28d_pct")
    )

    summary = (
        hist_stats.collect(engine="streaming")
        .join(recent_28.collect(engine="streaming"), on="METER_CODE", how="left")
        .join(recent_7.collect(engine="streaming"), on="METER_CODE", how="left")
        .join(zero_streaks, on="METER_CODE", how="left")
        .join(spike_rates, on="METER_CODE", how="left")
        .with_columns(
            pl.col("obs_28d").fill_null(0),
            pl.col("obs_7d").fill_null(0),
            pl.col("max_zero_streak_28d").fill_null(0),
            pl.col("spike_rate_28d_pct").fill_null(0.0),
        )
        .with_columns(
            ((1.0 - (pl.col("obs_28d").cast(pl.Float64) / float(expected_28d_intervals))) * 100.0)
            .clip(lower_bound=0.0)
            .alias("missing_pct_28d"),
            (
                (pl.col("mean_7d_kwh") - pl.col("mean_28d_kwh")).abs()
                / pl.col("mean_28d_kwh").clip(lower_bound=0.05)
            )
            .fill_null(0.0)
            .alias("level_shift_ratio_7d_vs_28d"),
            (
                (pl.col("peak_mean_28d") / pl.col("offpeak_mean_28d").clip(lower_bound=0.05))
                - (pl.col("hist_peak_mean") / pl.col("hist_offpeak_mean").clip(lower_bound=0.05))
            )
            .abs()
            .fill_null(0.0)
            .alias("peak_ratio_shift"),
        )
        .with_columns(
            (pl.col("missing_pct_28d") > 25.0).cast(pl.Int8).alias("flag_high_missing_28d"),
            (pl.col("max_zero_streak_28d") >= 16).cast(pl.Int8).alias("flag_prolonged_zero_streak"),
            (pl.col("level_shift_ratio_7d_vs_28d") >= 0.50).cast(pl.Int8).alias("flag_sudden_level_shift"),
            (pl.col("spike_rate_28d_pct") >= 1.0).cast(pl.Int8).alias("flag_abnormal_spikes_28d"),
            (pl.col("peak_ratio_shift") >= 0.35).cast(pl.Int8).alias("flag_unusual_peak_ratio"),
        )
        .with_columns(
            (
                pl.col("flag_high_missing_28d")
                + pl.col("flag_prolonged_zero_streak")
                + pl.col("flag_sudden_level_shift")
                + pl.col("flag_abnormal_spikes_28d")
                + pl.col("flag_unusual_peak_ratio")
            )
            .cast(pl.Int8)
            .alias("anomaly_flag_count")
        )
        .with_columns((pl.col("anomaly_flag_count") >= 1).cast(pl.Int8).alias("is_anomalous_feeder"))
        .sort(["anomaly_flag_count", "missing_pct_28d"], descending=True)
    )
    return summary


def summarize_anomaly_impact_on_errors(
    anomaly_df: pl.DataFrame,
    per_feeder_eval_df: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Summarize flagged feeder counts, flag overlaps, validation reconciliation, and error comparison."""
    n_total = anomaly_df.height
    n_flagged = int(anomaly_df.filter(pl.col("is_anomalous_feeder") == 1).height)
    n_clean = n_total - n_flagged
    flag_cols = list(ANOMALY_FLAG_DEFINITIONS.keys())
    flag_counts = {col: int(anomaly_df[col].sum()) for col in flag_cols if col in anomaly_df.columns}

    # Distribution of number of flags per feeder (0..5)
    flag_count_dist = [
        {"anomaly_flag_count": int(r["anomaly_flag_count"]), "n_feeders": int(r["len"])}
        for r in anomaly_df.group_by("anomaly_flag_count").len().sort("anomaly_flag_count").to_dicts()
    ]

    # Mutually exclusive breakdown summing to n_total
    c_clean = int(anomaly_df.filter(pl.col("anomaly_flag_count") == 0).height)
    c_zero_only = int(anomaly_df.filter((pl.col("anomaly_flag_count") == 1) & (pl.col("flag_prolonged_zero_streak") == 1)).height)
    c_miss_only = int(anomaly_df.filter((pl.col("anomaly_flag_count") == 1) & (pl.col("flag_high_missing_28d") == 1)).height)
    c_other_single = int(
        anomaly_df.filter(
            (pl.col("anomaly_flag_count") == 1)
            & (pl.col("flag_prolonged_zero_streak") == 0)
            & (pl.col("flag_high_missing_28d") == 0)
        ).height
    )
    c_zero_and_miss_only = int(
        anomaly_df.filter(
            (pl.col("anomaly_flag_count") == 2)
            & (pl.col("flag_prolonged_zero_streak") == 1)
            & (pl.col("flag_high_missing_28d") == 1)
        ).height
    )
    c_multi_other = n_total - (c_clean + c_zero_only + c_miss_only + c_other_single + c_zero_and_miss_only)
    mutually_exclusive = {
        "clean_0_flags": c_clean,
        "prolonged_zero_streak_only": c_zero_only,
        "high_missing_28d_only": c_miss_only,
        "other_single_flag_only": c_other_single,
        "prolonged_zero_and_high_missing_only": c_zero_and_miss_only,
        "other_multi_flag_combinations": c_multi_other,
        "total_check": c_clean + c_zero_only + c_miss_only + c_other_single + c_zero_and_miss_only + c_multi_other,
    }

    # Pairwise overlapping counts
    overlap_counts: dict[str, dict[str, int]] = {}
    for f1 in flag_cols:
        if f1 not in anomaly_df.columns:
            continue
        overlap_counts[f1] = {}
        for f2 in flag_cols:
            if f2 not in anomaly_df.columns:
                continue
            overlap_counts[f1][f2] = int(anomaly_df.filter((pl.col(f1) == 1) & (pl.col(f2) == 1)).height)

    # Representative examples per flag (masked METER_CODE + pre-cutoff summary metrics only)
    examples: dict[str, list[dict[str, Any]]] = {}
    summary_cols = [
        "METER_CODE",
        "hist_obs_count",
        "obs_28d",
        "missing_pct_28d",
        "max_zero_streak_28d",
        "level_shift_ratio_7d_vs_28d",
        "spike_rate_28d_pct",
        "peak_ratio_shift",
        "anomaly_flag_count",
    ]
    avail_ex_cols = [c for c in summary_cols if c in anomaly_df.columns]
    for fcol in flag_cols:
        if fcol not in anomaly_df.columns:
            continue
        top_ex = anomaly_df.filter(pl.col(fcol) == 1).head(2).select(avail_ex_cols)
        examples[fcol] = [
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
            for r in top_ex.to_dicts()
        ]

    reconciliation: dict[str, Any] = {}
    error_comparison: list[dict[str, Any]] = []
    if per_feeder_eval_df is not None and not per_feeder_eval_df.is_empty():
        val_meters = set(per_feeder_eval_df["METER_CODE"].to_list())
        anom_meters = set(anomaly_df["METER_CODE"].to_list())
        excluded_from_val = anomaly_df.filter(~pl.col("METER_CODE").is_in(list(val_meters)))
        n_excl = excluded_from_val.height
        n_excl_flagged = int(excluded_from_val.filter(pl.col("is_anomalous_feeder") == 1).height)
        n_excl_missing = int(excluded_from_val.filter(pl.col("flag_high_missing_28d") == 1).height)
        n_val_no_hist = len(val_meters - anom_meters)
        n_both = len(val_meters & anom_meters)

        reconciliation = {
            "total_feeders_audited_pre_cutoff": n_total,
            "audited_clean": n_clean,
            "audited_flagged": n_flagged,
            "total_feeders_in_validation_split": len(val_meters),
            "audited_and_in_validation": n_both,
            "audited_but_absent_from_validation": n_excl,
            "absent_from_validation_flagged": n_excl_flagged,
            "absent_from_validation_clean": n_excl - n_excl_flagged,
            "absent_from_validation_with_high_missing_28d": n_excl_missing,
            "in_validation_without_pre_cutoff_history": n_val_no_hist,
            "net_difference_audited_minus_validation": n_total - len(val_meters),
            "exclusion_explanation": (
                f"Of {n_total} feeders observed <= cutoff, {n_excl} had zero observations in the incomplete "
                f"September validation split ({n_excl_flagged} already flagged pre-cutoff, including {n_excl_missing} "
                f"with >25% missingness in August). Conversely, {n_val_no_hist} validation feeders appeared for the "
                f"first time in September with zero pre-September history, yielding net {n_total} - {n_excl} + {n_val_no_hist} = {len(val_meters)}."
            ),
        }

        # Label validation feeders cleanly: 0=clean audited, 1=flagged audited, -1=no pre-cutoff history
        joined = per_feeder_eval_df.join(
            anomaly_df.select(["METER_CODE", "is_anomalous_feeder", "anomaly_flag_count"]),
            on="METER_CODE",
            how="left",
        ).with_columns(
            pl.col("is_anomalous_feeder").fill_null(-1).alias("audit_status_code"),
            pl.when(pl.col("is_anomalous_feeder").is_null())
            .then(pl.lit("no_pre_cutoff_history"))
            .when(pl.col("is_anomalous_feeder") == 1)
            .then(pl.lit("flagged_audited"))
            .otherwise(pl.lit("clean_audited"))
            .alias("audit_status"),
        )
        grp = (
            joined.group_by(["audit_status_code", "audit_status"])
            .agg(
                pl.len().alias("n_feeders"),
                pl.col("wape").median().alias("median_feeder_wape"),
                pl.col("wape").quantile(0.90).alias("p90_feeder_wape"),
                pl.col("actual_sum_kwh").sum().alias("actual_sum_kwh"),
                pl.col("pred_sum_kwh").sum().alias("pred_sum_kwh"),
            )
            .sort("audit_status_code")
        )
        error_comparison = [
            {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}
            for r in grp.to_dicts()
        ]

    return {
        "total_feeders_audited": n_total,
        "anomalous_feeders_flagged": n_flagged,
        "anomalous_feeder_pct": round(n_flagged * 100.0 / max(n_total, 1), 2),
        "flag_definitions": ANOMALY_FLAG_DEFINITIONS,
        "flag_breakdown": flag_counts,
        "flag_count_distribution": flag_count_dist,
        "mutually_exclusive_flag_groups": mutually_exclusive,
        "pairwise_overlap_counts": overlap_counts,
        "validation_reconciliation": reconciliation,
        "validation_error_comparison_flagged_vs_clean": error_comparison,
        "representative_flagged_examples": examples,
        "policy_note": "Anomaly flags are diagnostic only; no flagged feeders are deleted, suppressed, or altered.",
    }
