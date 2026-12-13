"""Memory-efficient DuckDB & Polars exploratory data analysis and distribution-shift engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb
import polars as pl

from src.data.loader import TARGET_COLUMN, identify_cold_start_feeders
from src.utils.config import PipelineConfig, load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _connect(cfg: PipelineConfig) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={int(cfg.duckdb_threads)};")
    return con


def compute_overall_and_monthly_distributions(cfg: PipelineConfig) -> dict[str, Any]:
    """Compute summary statistics and percentiles of Int-kWh-I across splits and months."""
    train_glob = (cfg.train_dir / "*.parquet").as_posix()
    val_glob = (cfg.val_dir / "*.parquet").as_posix()
    aug_pq = cfg.val_aug_path.as_posix()
    sep_pq = cfg.val_sep_path.as_posix()
    all_hist_globs = f"['{train_glob}', '{val_glob}']"

    con = _connect(cfg)
    try:
        split_stats: dict[str, dict[str, Any]] = {}
        for name, src in [
            ("all_history", all_hist_globs),
            ("train", f"'{train_glob}'"),
            ("val_aug", f"'{aug_pq}'"),
            ("val_sep", f"'{sep_pq}'"),
        ]:
            row = con.sql(
                f"""
                SELECT
                    COUNT(*) AS n_rows,
                    COUNT(DISTINCT METER_CODE) AS n_feeders,
                    AVG("{TARGET_COLUMN}") AS mean_kwh,
                    STDDEV_SAMP("{TARGET_COLUMN}") AS std_kwh,
                    MIN("{TARGET_COLUMN}") AS min_kwh,
                    QUANTILE_CONT("{TARGET_COLUMN}", 0.01) AS p01,
                    QUANTILE_CONT("{TARGET_COLUMN}", 0.05) AS p05,
                    QUANTILE_CONT("{TARGET_COLUMN}", 0.25) AS p25,
                    QUANTILE_CONT("{TARGET_COLUMN}", 0.50) AS p50,
                    QUANTILE_CONT("{TARGET_COLUMN}", 0.75) AS p75,
                    QUANTILE_CONT("{TARGET_COLUMN}", 0.90) AS p90,
                    QUANTILE_CONT("{TARGET_COLUMN}", 0.95) AS p95,
                    QUANTILE_CONT("{TARGET_COLUMN}", 0.99) AS p99,
                    MAX("{TARGET_COLUMN}") AS max_kwh,
                    SUM(CASE WHEN "{TARGET_COLUMN}" = 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS zero_pct,
                    SUM(CASE WHEN "{TARGET_COLUMN}" > 10.0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS gt_10kwh_pct,
                    SUM("{TARGET_COLUMN}") AS total_kwh
                FROM read_parquet({src})
                """
            ).fetchdf().to_dict(orient="records")[0]
            split_stats[name] = {k: (round(float(v), 6) if isinstance(v, float) else int(v)) for k, v in row.items()}

        monthly_df = con.sql(
            f"""
            SELECT
                STRFTIME(INTERVAL_END_TIME - INTERVAL {cfg.interval_minutes} MINUTE, '%Y-%m') AS start_month,
                COUNT(*) AS n_rows,
                COUNT(DISTINCT METER_CODE) AS active_feeders,
                SUM("{TARGET_COLUMN}") AS total_kwh,
                AVG("{TARGET_COLUMN}") AS mean_kwh,
                STDDEV_SAMP("{TARGET_COLUMN}") AS std_kwh,
                QUANTILE_CONT("{TARGET_COLUMN}", 0.50) AS median_kwh,
                QUANTILE_CONT("{TARGET_COLUMN}", 0.95) AS p95_kwh,
                MAX("{TARGET_COLUMN}") AS max_kwh,
                SUM(CASE WHEN "{TARGET_COLUMN}" = 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS zero_pct
            FROM read_parquet({all_hist_globs})
            GROUP BY 1
            ORDER BY 1
            """
        ).pl()
    finally:
        con.close()

    return {
        "split_stats": split_stats,
        "monthly_summary": monthly_df,
    }


def compute_temporal_profiles(cfg: PipelineConfig) -> dict[str, pl.DataFrame]:
    """Compute 15-minute, hourly, weekday/weekend, and daily profiles across Oct 2025 - Sep 2026."""
    train_glob = (cfg.train_dir / "*.parquet").as_posix()
    val_glob = (cfg.val_dir / "*.parquet").as_posix()
    all_hist_globs = f"['{train_glob}', '{val_glob}']"

    con = _connect(cfg)
    try:
        slot_15m_df = con.sql(
            f"""
            WITH base AS (
                SELECT
                    INTERVAL_END_TIME - INTERVAL {cfg.interval_minutes} MINUTE AS start_ts,
                    "{TARGET_COLUMN}" AS kwh
                FROM read_parquet({all_hist_globs})
            )
            SELECT
                CAST(HOUR(start_ts) * 4 + FLOOR(MINUTE(start_ts) / 15) AS INT) AS slot_15m,
                CAST(HOUR(start_ts) AS INT) AS hour,
                COUNT(*) AS n_rows,
                AVG(kwh) AS mean_kwh,
                QUANTILE_CONT(kwh, 0.50) AS median_kwh,
                QUANTILE_CONT(kwh, 0.95) AS p95_kwh,
                SUM(kwh) AS total_kwh
            FROM base
            GROUP BY 1, 2
            ORDER BY 1
            """
        ).pl()

        hourly_weekend_df = con.sql(
            f"""
            WITH base AS (
                SELECT
                    INTERVAL_END_TIME - INTERVAL {cfg.interval_minutes} MINUTE AS start_ts,
                    "{TARGET_COLUMN}" AS kwh
                FROM read_parquet({all_hist_globs})
            )
            SELECT
                CAST(HOUR(start_ts) AS INT) AS hour,
                CASE WHEN ISODOW(start_ts) >= 6 THEN 1 ELSE 0 END AS is_weekend,
                COUNT(*) AS n_rows,
                AVG(kwh) AS mean_kwh,
                QUANTILE_CONT(kwh, 0.50) AS median_kwh,
                QUANTILE_CONT(kwh, 0.95) AS p95_kwh
            FROM base
            GROUP BY 1, 2
            ORDER BY 2, 1
            """
        ).pl()

        dow_df = con.sql(
            f"""
            WITH base AS (
                SELECT
                    INTERVAL_END_TIME - INTERVAL {cfg.interval_minutes} MINUTE AS start_ts,
                    "{TARGET_COLUMN}" AS kwh
                FROM read_parquet({all_hist_globs})
            )
            SELECT
                CAST(ISODOW(start_ts) AS INT) AS day_of_week,
                COUNT(*) AS n_rows,
                AVG(kwh) AS mean_kwh,
                QUANTILE_CONT(kwh, 0.50) AS median_kwh,
                QUANTILE_CONT(kwh, 0.95) AS p95_kwh
            FROM base
            GROUP BY 1
            ORDER BY 1
            """
        ).pl()

        daily_df = con.sql(
            f"""
            WITH base AS (
                SELECT
                    CAST(INTERVAL_END_TIME - INTERVAL {cfg.interval_minutes} MINUTE AS DATE) AS interval_date,
                    METER_CODE,
                    "{TARGET_COLUMN}" AS kwh
                FROM read_parquet({all_hist_globs})
            )
            SELECT
                interval_date,
                COUNT(*) AS row_count,
                COUNT(DISTINCT METER_CODE) AS active_feeders,
                SUM(kwh) AS total_kwh,
                AVG(kwh) AS mean_kwh,
                QUANTILE_CONT(kwh, 0.50) AS median_kwh,
                QUANTILE_CONT(kwh, 0.95) AS p95_kwh,
                SUM(CASE WHEN kwh = 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS zero_pct
            FROM base
            GROUP BY 1
            ORDER BY 1
            """
        ).pl()
    finally:
        con.close()

    return {
        "slot_15m": slot_15m_df,
        "hourly_weekend": hourly_weekend_df,
        "day_of_week": dow_df,
        "daily": daily_df,
    }


def compute_hierarchy_and_feeder_profiles(cfg: PipelineConfig) -> dict[str, pl.DataFrame]:
    """Compute circle, division, substation, and per-feeder behavior including anomalies (zeros/flatlines/spikes)."""
    train_glob = (cfg.train_dir / "*.parquet").as_posix()
    val_glob = (cfg.val_dir / "*.parquet").as_posix()
    master_pq = cfg.reference_file.as_posix()
    all_hist_globs = f"['{train_glob}', '{val_glob}']"

    con = _connect(cfg)
    try:
        circle_df = con.sql(
            f"""
            SELECT
                m.circle,
                COUNT(DISTINCT l.METER_CODE) AS active_feeders,
                COUNT(*) AS n_rows,
                SUM(l."{TARGET_COLUMN}") AS total_kwh,
                AVG(l."{TARGET_COLUMN}") AS mean_kwh,
                QUANTILE_CONT(l."{TARGET_COLUMN}", 0.95) AS p95_kwh
            FROM read_parquet({all_hist_globs}) l
            JOIN read_parquet('{master_pq}') m ON l.METER_CODE = m.METER_CODE
            GROUP BY 1
            ORDER BY total_kwh DESC
            """
        ).pl()

        division_df = con.sql(
            f"""
            SELECT
                m.circle,
                m.division,
                COUNT(DISTINCT l.METER_CODE) AS active_feeders,
                COUNT(*) AS n_rows,
                SUM(l."{TARGET_COLUMN}") AS total_kwh,
                AVG(l."{TARGET_COLUMN}") AS mean_kwh,
                QUANTILE_CONT(l."{TARGET_COLUMN}", 0.95) AS p95_kwh
            FROM read_parquet({all_hist_globs}) l
            JOIN read_parquet('{master_pq}') m ON l.METER_CODE = m.METER_CODE
            GROUP BY 1, 2
            ORDER BY total_kwh DESC
            """
        ).pl()

        substation_df = con.sql(
            f"""
            SELECT
                m.circle,
                m.division,
                m.substation,
                COUNT(DISTINCT l.METER_CODE) AS active_feeders,
                COUNT(*) AS n_rows,
                SUM(l."{TARGET_COLUMN}") AS total_kwh,
                AVG(l."{TARGET_COLUMN}") AS mean_kwh,
                MAX(l."{TARGET_COLUMN}") AS max_kwh
            FROM read_parquet({all_hist_globs}) l
            JOIN read_parquet('{master_pq}') m ON l.METER_CODE = m.METER_CODE
            GROUP BY 1, 2, 3
            ORDER BY total_kwh DESC
            """
        ).pl()

        # Feeder-level summary + consecutive identical readings (flatline) & spikes (> mean + 5*std)
        feeder_df = con.sql(
            f"""
            WITH ordered AS (
                SELECT
                    METER_CODE,
                    INTERVAL_END_TIME,
                    "{TARGET_COLUMN}" AS kwh,
                    LAG("{TARGET_COLUMN}") OVER (PARTITION BY METER_CODE ORDER BY INTERVAL_END_TIME) AS prev_kwh,
                    LAG(INTERVAL_END_TIME) OVER (PARTITION BY METER_CODE ORDER BY INTERVAL_END_TIME) AS prev_ts
                FROM read_parquet({all_hist_globs})
            ),
            feeder_base AS (
                SELECT
                    METER_CODE,
                    COUNT(*) AS obs_count,
                    COUNT(DISTINCT STRFTIME(INTERVAL_END_TIME - INTERVAL 15 MINUTE, '%Y-%m')) AS active_months,
                    MIN(INTERVAL_END_TIME) AS first_ts,
                    MAX(INTERVAL_END_TIME) AS last_ts,
                    SUM(kwh) AS total_kwh,
                    AVG(kwh) AS mean_kwh,
                    STDDEV_SAMP(kwh) AS std_kwh,
                    QUANTILE_CONT(kwh, 0.50) AS median_kwh,
                    QUANTILE_CONT(kwh, 0.95) AS p95_kwh,
                    MAX(kwh) AS max_kwh,
                    SUM(CASE WHEN kwh = 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS zero_pct,
                    SUM(CASE WHEN kwh = prev_kwh AND kwh > 0
                              AND DATEDIFF('minute', prev_ts, INTERVAL_END_TIME) = 15
                             THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS nonzero_flatline_pct,
                    SUM(CASE WHEN DATEDIFF('minute', prev_ts, INTERVAL_END_TIME) > 15
                             THEN 1 ELSE 0 END) AS gap_events
                FROM ordered
                GROUP BY METER_CODE
            ),
            spikes AS (
                SELECT
                    o.METER_CODE,
                    SUM(CASE WHEN fb.std_kwh > 0 AND o.kwh > (fb.mean_kwh + 5.0 * fb.std_kwh)
                             THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS spike_pct
                FROM ordered o
                JOIN feeder_base fb ON o.METER_CODE = fb.METER_CODE
                GROUP BY o.METER_CODE
            )
            SELECT
                m.circle,
                m.division,
                m.substation,
                m.feeder_mask_id,
                fb.*,
                COALESCE(sp.spike_pct, 0.0) AS spike_pct,
                CASE WHEN fb.mean_kwh > 0 THEN fb.std_kwh / fb.mean_kwh ELSE NULL END AS cv
            FROM feeder_base fb
            JOIN read_parquet('{master_pq}') m ON fb.METER_CODE = m.METER_CODE
            LEFT JOIN spikes sp ON fb.METER_CODE = sp.METER_CODE
            ORDER BY fb.total_kwh DESC
            """
        ).pl()
    finally:
        con.close()

    return {
        "circle": circle_df,
        "division": division_df,
        "substation": substation_df,
        "feeder": feeder_df,
    }


def compute_distribution_shift(cfg: PipelineConfig) -> dict[str, Any]:
    """
    Analyze seasonal/concept drift across:
    - Oct 2025 (same calendar month 1 year prior)
    - Winter (Nov 2025 - Feb 2026)
    - Summer (Mar - May 2026)
    - Early Monsoon (Jun - Jul 2026)
    - Validation Aug 2026 & Sep 2026
    """
    train_glob = (cfg.train_dir / "*.parquet").as_posix()
    aug_pq = cfg.val_aug_path.as_posix()
    sep_pq = cfg.val_sep_path.as_posix()
    oct25_pq = (cfg.train_dir / "2025-10.parquet").as_posix()

    con = _connect(cfg)
    try:
        # Per-feeder mean & std across distinct seasonal regimes
        regime_df = con.sql(
            f"""
            WITH all_rows AS (
                SELECT METER_CODE, INTERVAL_END_TIME - INTERVAL 15 MINUTE AS start_ts, "{TARGET_COLUMN}" AS kwh
                FROM read_parquet('{train_glob}')
                UNION ALL
                SELECT METER_CODE, INTERVAL_END_TIME - INTERVAL 15 MINUTE AS start_ts, "{TARGET_COLUMN}" AS kwh
                FROM read_parquet('{aug_pq}')
                UNION ALL
                SELECT METER_CODE, INTERVAL_END_TIME - INTERVAL 15 MINUTE AS start_ts, "{TARGET_COLUMN}" AS kwh
                FROM read_parquet('{sep_pq}')
            ),
            tagged AS (
                SELECT
                    METER_CODE,
                    kwh,
                    CASE
                        WHEN STRFTIME(start_ts, '%Y-%m') = '2025-10' THEN 'oct_2025'
                        WHEN STRFTIME(start_ts, '%Y-%m') IN ('2025-11', '2025-12', '2026-01', '2026-02') THEN 'winter_nov_feb'
                        WHEN STRFTIME(start_ts, '%Y-%m') IN ('2026-03', '2026-04', '2026-05') THEN 'summer_mar_may'
                        WHEN STRFTIME(start_ts, '%Y-%m') IN ('2026-06', '2026-07') THEN 'monsoon_jun_jul'
                        WHEN STRFTIME(start_ts, '%Y-%m') = '2026-08' THEN 'aug_2026'
                        WHEN STRFTIME(start_ts, '%Y-%m') = '2026-09' THEN 'sep_2026'
                        ELSE 'other'
                    END AS regime
                FROM all_rows
            )
            SELECT
                METER_CODE,
                AVG(CASE WHEN regime = 'oct_2025' THEN kwh END) AS mean_oct25,
                AVG(CASE WHEN regime = 'winter_nov_feb' THEN kwh END) AS mean_winter,
                AVG(CASE WHEN regime = 'summer_mar_may' THEN kwh END) AS mean_summer,
                AVG(CASE WHEN regime = 'monsoon_jun_jul' THEN kwh END) AS mean_jun_jul,
                AVG(CASE WHEN regime = 'aug_2026' THEN kwh END) AS mean_aug26,
                AVG(CASE WHEN regime = 'sep_2026' THEN kwh END) AS mean_sep26,
                STDDEV_SAMP(CASE WHEN regime = 'oct_2025' THEN kwh END) AS std_oct25,
                STDDEV_SAMP(CASE WHEN regime = 'monsoon_jun_jul' THEN kwh END) AS std_jun_jul,
                STDDEV_SAMP(CASE WHEN regime = 'aug_2026' THEN kwh END) AS std_aug26,
                STDDEV_SAMP(CASE WHEN regime = 'sep_2026' THEN kwh END) AS std_sep26
            FROM tagged
            GROUP BY METER_CODE
            """
        ).pl()

        # Also inspect Oct 2025 daily totals for festival/holiday pattern checks
        oct25_daily = con.sql(
            f"""
            SELECT
                CAST(INTERVAL_END_TIME - INTERVAL 15 MINUTE AS DATE) AS interval_date,
                CAST(ISODOW(INTERVAL_END_TIME - INTERVAL 15 MINUTE) AS INT) AS dow,
                COUNT(*) AS rows,
                COUNT(DISTINCT METER_CODE) AS active_feeders,
                SUM("{TARGET_COLUMN}") AS total_kwh,
                AVG("{TARGET_COLUMN}") AS mean_kwh
            FROM read_parquet('{oct25_pq}')
            GROUP BY 1, 2
            ORDER BY 1
            """
        ).pl()
    finally:
        con.close()

    # Summarize feeder-level shift percentages without assuming uniform behavior across feeders
    valid_jj_aug = regime_df.filter(
        (pl.col("mean_jun_jul") > 0.05) & (pl.col("mean_aug26").is_not_null())
    ).with_columns(
        ((pl.col("mean_aug26") - pl.col("mean_jun_jul")) / pl.col("mean_jun_jul") * 100.0).alias("pct_change_jj_to_aug")
    )

    valid_oct_aug = regime_df.filter(
        (pl.col("mean_oct25") > 0.05) & (pl.col("mean_aug26").is_not_null())
    ).with_columns(
        ((pl.col("mean_aug26") - pl.col("mean_oct25")) / pl.col("mean_oct25") * 100.0).alias("pct_change_oct25_to_aug26")
    )

    valid_aug_sep = regime_df.filter(
        (pl.col("mean_aug26") > 0.05) & (pl.col("mean_sep26").is_not_null())
    ).with_columns(
        ((pl.col("mean_sep26") - pl.col("mean_aug26")) / pl.col("mean_aug26") * 100.0).alias("pct_change_aug_to_sep")
    )

    def _pct_summary(df: pl.DataFrame, col: str) -> dict[str, Any]:
        s = df[col]
        return {
            "n_feeders": df.height,
            "p10_pct": round(float(s.quantile(0.10)), 2),
            "p25_pct": round(float(s.quantile(0.25)), 2),
            "median_pct": round(float(s.median()), 2),
            "p75_pct": round(float(s.quantile(0.75)), 2),
            "p90_pct": round(float(s.quantile(0.90)), 2),
            "pct_feeders_increased": round(float((s > 0).mean() * 100.0), 2),
        }

    # Cross-feeder spatial correlation of feeder means across regimes
    corr_df = regime_df.drop_nulls(["mean_oct25", "mean_winter", "mean_summer", "mean_jun_jul", "mean_aug26", "mean_sep26"])
    corr_with_aug26 = {
        "oct_2025": round(float(corr_df.select(pl.corr("mean_oct25", "mean_aug26")).item()), 4),
        "winter_nov_feb": round(float(corr_df.select(pl.corr("mean_winter", "mean_aug26")).item()), 4),
        "summer_mar_may": round(float(corr_df.select(pl.corr("mean_summer", "mean_aug26")).item()), 4),
        "monsoon_jun_jul": round(float(corr_df.select(pl.corr("mean_jun_jul", "mean_aug26")).item()), 4),
        "sep_2026": round(float(corr_df.select(pl.corr("mean_sep26", "mean_aug26")).item()), 4),
    }

    return {
        "regime_df": regime_df,
        "oct25_daily": oct25_daily,
        "shift_summary": {
            "jun_jul_to_aug26": _pct_summary(valid_jj_aug, "pct_change_jj_to_aug"),
            "oct25_to_aug26": _pct_summary(valid_oct_aug, "pct_change_oct25_to_aug26"),
            "aug26_to_sep26": _pct_summary(valid_aug_sep, "pct_change_aug_to_sep"),
            "cross_feeder_mean_corr_with_aug26": corr_with_aug26,
        },
    }


def analyze_cold_start_feeders(cfg: PipelineConfig) -> dict[str, Any]:
    """Profile the cold-start test meters against feeder_master and sibling substation coverage."""
    cold = identify_cold_start_feeders(cfg)
    master_pq = cfg.reference_file.as_posix()
    train_glob = (cfg.train_dir / "*.parquet").as_posix()
    val_glob = (cfg.val_dir / "*.parquet").as_posix()
    test_pq = cfg.test_path.as_posix()

    con = _connect(cfg)
    try:
        cold_sql = ", ".join(f"'{m}'" for m in cold.cold_start_meters)
        details_df = con.sql(
            f"""
            WITH hist_meters AS (
                SELECT DISTINCT METER_CODE FROM read_parquet(['{train_glob}', '{val_glob}'])
            ),
            sub_counts AS (
                SELECT
                    m.substation,
                    COUNT(DISTINCT CASE WHEN h.METER_CODE IS NOT NULL THEN m.METER_CODE END) AS hist_feeders_in_substation
                FROM read_parquet('{master_pq}') m
                LEFT JOIN hist_meters h ON m.METER_CODE = h.METER_CODE
                GROUP BY m.substation
            ),
            div_counts AS (
                SELECT
                    m.division,
                    COUNT(DISTINCT CASE WHEN h.METER_CODE IS NOT NULL THEN m.METER_CODE END) AS hist_feeders_in_division
                FROM read_parquet('{master_pq}') m
                LEFT JOIN hist_meters h ON m.METER_CODE = h.METER_CODE
                GROUP BY m.division
            ),
            test_counts AS (
                SELECT METER_CODE, COUNT(*) AS test_rows
                FROM read_parquet('{test_pq}')
                WHERE METER_CODE IN ({cold_sql})
                GROUP BY METER_CODE
            )
            SELECT
                m.METER_CODE,
                m.feeder_mask_id,
                m.circle,
                m.division,
                m.substation,
                m.multiplying_factor,
                tc.test_rows,
                sc.hist_feeders_in_substation,
                dc.hist_feeders_in_division
            FROM read_parquet('{master_pq}') m
            JOIN test_counts tc ON m.METER_CODE = tc.METER_CODE
            LEFT JOIN sub_counts sc ON m.substation = sc.substation
            LEFT JOIN div_counts dc ON m.division = dc.division
            ORDER BY m.METER_CODE
            """
        ).pl()
    finally:
        con.close()

    return {
        "cold_start_count": cold.cold_start_count,
        "test_meter_count": cold.test_meter_count,
        "cold_start_details": details_df.to_dicts(),
        "total_test_rows_cold_start": int(details_df["test_rows"].sum()),
    }
