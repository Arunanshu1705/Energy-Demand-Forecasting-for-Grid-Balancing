"""Schema, key integrity, chronological, and missing-interval validators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import duckdb
import polars as pl

from src.data.loader import MASTER_COLUMNS, SplitName, TARGET_COLUMN, TEST_KEY_COLUMNS, list_split_files
from src.utils.config import PipelineConfig, load_config

EXPECTED_SUBMISSION_COLUMNS = ("METER_CODE", "INTERVAL_END_TIME", "pred_kwh_import")


@dataclass
class ValidationReport:
    """Structured result from dataset or prediction validation checks."""

    dataset_name: str
    passed: bool
    checks: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_feeder_master(df: pl.DataFrame) -> ValidationReport:
    """Validate feeder_master uniqueness, required columns, and non-null keys."""
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [c for c in MASTER_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")

    null_counts = {c: int(df[c].null_count()) for c in MASTER_COLUMNS if c in df.columns}
    non_zero_nulls = {k: v for k, v in null_counts.items() if v > 0}
    if non_zero_nulls:
        errors.append(f"Non-zero null counts in feeder_master: {non_zero_nulls}")

    dup_meters = int(df.height - df["METER_CODE"].n_unique()) if "METER_CODE" in df.columns else -1
    dup_feeders = int(df.height - df["feeder_mask_id"].n_unique()) if "feeder_mask_id" in df.columns else -1
    if dup_meters > 0:
        errors.append(f"Duplicate METER_CODE rows: {dup_meters}")
    if dup_feeders > 0:
        errors.append(f"Duplicate feeder_mask_id rows: {dup_feeders}")

    return ValidationReport(
        dataset_name="feeder_master",
        passed=len(errors) == 0,
        checks={
            "row_count": df.height,
            "distinct_meters": int(df["METER_CODE"].n_unique()) if "METER_CODE" in df.columns else 0,
            "distinct_substations": int(df["substation"].n_unique()) if "substation" in df.columns else 0,
            "duplicate_meters": dup_meters,
            "duplicate_feeders": dup_feeders,
            "null_counts": null_counts,
        },
        errors=errors,
        warnings=warnings,
    )


def validate_load_survey_split(
    split_or_paths: SplitName | Sequence[Path],
    is_test: bool = False,
    expected_rows: int | None = None,
    config: PipelineConfig | None = None,
) -> ValidationReport:
    """Validate a load-survey split via DuckDB without loading the full table into Python RAM."""
    cfg = config or load_config()
    if isinstance(split_or_paths, str):
        dataset_name = split_or_paths
        files = list_split_files(split_or_paths, cfg)
    else:
        files = list(split_or_paths)
        dataset_name = ",".join(p.name for p in files)

    paths_sql = "[" + ", ".join(f"'{p.as_posix()}'" for p in files) + "]"
    master_pq = cfg.reference_file.as_posix()

    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={int(cfg.duckdb_threads)};")
    try:
        schema_rows = con.sql(f"DESCRIBE SELECT * FROM read_parquet({paths_sql})").fetchall()
        col_types = {r[0]: r[1] for r in schema_rows}

        errors: list[str] = []
        warnings: list[str] = []

        for key_col in TEST_KEY_COLUMNS:
            if key_col not in col_types:
                errors.append(f"Missing required key column: {key_col}")

        if not is_test and TARGET_COLUMN not in col_types:
            errors.append(f"Missing required target column: {TARGET_COLUMN}")

        if is_test and len(col_types) != 2:
            warnings.append(f"Expected 2 columns in test split, found {len(col_types)}")

        target_metrics_sql = (
            f"""
            SUM(CASE WHEN "{TARGET_COLUMN}" IS NULL THEN 1 ELSE 0 END) AS null_target,
            SUM(CASE WHEN "{TARGET_COLUMN}" < 0 THEN 1 ELSE 0 END) AS negative_target,
            SUM(CASE WHEN isnan("{TARGET_COLUMN}") OR isinf("{TARGET_COLUMN}") THEN 1 ELSE 0 END) AS non_finite_target
            """
            if not is_test
            else "0 AS null_target, 0 AS negative_target, 0 AS non_finite_target"
        )

        stats = con.sql(
            f"""
            SELECT
                COUNT(*) AS row_count,
                COUNT(DISTINCT (METER_CODE, INTERVAL_END_TIME)) AS distinct_keys,
                COUNT(DISTINCT METER_CODE) AS distinct_meters,
                SUM(CASE WHEN METER_CODE IS NULL THEN 1 ELSE 0 END) AS null_meter,
                SUM(CASE WHEN INTERVAL_END_TIME IS NULL THEN 1 ELSE 0 END) AS null_ts,
                SUM(CASE WHEN MINUTE(INTERVAL_END_TIME) % {cfg.interval_minutes} != 0
                           OR SECOND(INTERVAL_END_TIME) != 0 THEN 1 ELSE 0 END) AS unaligned_ts,
                MIN(INTERVAL_END_TIME) AS min_ts,
                MAX(INTERVAL_END_TIME) AS max_ts,
                {target_metrics_sql}
            FROM read_parquet({paths_sql})
            """
        ).fetchall()[0]

        unmatched_master = con.sql(
            f"""
            SELECT COUNT(DISTINCT l.METER_CODE)
            FROM read_parquet({paths_sql}) l
            LEFT JOIN read_parquet('{master_pq}') m ON l.METER_CODE = m.METER_CODE
            WHERE m.METER_CODE IS NULL
            """
        ).fetchall()[0][0]
    finally:
        con.close()

    row_count = int(stats[0])
    distinct_keys = int(stats[1])
    dup_keys = row_count - distinct_keys
    distinct_meters = int(stats[2])
    null_meter = int(stats[3])
    null_ts = int(stats[4])
    unaligned_ts = int(stats[5])
    min_ts = str(stats[6])
    max_ts = str(stats[7])
    null_target = int(stats[8])
    negative_target = int(stats[9])
    non_finite_target = int(stats[10])

    if expected_rows is not None and row_count != expected_rows:
        errors.append(f"Row count mismatch: expected {expected_rows:,}, got {row_count:,}")
    if dup_keys > 0:
        errors.append(f"Duplicate (METER_CODE, INTERVAL_END_TIME) keys: {dup_keys:,}")
    if null_meter > 0 or null_ts > 0:
        errors.append(f"Null key values found: METER_CODE={null_meter}, INTERVAL_END_TIME={null_ts}")
    if unaligned_ts > 0:
        errors.append(f"Timestamps not aligned to {cfg.interval_minutes}-minute grid: {unaligned_ts}")
    if null_target > 0 or negative_target > 0 or non_finite_target > 0:
        errors.append(
            f"Invalid target values: null={null_target}, negative={negative_target}, non_finite={non_finite_target}"
        )
    if int(unmatched_master) > 0:
        warnings.append(f"Meters absent from feeder_master: {int(unmatched_master)}")

    checks = {
        "row_count": row_count,
        "distinct_keys": distinct_keys,
        "duplicate_keys": dup_keys,
        "distinct_meters": distinct_meters,
        "null_meter": null_meter,
        "null_ts": null_ts,
        "unaligned_ts": unaligned_ts,
        "min_ts": min_ts,
        "max_ts": max_ts,
        "null_target": null_target,
        "negative_target": negative_target,
        "non_finite_target": non_finite_target,
        "unmatched_in_master": int(unmatched_master),
        "columns": list(col_types.keys()),
    }

    return ValidationReport(
        dataset_name=dataset_name,
        passed=len(errors) == 0,
        checks=checks,
        errors=errors,
        warnings=warnings,
    )


def detect_missing_intervals(df: pl.DataFrame, interval_minutes: int = 15) -> pl.DataFrame:
    """
    Detect missing 15-minute intervals per feeder without imputing missing values to zero.

    Expects a DataFrame containing at least METER_CODE and INTERVAL_END_TIME.
    """
    if df.is_empty():
        return pl.DataFrame(
            schema={
                "METER_CODE": pl.String,
                "observed_rows": pl.UInt32,
                "gap_events": pl.UInt32,
                "missing_intervals": pl.Int64,
                "max_gap_minutes": pl.Int64,
            }
        )

    ordered = df.select(["METER_CODE", "INTERVAL_END_TIME"]).sort(["METER_CODE", "INTERVAL_END_TIME"])
    with_diffs = ordered.with_columns(
        ((pl.col("INTERVAL_END_TIME") - pl.col("INTERVAL_END_TIME").shift(1).over("METER_CODE")).dt.total_minutes()).alias(
            "delta_min"
        )
    )

    return (
        with_diffs.group_by("METER_CODE")
        .agg(
            pl.len().alias("observed_rows"),
            (pl.col("delta_min") > interval_minutes).sum().alias("gap_events"),
            (
                pl.when(pl.col("delta_min") > interval_minutes)
                .then((pl.col("delta_min") // interval_minutes) - 1)
                .otherwise(0)
            )
            .sum()
            .cast(pl.Int64)
            .alias("missing_intervals"),
            pl.col("delta_min").max().fill_null(interval_minutes).cast(pl.Int64).alias("max_gap_minutes"),
        )
        .sort("missing_intervals", descending=True)
    )


def validate_prediction_schema(pred_df: pl.DataFrame, test_keys_df: pl.DataFrame) -> ValidationReport:
    """Validate prediction output schema, key alignment, finiteness, and non-negativity."""
    errors: list[str] = []
    warnings: list[str] = []

    if tuple(pred_df.columns) != EXPECTED_SUBMISSION_COLUMNS:
        errors.append(
            f"Prediction columns mismatch: expected {list(EXPECTED_SUBMISSION_COLUMNS)}, got {pred_df.columns}"
        )

    if pred_df.height != test_keys_df.height:
        errors.append(f"Row count mismatch: expected {test_keys_df.height:,}, got {pred_df.height:,}")

    dup_count = int(pred_df.height - pred_df.select(list(TEST_KEY_COLUMNS)).n_unique())
    if dup_count > 0:
        errors.append(f"Duplicate keys in predictions: {dup_count:,}")

    null_counts = {c: int(pred_df[c].null_count()) for c in pred_df.columns}
    if any(v > 0 for v in null_counts.values()):
        errors.append(f"Null values in predictions: {null_counts}")

    neg_count = 0
    non_finite_count = 0
    if "pred_kwh_import" in pred_df.columns:
        neg_count = int(pred_df.filter(pl.col("pred_kwh_import") < 0).height)
        non_finite_count = int(
            pred_df.filter(pl.col("pred_kwh_import").is_nan() | pl.col("pred_kwh_import").is_infinite()).height
        )
        if neg_count > 0:
            errors.append(f"Negative predictions detected: {neg_count:,}")
        if non_finite_count > 0:
            errors.append(f"Non-finite predictions detected: {non_finite_count:,}")

    # Verify exact 1:1 key alignment against test_keys_df
    missing_keys = test_keys_df.join(pred_df.select(list(TEST_KEY_COLUMNS)), on=list(TEST_KEY_COLUMNS), how="anti").height
    extra_keys = pred_df.select(list(TEST_KEY_COLUMNS)).join(test_keys_df, on=list(TEST_KEY_COLUMNS), how="anti").height
    if missing_keys > 0 or extra_keys > 0:
        errors.append(f"Key misalignment: missing_keys={missing_keys:,}, extra_keys={extra_keys:,}")

    return ValidationReport(
        dataset_name="prediction_output",
        passed=len(errors) == 0,
        checks={
            "row_count": pred_df.height,
            "duplicate_keys": dup_count,
            "null_counts": null_counts,
            "negative_count": neg_count,
            "non_finite_count": non_finite_count,
            "missing_keys": int(missing_keys),
            "extra_keys": int(extra_keys),
        },
        errors=errors,
        warnings=warnings,
    )
