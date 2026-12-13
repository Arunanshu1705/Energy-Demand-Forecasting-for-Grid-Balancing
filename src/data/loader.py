"""Memory-efficient Parquet data loading utilities using Polars and DuckDB."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Literal, Sequence

import duckdb
import polars as pl

from src.utils.config import PipelineConfig, load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

SplitName = Literal["train", "val", "val_aug", "val_sep", "test"]

TEST_KEY_COLUMNS = ("METER_CODE", "INTERVAL_END_TIME")
MASTER_COLUMNS = (
    "circle",
    "division",
    "substation",
    "feeder_mask_id",
    "METER_CODE",
    "multiplying_factor",
)
TARGET_COLUMN = "Int-kWh-I"


@dataclass(frozen=True)
class ColdStartReport:
    """Summary of test meter overlap against historical splits and feeder_master."""

    test_meter_count: int
    in_train_count: int
    in_val_count: int
    in_history_count: int
    cold_start_count: int
    unmatched_in_master_count: int
    cold_start_meters: tuple[str, ...]


def list_split_files(split: SplitName, config: PipelineConfig | None = None) -> list[Path]:
    """Return sorted Parquet file paths for a dataset split."""
    cfg = config or load_config()
    if split == "train":
        files = sorted(cfg.train_dir.glob("*.parquet"))
    elif split == "val":
        files = sorted(cfg.val_dir.glob("*.parquet"))
    elif split == "val_aug":
        files = [cfg.val_aug_path]
    elif split == "val_sep":
        files = [cfg.val_sep_path]
    elif split == "test":
        files = [cfg.test_path]
    else:
        raise ValueError(f"Unsupported split: {split}")

    missing = [str(p) for p in files if not p.exists()]
    if not files or missing:
        raise FileNotFoundError(f"Missing Parquet files for split '{split}': {missing or 'none found'}")
    return files


def load_feeder_master(config: PipelineConfig | None = None) -> pl.DataFrame:
    """Load the static reference feeder_master.parquet table."""
    cfg = config or load_config()
    if not cfg.reference_file.exists():
        raise FileNotFoundError(f"Reference file not found: {cfg.reference_file}")

    df = pl.read_parquet(cfg.reference_file)
    missing_cols = [c for c in MASTER_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"feeder_master missing required columns: {missing_cols}")
    return df.select(list(MASTER_COLUMNS))


def scan_load_survey(
    source: SplitName | Path | Sequence[Path],
    columns: Sequence[str] | None = None,
    meter_codes: Iterable[str] | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    config: PipelineConfig | None = None,
) -> pl.LazyFrame:
    """Lazily scan monthly feeder_load_survey Parquet files with projection and pushdown filters."""
    cfg = config or load_config()
    if isinstance(source, str):
        paths = list_split_files(source, cfg)
    elif isinstance(source, Path):
        paths = [source]
    else:
        paths = list(source)

    lf = pl.scan_parquet([str(p) for p in paths])

    if columns is not None:
        selected = list(dict.fromkeys(columns))
        lf = lf.select(selected)

    if meter_codes is not None:
        code_list = list(meter_codes)
        lf = lf.filter(pl.col("METER_CODE").is_in(code_list))

    if start_time is not None:
        lf = lf.filter(pl.col("INTERVAL_END_TIME") >= start_time)

    if end_time is not None:
        lf = lf.filter(pl.col("INTERVAL_END_TIME") <= end_time)

    return lf


def load_split_joined(
    source: SplitName | Path | Sequence[Path],
    columns: Sequence[str] | None = None,
    join_master: bool = True,
    sort_chronological: bool = True,
    meter_codes: Iterable[str] | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    config: PipelineConfig | None = None,
    lazy: bool = True,
) -> pl.LazyFrame | pl.DataFrame:
    """
    Load load-survey rows, optionally join feeder_master metadata, and sort chronologically per feeder.

    Note: Never scales Int-kWh-I by multiplying_factor, and never fills missing intervals with zeros.
    """
    cfg = config or load_config()
    lf = scan_load_survey(
        source=source,
        columns=columns,
        meter_codes=meter_codes,
        start_time=start_time,
        end_time=end_time,
        config=cfg,
    )

    if join_master:
        master_lf = load_feeder_master(cfg).lazy()
        lf = lf.join(master_lf, on="METER_CODE", how="left")

    if sort_chronological:
        lf = lf.sort(["METER_CODE", "INTERVAL_END_TIME"])

    return lf if lazy else lf.collect()


def _duckdb_connect(config: PipelineConfig) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(f"PRAGMA threads={int(config.duckdb_threads)};")
    return con


def identify_cold_start_feeders(config: PipelineConfig | None = None) -> ColdStartReport:
    """Identify test feeders that lack historical data in train or val splits."""
    cfg = config or load_config()
    train_glob = (cfg.train_dir / "*.parquet").as_posix()
    val_glob = (cfg.val_dir / "*.parquet").as_posix()
    test_pq = cfg.test_path.as_posix()
    master_pq = cfg.reference_file.as_posix()

    con = _duckdb_connect(cfg)
    try:
        summary = con.sql(
            f"""
            WITH t AS (SELECT DISTINCT METER_CODE FROM read_parquet('{test_pq}')),
                 tr AS (SELECT DISTINCT METER_CODE FROM read_parquet('{train_glob}')),
                 va AS (SELECT DISTINCT METER_CODE FROM read_parquet('{val_glob}')),
                 m AS (SELECT DISTINCT METER_CODE FROM read_parquet('{master_pq}'))
            SELECT
                (SELECT COUNT(*) FROM t) AS test_meter_count,
                (SELECT COUNT(*) FROM t WHERE METER_CODE IN (SELECT METER_CODE FROM tr)) AS in_train_count,
                (SELECT COUNT(*) FROM t WHERE METER_CODE IN (SELECT METER_CODE FROM va)) AS in_val_count,
                (SELECT COUNT(*) FROM t WHERE METER_CODE IN (SELECT METER_CODE FROM tr)
                                          OR METER_CODE IN (SELECT METER_CODE FROM va)) AS in_history_count,
                (SELECT COUNT(*) FROM t WHERE METER_CODE NOT IN (SELECT METER_CODE FROM tr)
                                          AND METER_CODE NOT IN (SELECT METER_CODE FROM va)) AS cold_start_count,
                (SELECT COUNT(*) FROM t WHERE METER_CODE NOT IN (SELECT METER_CODE FROM m)) AS unmatched_in_master_count
            """
        ).fetchall()[0]

        cold_rows = con.sql(
            f"""
            WITH t AS (SELECT DISTINCT METER_CODE FROM read_parquet('{test_pq}')),
                 tr AS (SELECT DISTINCT METER_CODE FROM read_parquet('{train_glob}')),
                 va AS (SELECT DISTINCT METER_CODE FROM read_parquet('{val_glob}'))
            SELECT METER_CODE FROM t
            WHERE METER_CODE NOT IN (SELECT METER_CODE FROM tr)
              AND METER_CODE NOT IN (SELECT METER_CODE FROM va)
            ORDER BY METER_CODE
            """
        ).fetchall()
    finally:
        con.close()

    return ColdStartReport(
        test_meter_count=int(summary[0]),
        in_train_count=int(summary[1]),
        in_val_count=int(summary[2]),
        in_history_count=int(summary[3]),
        cold_start_count=int(summary[4]),
        unmatched_in_master_count=int(summary[5]),
        cold_start_meters=tuple(r[0] for r in cold_rows),
    )


def compute_daily_coverage(
    split: SplitName,
    expected_total_meters: int = 1435,
    config: PipelineConfig | None = None,
) -> pl.DataFrame:
    """Compute daily row counts, active meter counts, and completeness ratios for a split."""
    cfg = config or load_config()
    files = list_split_files(split, cfg)
    paths_sql = "[" + ", ".join(f"'{p.as_posix()}'" for p in files) + "]"
    expected_daily_rows = expected_total_meters * (24 * 60 // cfg.interval_minutes)

    con = _duckdb_connect(cfg)
    try:
        df = con.sql(
            f"""
            SELECT
                CAST(INTERVAL_END_TIME - INTERVAL {cfg.interval_minutes} MINUTE AS DATE) AS interval_start_date,
                COUNT(*) AS row_count,
                COUNT(DISTINCT METER_CODE) AS active_meters,
                ROUND(COUNT(*) * 100.0 / {expected_daily_rows}, 2) AS pct_of_expected_rows
            FROM read_parquet({paths_sql})
            GROUP BY 1
            ORDER BY 1
            """
        ).pl()
    finally:
        con.close()
    return df
