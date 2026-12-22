"""Dataset access service: summaries, schemas, feeder lists, and bounded time-series queries.

All queries are pushed down to Polars lazy scans / DuckDB so the full historical
dataset is never materialized in the API process or sent to the browser.
"""

from __future__ import annotations

import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import duckdb
import polars as pl

from src.data.loader import TARGET_COLUMN, list_split_files, load_feeder_master, scan_load_survey
from src.utils.config import PipelineConfig
from src.utils.paths import ensure_dir

from backend.app.deps import data_cache, get_config

METER_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
SPLIT_ALIASES = {
    "train": "train",
    "val": "val_all",
    "val_aug": "val_aug",
    "val_sep": "val_sep",
    "test": "test",
}
RAW_ROW_LIMIT = 50_000
AGG_ROW_LIMIT = 500_000
_CACHE_DIR = "api_cache"


def _duck() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    cfg = get_config()
    con.execute(f"PRAGMA threads={int(cfg.duckdb_threads)};")
    return con


def _split_files(cfg: PipelineConfig, split: str) -> list[Path]:
    """Resolve an API split alias to concrete parquet paths (empty list if unavailable)."""
    alias = SPLIT_ALIASES.get(split)
    if alias is None:
        raise ValueError(f"Unknown split '{split}'. Supported: {sorted(SPLIT_ALIASES)}")
    if alias == "train":
        return sorted(cfg.train_dir.glob("*.parquet"))
    if alias == "val_all":
        return sorted(cfg.val_dir.glob("*.parquet"))
    if alias == "val_aug":
        return [cfg.val_aug_path]
    if alias == "val_sep":
        return [cfg.val_sep_path]
    if alias == "test":
        return [cfg.test_path]
    return []


def _pq_list(paths: Sequence[Path]) -> str:
    return "[" + ", ".join(f"'{p.as_posix()}'" for p in paths) + "]"


def _file_entry(cfg: PipelineConfig, name: str, kind: str, path: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "path": str(path),
        "available": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }
    if path.exists():
        try:
            lf = pl.scan_parquet(path)
            entry["columns"] = list(lf.collect_schema().names())
            stats = lf.select(
                pl.len().alias("rows"),
                pl.col("INTERVAL_END_TIME").min().alias("min_ts"),
                pl.col("INTERVAL_END_TIME").max().alias("max_ts"),
            ).collect()
            entry["rows"] = int(stats["rows"][0])
            entry["min_ts"] = stats["min_ts"][0].isoformat(sep=" ") if stats["min_ts"][0] else None
            entry["max_ts"] = stats["max_ts"][0].isoformat(sep=" ") if stats["max_ts"][0] else None
            if "METER_CODE" in entry["columns"]:
                entry["distinct_meters"] = int(lf.select(pl.col("METER_CODE").n_unique()).collect().item())
        except Exception as exc:  # noqa: BLE001 - surface as unavailable detail
            entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def dataset_catalog(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """Describe every configured dataset location with availability and basic stats."""
    cfg = cfg or get_config()
    cache_key = "dataset_catalog"
    cached = data_cache.get(cache_key)
    if cached is not None:
        return cached

    entries: list[dict[str, Any]] = []
    entries.append(_file_entry(cfg, "feeder_master", "reference", cfg.reference_file))
    for p in sorted(cfg.train_dir.glob("*.parquet")):
        entries.append(_file_entry(cfg, p.stem, "train", p))
    for p in sorted(cfg.val_dir.glob("*.parquet")):
        entries.append(_file_entry(cfg, p.stem, "val", p))
    entries.append(_file_entry(cfg, cfg.test_path.stem, "test", cfg.test_path))

    result = {"data_root": str(cfg.data_root), "datasets": entries}
    data_cache.set(cache_key, result)
    return result


def _split_stats_sql(cfg: PipelineConfig, split: str) -> dict[str, Any]:
    """Per-split stats computed file-by-file and merged in Python.

    A single DuckDB query over all train files OOMs on COUNT(DISTINCT
    (METER_CODE, INTERVAL_END_TIME)) for ~35M rows, so each parquet file is
    aggregated separately (monthly files have disjoint time ranges) and the
    per-file results are combined. Meter distincts are unioned exactly;
    duplicate_keys sums per-file duplicates (cross-file dupes are not
    expected across disjoint monthly partitions).
    """
    files = _split_files(cfg, split)
    if not files or not all(p.exists() for p in files):
        return {"split": split, "available": False, "files": len(files)}
    has_target = split != "test"

    con = _duck()
    try:
        rows = []
        meter_union: set[str] = set()
        for path in files:
            pq = f"'{path.as_posix()}'"
            if has_target:
                row = con.sql(
                    f"""
                    SELECT
                        COUNT(*) AS row_count,
                        COUNT(*) - COUNT(DISTINCT ("METER_CODE", "INTERVAL_END_TIME")) AS duplicate_keys,
                        MIN("INTERVAL_END_TIME") AS min_ts,
                        MAX("INTERVAL_END_TIME") AS max_ts,
                        COUNT(*) FILTER (WHERE "{TARGET_COLUMN}" IS NULL) AS null_target,
                        MIN("{TARGET_COLUMN}") AS min_target,
                        MAX("{TARGET_COLUMN}") AS max_target,
                        SUM("{TARGET_COLUMN}") AS target_sum,
                        COUNT("{TARGET_COLUMN}") AS target_n
                    FROM read_parquet({pq})
                    """
                ).fetchdf().iloc[0]
            else:
                row = con.sql(
                    f"""
                    SELECT
                        COUNT(*) AS row_count,
                        COUNT(*) - COUNT(DISTINCT ("METER_CODE", "INTERVAL_END_TIME")) AS duplicate_keys,
                        MIN("INTERVAL_END_TIME") AS min_ts,
                        MAX("INTERVAL_END_TIME") AS max_ts
                    FROM read_parquet({pq})
                    """
                ).fetchdf().iloc[0]
            rows.append(row)
            meters = con.sql(f'SELECT DISTINCT "METER_CODE" FROM read_parquet({pq})').fetchall()
            meter_union.update(str(m[0]) for m in meters)
    finally:
        con.close()

    def _num(v: Any) -> float:
        try:
            f = float(v)
            return 0.0 if f != f else f  # NaN -> 0
        except (TypeError, ValueError):
            return 0.0

    def _valid_ts(v: Any) -> bool:
        return v is not None and str(v) != "NaT" and str(v) != "None"

    ts_mins = [r["min_ts"] for r in rows if _valid_ts(r["min_ts"])]
    ts_maxs = [r["max_ts"] for r in rows if _valid_ts(r["max_ts"])]
    min_ts = min(ts_mins) if ts_mins else None
    max_ts = max(ts_maxs) if ts_maxs else None

    def _iso(v: Any) -> str | None:
        if v is None:
            return None
        return v.isoformat(sep=" ") if hasattr(v, "isoformat") else str(v)

    out: dict[str, Any] = {
        "split": split,
        "available": True,
        "files": len(files),
        "row_count": int(sum(int(r["row_count"] or 0) for r in rows)),
        "duplicate_keys": int(sum(int(r["duplicate_keys"] or 0) for r in rows)),
        "distinct_meters": len(meter_union),
        "min_ts": _iso(min_ts),
        "max_ts": _iso(max_ts),
    }
    if has_target:
        target_sum = sum(_num(r.get("target_sum")) for r in rows)
        target_n = int(sum(int(r.get("target_n") or 0) for r in rows))
        # min/max over files that actually have target values
        file_min = [float(r["min_target"]) for r in rows if r.get("min_target") is not None and str(r["min_target"]) != "NaN" and str(r["min_target"]) != "nan"]
        file_max = [float(r["max_target"]) for r in rows if r.get("max_target") is not None and str(r["max_target"]) != "NaN" and str(r["max_target"]) != "nan"]
        out.update(
            {
                "null_target": int(sum(int(r["null_target"] or 0) for r in rows)),
                "min_target": float(min(file_min)) if file_min else None,
                "max_target": float(max(file_max)) if file_max else None,
                "mean_target": (target_sum / target_n) if target_n else None,
            }
        )
    return out


def data_summary(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """Aggregate dataset readiness summary across all splits (cached)."""
    cfg = cfg or get_config()
    cache_key = "data_summary"
    cached = data_cache.get(cache_key)
    if cached is not None:
        return cached

    splits = ["train", "val_aug", "val_sep", "test"]
    stats = {s: _split_stats_sql(cfg, s) for s in splits}

    master = load_feeder_master(cfg)
    master_stats = {
        "rows": master.height,
        "distinct_meters": int(master["METER_CODE"].n_unique()),
        "substations": int(master["substation"].n_unique()),
        "divisions": int(master["division"].n_unique()),
        "circles": int(master["circle"].n_unique()),
    }

    train_rows = stats["train"].get("row_count", 0)
    val_rows = stats["val_aug"].get("row_count", 0) + stats["val_sep"].get("row_count", 0)
    result = {
        "data_root": str(cfg.data_root),
        "target_column": TARGET_COLUMN,
        "interval_minutes": cfg.interval_minutes,
        "master": master_stats,
        "splits": stats,
        "totals": {
            "train_rows": train_rows,
            "val_rows": val_rows,
            "test_key_rows": stats["test"].get("row_count", 0),
            "total_historical_rows": train_rows + val_rows,
        },
        "expected_test_rows": cfg.expected_test_rows,
        "test_keys_match_expected": stats["test"].get("row_count") == cfg.expected_test_rows,
    }
    data_cache.set(cache_key, result)
    return result


def schema_for_split(cfg: PipelineConfig, split: str) -> dict[str, Any]:
    """Return column names and Polars dtypes for a split."""
    files = _split_files(cfg, split)
    existing = [p for p in files if p.exists()]
    if not existing:
        raise FileNotFoundError(f"No parquet files available for split '{split}'")
    lf = pl.scan_parquet([str(p) for p in existing])
    schema = lf.collect_schema()
    return {
        "split": split,
        "target_column": TARGET_COLUMN if split != "test" else None,
        "columns": [
            {"name": name, "dtype": str(dtype)} for name, dtype in schema.items()
        ],
    }


def _history_meter_set(cfg: PipelineConfig) -> set[str]:
    """Set of meter codes observed in train or val splits (cached via DuckDB)."""
    cache_key = "history_meter_set"
    cached = data_cache.get(cache_key)
    if cached is not None:
        return cached
    train_glob = (cfg.train_dir / "*.parquet").as_posix()
    val_glob = (cfg.val_dir / "*.parquet").as_posix()
    con = _duck()
    try:
        rows = con.sql(
            f"SELECT DISTINCT \"METER_CODE\" FROM read_parquet(['{train_glob}','{val_glob}'])"
        ).fetchall()
    finally:
        con.close()
    meters = {str(r[0]) for r in rows}
    data_cache.set(cache_key, meters)
    return meters


def list_feeders(
    cfg: PipelineConfig | None = None,
    search: str | None = None,
    substation: str | None = None,
    division: str | None = None,
    circle: str | None = None,
    cold_start_only: bool = False,
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    """Paginated feeder master listing with optional filters and history flags."""
    cfg = cfg or get_config()
    master = load_feeder_master(cfg)
    hist_meters = _history_meter_set(cfg)

    df = master.with_columns(
        pl.col("METER_CODE").is_in(list(hist_meters)).alias("has_history")
    )
    if search:
        s = search.strip()
        df = df.filter(
            pl.col("METER_CODE").str.contains(s, literal=True)
            | pl.col("substation").str.contains(s, literal=True)
            | pl.col("division").str.contains(s, literal=True)
            | pl.col("circle").str.contains(s, literal=True)
        )
    if substation:
        df = df.filter(pl.col("substation") == substation)
    if division:
        df = df.filter(pl.col("division") == division)
    if circle:
        df = df.filter(pl.col("circle") == circle)
    if cold_start_only:
        df = df.filter(~pl.col("has_history"))

    total = df.height
    page = max(1, page)
    page_size = min(max(1, page_size), 500)
    rows = (
        df.sort("METER_CODE")
        .slice((page - 1) * page_size, page_size)
        .to_dicts()
    )
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "n_pages": max(1, (total + page_size - 1) // page_size),
        "feeders": rows,
    }


def feeder_facets(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """Distinct filter values for the feeder explorer."""
    cfg = cfg or get_config()
    cache_key = "feeder_facets"
    cached = data_cache.get(cache_key)
    if cached is not None:
        return cached
    master = load_feeder_master(cfg)
    facets = {
        "circles": sorted(master["circle"].unique().to_list()),
        "divisions": sorted(master["division"].unique().to_list()),
        "substations": sorted(master["substation"].unique().to_list()),
    }
    data_cache.set(cache_key, facets)
    return facets


def _parse_meters(raw: str | None) -> list[str]:
    if not raw:
        return []
    meters = [m.strip() for m in raw.split(",") if m.strip()]
    for m in meters:
        if not METER_RE.match(m):
            raise ValueError(f"Invalid METER_CODE format: {m!r}")
    return meters


def _parse_dt(value: str | None, field: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid {field} datetime: {value!r}") from exc


def query_series(
    cfg: PipelineConfig | None = None,
    split: str = "val_aug",
    meter_codes: str | None = None,
    start: str | None = None,
    end: str | None = None,
    granularity: str = "hour",
) -> dict[str, Any]:
    """Bounded time-series query: raw 15-min rows or hour/day aggregation."""
    cfg = cfg or get_config()
    files = [p for p in _split_files(cfg, split) if p.exists()]
    if not files:
        raise FileNotFoundError(f"Split '{split}' has no available parquet files")
    if split == "test":
        raise ValueError("The October test split contains keys only (no target column); series queries require actuals.")

    meters = _parse_meters(meter_codes)
    start_dt = _parse_dt(start, "start")
    end_dt = _parse_dt(end, "end")

    lf = scan_load_survey(files, columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN], config=cfg)
    if meters:
        lf = lf.filter(pl.col("METER_CODE").is_in(meters))
    if start_dt is not None:
        lf = lf.filter(pl.col("INTERVAL_END_TIME") >= start_dt)
    if end_dt is not None:
        lf = lf.filter(pl.col("INTERVAL_END_TIME") <= end_dt)

    if granularity in ("raw", "15m"):
        df = lf.sort(["METER_CODE", "INTERVAL_END_TIME"]).collect()
        truncated = df.height > RAW_ROW_LIMIT
        if truncated:
            df = df.head(RAW_ROW_LIMIT)
        rows = [
            {
                "METER_CODE": r["METER_CODE"],
                "INTERVAL_END_TIME": r["INTERVAL_END_TIME"].isoformat(sep=" "),
                "kwh": r[TARGET_COLUMN],
            }
            for r in df.iter_rows(named=True)
        ]
        return {
            "split": split,
            "granularity": "15m",
            "row_count": len(rows),
            "truncated": truncated,
            "row_limit": RAW_ROW_LIMIT,
            "rows": rows,
        }

    if granularity == "hour":
        bucket = (pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)).dt.truncate("1h")
    elif granularity == "day":
        bucket = (pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)).dt.truncate("1d")
    else:
        raise ValueError(f"Unsupported granularity '{granularity}'. Use raw|hour|day.")

    agg = (
        lf.with_columns(bucket.alias("_bucket"))
        .group_by(["METER_CODE", "_bucket"])
        .agg(
            pl.col(TARGET_COLUMN).sum().alias("kwh"),
            pl.len().alias("n_obs"),
            (pl.col(TARGET_COLUMN) == 0).mean().alias("zero_frac"),
        )
        .sort(["METER_CODE", "_bucket"])
        .collect()
    )
    truncated = agg.height > AGG_ROW_LIMIT
    if truncated:
        agg = agg.head(AGG_ROW_LIMIT)
    rows = [
        {
            "METER_CODE": r["METER_CODE"],
            "bucket": r["_bucket"].isoformat(sep=" "),
            "kwh": r["kwh"],
            "n_obs": r["n_obs"],
            "zero_frac": r["zero_frac"],
        }
        for r in agg.iter_rows(named=True)
    ]
    return {
        "split": split,
        "granularity": granularity,
        "row_count": len(rows),
        "truncated": truncated,
        "row_limit": AGG_ROW_LIMIT,
        "rows": rows,
    }


def grid_trend(cfg: PipelineConfig | None = None, view: str = "daily") -> dict[str, Any]:
    """Grid-wide demand aggregates for overview charts (cached, persisted to disk)."""
    cfg = cfg or get_config()
    cache_key = f"grid_trend_{view}"
    cached = data_cache.get(cache_key)
    if cached is not None:
        return cached

    cache_dir = ensure_dir(cfg.outputs_dir / _CACHE_DIR)
    cache_file = cache_dir / f"grid_trend_{view}.parquet"

    files = [p for p in sorted(cfg.train_dir.glob("*.parquet")) + sorted(cfg.val_dir.glob("*.parquet")) if p.exists()]
    if not files:
        return {"view": view, "available": False, "rows": []}

    if cache_file.exists():
        df = pl.read_parquet(cache_file)
    else:
        paths_sql = _pq_list(files)
        con = _duck()
        try:
            if view == "daily":
                sql = f"""
                    SELECT CAST("INTERVAL_END_TIME" - INTERVAL {cfg.interval_minutes} MINUTE AS DATE) AS bucket,
                           SUM("{TARGET_COLUMN}") AS kwh,
                           COUNT(*) AS n_obs,
                           COUNT(DISTINCT "METER_CODE") AS n_feeders
                    FROM read_parquet({paths_sql})
                    GROUP BY 1 ORDER BY 1
                """
            elif view == "hourly":
                sql = f"""
                    SELECT EXTRACT(HOUR FROM "INTERVAL_END_TIME" - INTERVAL {cfg.interval_minutes} MINUTE)::INT AS bucket,
                           AVG("{TARGET_COLUMN}") AS mean_kwh,
                           SUM("{TARGET_COLUMN}") AS kwh,
                           COUNT(*) AS n_obs
                    FROM read_parquet({paths_sql})
                    GROUP BY 1 ORDER BY 1
                """
            elif view == "dow":
                sql = f"""
                    SELECT EXTRACT(ISODOW FROM "INTERVAL_END_TIME" - INTERVAL {cfg.interval_minutes} MINUTE)::INT AS bucket,
                           AVG("{TARGET_COLUMN}") AS mean_kwh,
                           SUM("{TARGET_COLUMN}") AS kwh,
                           COUNT(*) AS n_obs
                    FROM read_parquet({paths_sql})
                    GROUP BY 1 ORDER BY 1
                """
            else:
                raise ValueError(f"Unsupported trend view '{view}'. Use daily|hourly|dow.")
            df = con.sql(sql).pl()
        finally:
            con.close()
        try:
            df.write_parquet(cache_file)
        except Exception:  # noqa: BLE001 - cache write is best-effort
            pass

    rows = [
        {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in r.items()}
        for r in df.iter_rows(named=True)
    ]
    result = {"view": view, "available": True, "rows": rows, "row_count": len(rows)}
    data_cache.set(cache_key, result)
    return result


_feeder_stats_lock = threading.Lock()
_feeder_stats_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_FEEDER_STATS_TTL = 1800.0


def feeder_stats(cfg: PipelineConfig, meter_code: str) -> dict[str, Any]:
    """Per-feeder historical consumption statistics (bounded single-feeder scan)."""
    import time

    if not METER_RE.match(meter_code):
        raise ValueError(f"Invalid METER_CODE format: {meter_code!r}")
    with _feeder_stats_lock:
        cached = _feeder_stats_cache.get(meter_code)
        if cached and time.time() - cached[0] < _FEEDER_STATS_TTL:
            return cached[1]

    files = [p for p in sorted(cfg.train_dir.glob("*.parquet")) + sorted(cfg.val_dir.glob("*.parquet")) if p.exists()]
    lf = scan_load_survey(
        files,
        columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN],
        meter_codes=[meter_code],
        config=cfg,
    )
    if lf is None:
        raise FileNotFoundError("No history files available")
    stats = (
        lf.select(
            pl.len().alias("n_obs"),
            pl.col(TARGET_COLUMN).mean().alias("mean_kwh"),
            pl.col(TARGET_COLUMN).median().alias("p50_kwh"),
            pl.col(TARGET_COLUMN).quantile(0.95).alias("p95_kwh"),
            pl.col(TARGET_COLUMN).max().alias("max_kwh"),
            pl.col(TARGET_COLUMN).min().alias("min_kwh"),
            (pl.col(TARGET_COLUMN) == 0).mean().alias("zero_frac"),
            pl.col(TARGET_COLUMN).sum().alias("total_kwh"),
            pl.col("INTERVAL_END_TIME").min().alias("first_ts"),
            pl.col("INTERVAL_END_TIME").max().alias("last_ts"),
        )
        .collect()
    )
    row = stats.row(0, named=True)
    hourly = (
        lf.with_columns(
            ((pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)).dt.hour()).alias("_h")
        )
        .group_by("_h")
        .agg(pl.col(TARGET_COLUMN).mean().alias("mean_kwh"), pl.len().alias("n_obs"))
        .sort("_h")
        .collect()
    )
    out = {
        "METER_CODE": meter_code,
        "n_obs": int(row["n_obs"]),
        "mean_kwh": row["mean_kwh"],
        "p50_kwh": row["p50_kwh"],
        "p95_kwh": row["p95_kwh"],
        "max_kwh": row["max_kwh"],
        "min_kwh": row["min_kwh"],
        "zero_frac": row["zero_frac"],
        "total_kwh": row["total_kwh"],
        "first_ts": row["first_ts"].isoformat(sep=" ") if row["first_ts"] else None,
        "last_ts": row["last_ts"].isoformat(sep=" ") if row["last_ts"] else None,
        "hourly_profile": [
            {"hour": int(r["_h"]), "mean_kwh": r["mean_kwh"], "n_obs": int(r["n_obs"])}
            for r in hourly.iter_rows(named=True)
        ],
    }
    with _feeder_stats_lock:
        _feeder_stats_cache[meter_code] = (time.time(), out)
    return out


def feeder_series(
    cfg: PipelineConfig,
    meter_code: str,
    split: str = "train",
    granularity: str = "day",
    limit_days: int = 120,
) -> dict[str, Any]:
    """Recent per-feeder series for the Feeder Intelligence page (bounded)."""
    if not METER_RE.match(meter_code):
        raise ValueError(f"Invalid METER_CODE format: {meter_code!r}")
    files = [p for p in _split_files(cfg, split) if p.exists()]
    if not files:
        raise FileNotFoundError(f"Split '{split}' unavailable")
    lf = scan_load_survey(
        files,
        columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN],
        meter_codes=[meter_code],
        config=cfg,
    )
    df = lf.sort("INTERVAL_END_TIME").tail(limit_days * 96).collect()
    bucket_expr = (
        (pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)).dt.truncate("1h")
        if granularity == "hour"
        else (pl.col("INTERVAL_END_TIME") - pl.duration(minutes=cfg.interval_minutes)).dt.truncate("1d")
    )
    agg = (
        df.with_columns(bucket_expr.alias("_bucket"))
        .group_by("_bucket")
        .agg(pl.col(TARGET_COLUMN).sum().alias("kwh"), pl.len().alias("n_obs"))
        .sort("_bucket")
    )
    rows = [
        {"bucket": r["_bucket"].isoformat(sep=" "), "kwh": r["kwh"], "n_obs": int(r["n_obs"])}
        for r in agg.iter_rows(named=True)
    ]
    return {"METER_CODE": meter_code, "split": split, "granularity": granularity, "rows": rows}


def cold_start_feeders(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """Identify test-split feeders without historical observations (cached)."""
    from src.data.loader import identify_cold_start_feeders

    cfg = cfg or get_config()
    cache_key = "cold_start_feeders"
    cached = data_cache.get(cache_key)
    if cached is not None:
        return cached
    report = identify_cold_start_feeders(cfg)
    result = {
        "test_meter_count": report.test_meter_count,
        "in_train_count": report.in_train_count,
        "in_val_count": report.in_val_count,
        "in_history_count": report.in_history_count,
        "cold_start_count": report.cold_start_count,
        "unmatched_in_master_count": report.unmatched_in_master_count,
        "cold_start_meters": list(report.cold_start_meters),
    }
    data_cache.set(cache_key, result)
    return result
