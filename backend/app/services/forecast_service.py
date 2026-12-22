"""Forecast job service: validated, background execution of existing pipeline models.

Only capabilities that exist in `src/` are exposed:
  - Phase 2 baseline models (fit on-the-fly inside a bounded job).
  - On-demand pre-cutoff anomaly detection via src.evaluation.anomaly_detection.

ML models (LightGBM/XGBoost/CatBoost/ensemble/quantile) require trained artifacts
under artifacts/ which are produced by scripts/run_phase5_experiments.py; they are
reported as unavailable until those artifacts exist. Nothing is trained or
fabricated by this service.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import polars as pl

from src.data.loader import TARGET_COLUMN, load_feeder_master, load_split_joined, scan_load_survey
from src.evaluation.anomaly_detection import detect_feeder_anomalies_pre_cutoff
from src.evaluation.metrics import evaluate_predictions
from src.models.baselines import (
    BaseBaselineModel,
    FeederSeasonalProfileBaseline,
    HistoricalTodDowBaseline,
    Previous28DayBaseline,
    PreviousWeekBaseline,
)
from src.utils.config import PipelineConfig
from src.utils.paths import ensure_dir, ensure_parent_dir

from backend.app.deps import get_config

INTERVAL = timedelta(minutes=15)
MAX_FORECAST_FEEDERS = 25
MAX_FORECAST_DAYS = 92
MAX_FORECAST_ROWS = 250_000
JOB_STORE_DIR = "api_jobs"
ANOMALY_CACHE_DIR = "api_cache"

BASELINE_BUILDERS: dict[str, Callable[[], BaseBaselineModel]] = {
    "prev_week_same_interval": PreviousWeekBaseline,
    "prev_28d_same_interval": Previous28DayBaseline,
    "hist_tod_dow_avg": HistoricalTodDowBaseline,
    "feeder_seasonal_profile": FeederSeasonalProfileBaseline,
}

# Splits that contain actual target values usable for rolling one-step evaluation.
ACTUALS_SPLITS = ("val_aug", "val_sep")


class JobManager:
    """Thread-safe in-memory job registry persisted under outputs/api_jobs/."""

    def __init__(self, store_dir: Path, max_workers: int = 1) -> None:
        self.store_dir = ensure_dir(store_dir)
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="gridpulse-job")
        self._load_persisted()

    def _load_persisted(self) -> None:
        for meta_path in self.store_dir.glob("*.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                jid = meta.get("id")
                if jid:
                    self._jobs[jid] = meta
            except Exception:  # noqa: BLE001
                continue

    def _persist(self, job: dict[str, Any]) -> None:
        try:
            path = self.store_dir / f"{job['id']}.json"
            ensure_parent_dir(path)
            path.write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")
        except Exception:  # noqa: BLE001 - persistence is best-effort
            pass

    def create(self, job_type: str, params: dict[str, Any]) -> dict[str, Any]:
        job = {
            "id": uuid.uuid4().hex[:12],
            "type": job_type,
            "status": "queued",
            "created_at": datetime.now().isoformat(sep=" "),
            "started_at": None,
            "finished_at": None,
            "progress": 0.0,
            "params": params,
            "error": None,
            "warnings": [],
            "result": None,
        }
        with self._lock:
            self._jobs[job["id"]] = job
            self._persist(job)
        return job

    def submit(self, job: dict[str, Any], fn: Callable[[], dict[str, Any]]) -> None:
        def _run() -> None:
            with self._lock:
                job["status"] = "running"
                job["started_at"] = datetime.now().isoformat(sep=" ")
                self._persist(job)
            try:
                result = fn()
                with self._lock:
                    job["status"] = "succeeded"
                    job["result"] = result
                    job["progress"] = 1.0
                    job["finished_at"] = datetime.now().isoformat(sep=" ")
                    self._persist(job)
            except Exception as exc:  # noqa: BLE001 - record job failure
                with self._lock:
                    job["status"] = "failed"
                    job["error"] = _sanitize_error(exc)
                    job["finished_at"] = datetime.now().isoformat(sep=" ")
                    self._persist(job)

        self._executor.submit(_run)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)
            return [
                {k: j.get(k) for k in ("id", "type", "status", "created_at", "started_at", "finished_at", "progress", "error", "params")}
                for j in jobs[:limit]
            ]

    def update_progress(self, job_id: str, progress: float, note: str | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job["progress"] = progress
                if note:
                    job.setdefault("warnings", []).append(note)
                self._persist(job)


_manager: JobManager | None = None
_manager_lock = threading.Lock()


def get_job_manager() -> JobManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            cfg = get_config()
            _manager = JobManager(cfg.outputs_dir / JOB_STORE_DIR, max_workers=1)
        return _manager


def _sanitize_error(exc: BaseException) -> str:
    """User-safe job error: exception type + message with local paths redacted."""
    msg = str(exc)
    try:
        root = str(get_config().repo_root)
        msg = msg.replace(root, "<project>").replace(str(Path.home()), "<home>")
    except Exception:  # noqa: BLE001
        pass
    return f"{type(exc).__name__}: {msg}"[:500]


def _parse_bound(value: str, field: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {field}: {value!r} (expected ISO datetime)") from exc


def _history_files(cfg: PipelineConfig, end_bound: datetime | None = None) -> list[Path]:
    files = sorted(cfg.train_dir.glob("*.parquet")) + sorted(cfg.val_dir.glob("*.parquet"))
    return [p for p in files if p.exists()]


def _actuals_coverage(cfg: PipelineConfig, start: datetime, end: datetime) -> dict[str, Any]:
    """Check whether [start, end) lies fully inside a validation split with actuals."""
    for split in ACTUALS_SPLITS:
        path = cfg.val_aug_path if split == "val_aug" else cfg.val_sep_path
        if not path.exists():
            continue
        lf = pl.scan_parquet(path).select(
            pl.col("INTERVAL_END_TIME").min().alias("mn"),
            pl.col("INTERVAL_END_TIME").max().alias("mx"),
        )
        row = lf.collect().row(0)
        mn, mx = row
        # INTERVAL_END_TIME is interval-END; a target interval ending at `end` is allowed.
        if mn is not None and mx is not None and mn <= start and end <= mx + INTERVAL:
            return {"covered": True, "split": split, "min_ts": mn.isoformat(sep=" "), "max_ts": mx.isoformat(sep=" ")}
    return {"covered": False, "split": None}


def run_forecast_job(
    cfg: PipelineConfig,
    job_id: str,
    model_id: str,
    protocol: str,
    start: datetime,
    end: datetime,
    feeder_ids: list[str],
) -> dict[str, Any]:
    """Execute a bounded baseline forecast inside a background job."""
    mgr = get_job_manager()
    warnings: list[str] = []

    # --- Validation ---
    if model_id not in BASELINE_BUILDERS:
        raise ValueError(f"Unknown or unavailable model '{model_id}'. ML models require Phase 5 artifacts; see GET /api/v1/models.")
    if protocol not in ("fixed_origin", "rolling_one_step"):
        raise ValueError(f"Unknown protocol '{protocol}'")
    if end <= start:
        raise ValueError("end must be after start")
    span = end - start
    if span > timedelta(days=MAX_FORECAST_DAYS):
        raise ValueError(f"Forecast horizon exceeds {MAX_FORECAST_DAYS} days")
    if not feeder_ids:
        raise ValueError("At least one feeder is required")
    if len(feeder_ids) > MAX_FORECAST_FEEDERS:
        raise ValueError(f"At most {MAX_FORECAST_FEEDERS} feeders per forecast job")
    n_steps = int(span / INTERVAL)
    if n_steps * len(feeder_ids) > MAX_FORECAST_ROWS:
        raise ValueError(f"Forecast would produce > {MAX_FORECAST_ROWS} rows; reduce feeders or horizon")

    master = load_feeder_master(cfg)
    known = set(master["METER_CODE"].to_list())
    unknown = [m for m in feeder_ids if m not in known]
    if unknown:
        raise ValueError(f"Unknown feeder IDs (not in feeder_master): {unknown[:10]}")
    feeder_ids = sorted(set(feeder_ids))

    # Cold-start indicator: feeders with no history in train/val
    hist_probe = scan_load_survey(
        _history_files(cfg),
        columns=["METER_CODE"],
        meter_codes=feeder_ids,
        config=cfg,
    )
    hist_meters = set(hist_probe.select(pl.col("METER_CODE").unique()).collect()["METER_CODE"].to_list())
    cold_feeders = [m for m in feeder_ids if m not in hist_meters]
    if cold_feeders:
        warnings.append(f"{len(cold_feeders)} feeder(s) have no historical observations and will use hierarchical cold-start fallback: {cold_feeders}")

    # --- Protocol semantics ---
    # fixed_origin (Protocol B): only data strictly before `start` may influence predictions.
    # rolling_one_step (Protocol A): actuals inside the target window may be used as lags;
    # only allowed when the full target range is covered by a validation split with actuals.
    coverage = _actuals_coverage(cfg, start, end)
    if protocol == "rolling_one_step" and not coverage["covered"]:
        raise ValueError(
            "rolling_one_step requires actual observations for the entire forecast window; "
            "only val_aug (2026-08) and val_sep (2026-09) contain actuals. Use fixed_origin for other periods."
        )

    # Cold-start feeders have no own history; the hierarchical fallback needs
    # sibling-feeder history, so fit profiles on peers from the same
    # substation/division (bounded) in addition to the requested feeders.
    fit_meters = list(feeder_ids)
    if cold_feeders:
        peer_codes = _peer_meters_for_cold_start(master, cold_feeders, exclude=set(feeder_ids), max_peers=40)
        fit_meters = sorted(set(feeder_ids) | set(peer_codes))
        if peer_codes:
            warnings.append(
                f"Fitting cold-start fallback profiles on {len(peer_codes)} sibling feeder(s) from the same substation/division."
            )

    # Models/profiles are always fit strictly before the forecast origin
    # (expanding-window, leakage-free). `fit_bound` is the last allowed history
    # interval-END timestamp, i.e. strictly < start.
    fit_bound = start - INTERVAL
    lag_bound = end if protocol == "rolling_one_step" else fit_bound

    mgr.update_progress(job_id, 0.05, "Loading pre-origin history")
    fit_hist = (
        load_split_joined(
            _history_files(cfg),
            columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN],
            join_master=True,
            sort_chronological=True,
            meter_codes=fit_meters,
            end_time=fit_bound,
            config=cfg,
            lazy=False,
        )
    )
    if fit_hist.is_empty():
        raise ValueError("No historical observations found before the forecast origin for the selected feeders or their peers")

    mgr.update_progress(job_id, 0.3, "Fitting baseline model")
    model: BaseBaselineModel = BASELINE_BUILDERS[model_id]()
    model.fit(fit_hist, interval_minutes=cfg.interval_minutes)
    del fit_hist

    # Lag history for exact-lag baselines: rolling uses actuals through `end`;
    # fixed-origin uses only pre-origin data.
    if isinstance(model, (PreviousWeekBaseline, Previous28DayBaseline)):
        lag_hist = (
            load_split_joined(
                _history_files(cfg),
                columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN],
                join_master=False,
                sort_chronological=True,
                meter_codes=feeder_ids,
                end_time=lag_bound,
                config=cfg,
                lazy=False,
            )
        )
    else:
        lag_hist = None

    mgr.update_progress(job_id, 0.6, "Building forecast grid")
    n_steps = int((end - start) / INTERVAL)
    timestamps = [start + i * INTERVAL for i in range(n_steps)]
    grid = (
        pl.DataFrame({"INTERVAL_END_TIME": timestamps})
        .with_columns(pl.int_range(0, n_steps).alias("_i"))
        .join(
            pl.DataFrame({"METER_CODE": feeder_ids}).with_row_index("_f"),
            how="cross",
        )
        .select(["METER_CODE", "INTERVAL_END_TIME", "_f", "_i"])
        .join(
            master.select(["METER_CODE", "circle", "division", "substation", "multiplying_factor"]).unique(subset=["METER_CODE"]),
            on="METER_CODE",
            how="left",
        )
        .sort(["_f", "_i"])
        .drop(["_f", "_i"])
    )

    mgr.update_progress(job_id, 0.75, "Generating predictions")
    if lag_hist is not None:
        preds = model.predict(
            grid,
            history_df=lag_hist,
            cutoff_time=None if protocol == "rolling_one_step" else start,
            interval_minutes=cfg.interval_minutes,
        )
    else:
        preds = model.predict(grid, interval_minutes=cfg.interval_minutes)

    out_dir = ensure_dir(cfg.outputs_dir / JOB_STORE_DIR)
    out_path = out_dir / f"{job_id}_forecast.parquet"
    preds.write_parquet(out_path)

    summary = _forecast_summary(preds, model_id, protocol, start, end, cold_feeders)
    return {
        "job_id": job_id,
        "model": model_id,
        "model_name": getattr(model, "name", model_id),
        "protocol": protocol,
        "protocol_note": (
            "Fixed-origin (Protocol B): predictions use only data strictly before the forecast origin."
            if protocol == "fixed_origin"
            else "Rolling one-step (Protocol A): lag features may use actual observations inside the forecast window (validation splits only)."
        ),
        "start": start.isoformat(sep=" "),
        "end": end.isoformat(sep=" "),
        "n_feeders": len(feeder_ids),
        "feeders": feeder_ids,
        "cold_start_feeders": cold_feeders,
        "n_rows": preds.height,
        "output_file": str(out_path),
        "summary": summary,
        "warnings": warnings,
        "exact_lag_coverage_pct": getattr(model, "last_exact_lag_coverage_pct", None),
    }


def _peer_meters_for_cold_start(
    master: pl.DataFrame,
    cold_feeders: list[str],
    exclude: set[str],
    max_peers: int = 40,
) -> list[str]:
    """Pick sibling meters (same substation, then same division) for cold-start profile fitting."""
    cold_rows = master.filter(pl.col("METER_CODE").is_in(cold_feeders))
    if cold_rows.is_empty():
        return []
    subs = set(cold_rows["substation"].to_list())
    divs = set(cold_rows["division"].to_list())

    peers = (
        master.filter(pl.col("substation").is_in(list(subs)) & ~pl.col("METER_CODE").is_in(list(exclude)))
        .sort("METER_CODE")["METER_CODE"]
        .to_list()
    )
    if len(peers) < 5:
        extra = (
            master.filter(pl.col("division").is_in(list(divs)) & ~pl.col("METER_CODE").is_in(list(exclude) + peers))
            .sort("METER_CODE")["METER_CODE"]
            .to_list()
        )
        peers = peers + extra
    return peers[:max_peers]


def _forecast_summary(
    preds: pl.DataFrame,
    model_id: str,
    protocol: str,
    start: datetime,
    end: datetime,
    cold_feeders: list[str],
) -> dict[str, Any]:
    per_feeder = (
        preds.group_by("METER_CODE")
        .agg(
            pl.col("pred_kwh_import").sum().alias("total_kwh"),
            pl.col("pred_kwh_import").mean().alias("mean_kwh"),
            pl.col("pred_kwh_import").max().alias("peak_kwh"),
            pl.len().alias("n_intervals"),
        )
        .sort("total_kwh", descending=True)
    )
    hourly = (
        preds.with_columns(
            ((pl.col("INTERVAL_END_TIME") - INTERVAL).dt.hour()).alias("_h")
        )
        .group_by("_h")
        .agg(pl.col("pred_kwh_import").sum().alias("kwh"), pl.len().alias("n"))
        .sort("_h")
    )
    daily = (
        preds.with_columns(
            ((pl.col("INTERVAL_END_TIME") - INTERVAL).dt.truncate("1d")).alias("_d")
        )
        .group_by("_d")
        .agg(pl.col("pred_kwh_import").sum().alias("kwh"), pl.len().alias("n"))
        .sort("_d")
    )
    return {
        "total_predicted_kwh": float(preds["pred_kwh_import"].sum()),
        "mean_pred_kwh": float(preds["pred_kwh_import"].mean()),
        "peak_pred_kwh": float(preds["pred_kwh_import"].max()),
        "per_feeder": per_feeder.head(100).to_dicts(),
        "hourly_profile": hourly.to_dicts(),
        "daily_totals": daily.to_dicts(),
        "n_cold_start_feeders": len(cold_feeders),
    }


def submit_forecast(
    model_id: str,
    protocol: str,
    start: str,
    end: str,
    feeder_ids: list[str],
) -> dict[str, Any]:
    """Validate and queue a forecast job; returns the job record."""
    cfg = get_config()
    mgr = get_job_manager()
    start_dt = _parse_bound(start, "start")
    end_dt = _parse_bound(end, "end")

    # Cheap synchronous pre-validation so obvious errors return HTTP 400
    # instead of an async job failure.
    if model_id not in BASELINE_BUILDERS:
        raise ValueError(f"Unknown or unavailable model '{model_id}'.")
    if protocol not in ("fixed_origin", "rolling_one_step"):
        raise ValueError(f"Unknown protocol '{protocol}'")
    if end_dt <= start_dt:
        raise ValueError("end must be after start")
    if end_dt - start_dt > timedelta(days=MAX_FORECAST_DAYS):
        raise ValueError(f"Forecast horizon exceeds {MAX_FORECAST_DAYS} days")
    if not feeder_ids:
        raise ValueError("At least one feeder is required")
    if len(feeder_ids) > MAX_FORECAST_FEEDERS:
        raise ValueError(f"At most {MAX_FORECAST_FEEDERS} feeders per forecast job")
    if protocol == "rolling_one_step" and not _actuals_coverage(cfg, start_dt, end_dt)["covered"]:
        raise ValueError(
            "rolling_one_step requires actual observations for the entire forecast window; "
            "only val_aug (2026-08) and val_sep (2026-09) contain actuals."
        )

    job = mgr.create(
        "forecast",
        {"model": model_id, "protocol": protocol, "start": start, "end": end, "feeders": feeder_ids},
    )
    mgr.submit(
        job,
        lambda: run_forecast_job(cfg, job["id"], model_id, protocol, start_dt, end_dt, feeder_ids),
    )
    return job


def forecast_results(cfg: PipelineConfig, job_id: str, limit: int = 5000, offset: int = 0) -> dict[str, Any]:
    """Return paginated forecast rows plus job metadata."""
    mgr = get_job_manager()
    job = mgr.get(job_id)
    if job is None or job.get("type") != "forecast":
        raise KeyError(f"Forecast job '{job_id}' not found")
    if job["status"] != "succeeded":
        return {"job": _public_job(job), "rows": [], "row_count": 0}

    result = job.get("result") or {}
    out_path = Path(result.get("output_file", ""))
    if not out_path.exists():
        raise FileNotFoundError(f"Forecast output missing: {out_path}")
    df = pl.read_parquet(out_path)
    total = df.height
    limit = min(max(1, limit), 20000)
    offset = max(0, offset)
    page = df.slice(offset, limit)
    rows = [
        {
            "METER_CODE": r["METER_CODE"],
            "INTERVAL_END_TIME": r["INTERVAL_END_TIME"].isoformat(sep=" "),
            "pred_kwh_import": r["pred_kwh_import"],
        }
        for r in page.iter_rows(named=True)
    ]
    return {
        "job": _public_job(job),
        "row_count": total,
        "offset": offset,
        "limit": limit,
        "rows": rows,
    }


def forecast_csv_path(cfg: PipelineConfig, job_id: str) -> Path:
    mgr = get_job_manager()
    job = mgr.get(job_id)
    if job is None or job.get("type") != "forecast":
        raise KeyError(f"Forecast job '{job_id}' not found")
    if job["status"] != "succeeded":
        raise RuntimeError(f"Job '{job_id}' is not complete (status={job['status']})")
    out_path = Path((job.get("result") or {}).get("output_file", ""))
    if not out_path.exists():
        raise FileNotFoundError("Forecast output file missing")
    return out_path


def evaluate_forecast_job(cfg: PipelineConfig, job_id: str) -> dict[str, Any]:
    """Score a completed forecast against actuals when the window is covered by val splits."""
    mgr = get_job_manager()
    job = mgr.get(job_id)
    if job is None or job.get("type") != "forecast":
        raise KeyError(f"Forecast job '{job_id}' not found")
    if job["status"] != "succeeded":
        raise RuntimeError(f"Job '{job_id}' is not complete (status={job['status']})")

    result = job.get("result") or {}
    start = datetime.fromisoformat(result["start"])
    end = datetime.fromisoformat(result["end"])
    coverage = _actuals_coverage(cfg, start, end)
    if not coverage["covered"]:
        return {
            "available": False,
            "reason": "No ground-truth actuals exist for this forecast window. "
            "October 2026 is a test-key split; accuracy is only measurable on val_aug/val_sep windows "
            "or via rolling_one_step jobs inside validation months.",
        }

    split = coverage["split"]
    path = cfg.val_aug_path if split == "val_aug" else cfg.val_sep_path
    preds_path = Path(result["output_file"])
    preds = pl.read_parquet(preds_path)
    actuals = (
        pl.scan_parquet(path)
        .select(["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN])
        .filter(pl.col("INTERVAL_END_TIME") >= start)
        .filter(pl.col("INTERVAL_END_TIME") < end + INTERVAL)
        .collect()
    )
    joined = actuals.join(preds, on=["METER_CODE", "INTERVAL_END_TIME"], how="inner")
    if joined.is_empty():
        return {"available": False, "reason": "No overlapping keys between forecast and actuals"}
    agg, per_feeder = evaluate_predictions(joined)
    return {
        "available": True,
        "split": split,
        "coverage": coverage,
        "metrics": agg.to_dict(),
        "n_joined_rows": joined.height,
        "per_feeder_head": per_feeder.sort("wape", descending=True, nulls_last=True).head(50).to_dicts(),
        "note": "Metrics computed with src.evaluation.metrics.evaluate_predictions on actual vs predicted Int-kWh-I.",
    }


def run_anomaly_scan(cfg: PipelineConfig, cutoff: str | None = None) -> dict[str, Any]:
    """On-demand pre-cutoff anomaly detection using the Phase 5A implementation."""
    mgr = get_job_manager()
    cutoff_dt = _parse_bound(cutoff, "cutoff") if cutoff else None

    files = _history_files(cfg)
    if cutoff_dt is None:
        # Latest observed timestamp across train+val
        lf = scan_load_survey(files, columns=["INTERVAL_END_TIME"], config=cfg)
        cutoff_dt = lf.select(pl.col("INTERVAL_END_TIME").max()).collect().item()
        if cutoff_dt is None:
            raise ValueError("No historical data available for anomaly scan")

    history = scan_load_survey(files, columns=["METER_CODE", "INTERVAL_END_TIME", TARGET_COLUMN], config=cfg)
    result_df = detect_feeder_anomalies_pre_cutoff(
        history=history,
        cutoff_time=cutoff_dt,
        interval_minutes=cfg.interval_minutes,
    )
    cache_dir = ensure_dir(cfg.outputs_dir / ANOMALY_CACHE_DIR)
    stamp = cutoff_dt.strftime("%Y%m%dT%H%M%S")
    out_path = cache_dir / f"anomaly_scan_{stamp}.csv"
    result_df.write_csv(out_path)
    latest_path = cache_dir / "anomaly_scan_latest.json"
    latest_path.write_text(
        json.dumps({"cutoff": cutoff_dt.isoformat(sep=" "), "csv": str(out_path), "rows": result_df.height}, indent=2),
        encoding="utf-8",
    )
    flagged = int(result_df.filter(pl.col("is_anomalous_feeder") == 1).height) if result_df.height else 0
    return {
        "cutoff": cutoff_dt.isoformat(sep=" "),
        "output_csv": str(out_path),
        "total_feeders": result_df.height,
        "flagged_feeders": flagged,
        "flagged_pct": round(flagged * 100.0 / max(result_df.height, 1), 2),
        "note": "Diagnostic flags only; not confirmed electrical faults.",
    }


def submit_anomaly_scan(cutoff: str | None = None) -> dict[str, Any]:
    cfg = get_config()
    mgr = get_job_manager()
    job = mgr.create("anomaly_scan", {"cutoff": cutoff})
    mgr.submit(job, lambda: run_anomaly_scan(cfg, cutoff))
    return job


def latest_anomaly_scan(cfg: PipelineConfig) -> dict[str, Any] | None:
    latest = cfg.outputs_dir / ANOMALY_CACHE_DIR / "anomaly_scan_latest.json"
    if not latest.exists():
        return None
    try:
        meta = json.loads(latest.read_text(encoding="utf-8"))
        csv_path = Path(meta["csv"])
        if csv_path.exists():
            df = pl.read_csv(csv_path)
            meta["feeders"] = df.head(5000).to_dicts()
            meta["n_rows"] = df.height
        return meta
    except Exception:  # noqa: BLE001
        return None


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    return {k: job.get(k) for k in ("id", "type", "status", "created_at", "started_at", "finished_at", "progress", "error", "params", "result")}
