"""Forecast job endpoints: submit, poll, fetch results, evaluate, export."""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from backend.app.deps import get_config, http_error
from backend.app.schemas import ForecastRequest
from backend.app.services import forecast_service

router = APIRouter(tags=["forecast"])


def _cfg():
    return get_config()


@router.post("/forecast/jobs")
def create_forecast_job(req: ForecastRequest) -> dict:
    try:
        return forecast_service.submit_forecast(
            model_id=req.model,
            protocol=req.protocol,
            start=req.start,
            end=req.end,
            feeder_ids=req.feeder_ids,
        )
    except ValueError as exc:
        raise http_error(400, str(exc)) from exc


@router.get("/forecast/jobs")
def list_forecast_jobs(limit: int = Query(50, ge=1, le=200)) -> dict:
    jobs = forecast_service.get_job_manager().list_jobs(limit)
    return {"jobs": [j for j in jobs if j.get("type") == "forecast"]}


@router.get("/forecast/jobs/{job_id}")
def get_forecast_job(job_id: str) -> dict:
    job = forecast_service.get_job_manager().get(job_id)
    if job is None:
        raise http_error(404, f"Job '{job_id}' not found")
    return {k: job.get(k) for k in ("id", "type", "status", "created_at", "started_at", "finished_at", "progress", "error", "params", "result")}


@router.get("/forecast/jobs/{job_id}/results")
def forecast_job_results(
    job_id: str,
    limit: int = Query(5000, ge=1, le=20000),
    offset: int = Query(0, ge=0),
) -> dict:
    try:
        return forecast_service.forecast_results(_cfg(), job_id, limit=limit, offset=offset)
    except KeyError as exc:
        raise http_error(404, str(exc)) from exc
    except FileNotFoundError as exc:
        raise http_error(404, str(exc)) from exc


@router.get("/forecast/jobs/{job_id}/evaluation")
def forecast_job_evaluation(job_id: str) -> dict:
    try:
        return forecast_service.evaluate_forecast_job(_cfg(), job_id)
    except KeyError as exc:
        raise http_error(404, str(exc)) from exc
    except RuntimeError as exc:
        raise http_error(409, str(exc)) from exc


@router.get("/forecast/jobs/{job_id}/export.csv")
def forecast_job_export(job_id: str) -> FileResponse:
    try:
        path = forecast_service.forecast_csv_path(_cfg(), job_id)
    except KeyError as exc:
        raise http_error(404, str(exc)) from exc
    except (RuntimeError, FileNotFoundError) as exc:
        raise http_error(409, str(exc)) from exc
    return FileResponse(path, media_type="text/csv", filename=f"gridpulse_forecast_{job_id}.csv")


@router.get("/forecast/summary")
def forecast_summary() -> dict:
    jobs = forecast_service.get_job_manager().list_jobs(200)
    fc = [j for j in jobs if j.get("type") == "forecast"]
    succeeded = [j for j in fc if j.get("status") == "succeeded"]
    return {
        "total_jobs": len(fc),
        "succeeded": len(succeeded),
        "running": len([j for j in fc if j.get("status") == "running"]),
        "failed": len([j for j in fc if j.get("status") == "failed"]),
        "latest": succeeded[0] if succeeded else None,
    }
