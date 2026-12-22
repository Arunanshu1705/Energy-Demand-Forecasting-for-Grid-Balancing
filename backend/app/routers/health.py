"""Health, system status, and diagnostics endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services import forecast_service, system_service

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "GridPulse AI", "api": "v1"}


@router.get("/system/status")
def system_status() -> dict:
    return system_service.system_status()


@router.get("/system/diagnostics")
def diagnostics() -> dict:
    return system_service.diagnostics()


@router.get("/system/jobs")
def system_jobs(limit: int = 50) -> dict:
    return {"jobs": forecast_service.get_job_manager().list_jobs(min(max(1, limit), 200))}
