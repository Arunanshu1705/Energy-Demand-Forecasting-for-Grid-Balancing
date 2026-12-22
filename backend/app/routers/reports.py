"""Report generation and controlled download endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from backend.app.deps import http_error
from backend.app.schemas import ReportRequest
from backend.app.services import report_service

router = APIRouter(tags=["reports"])


@router.post("/reports")
def create_report(req: ReportRequest) -> dict:
    try:
        return report_service.generate_report(req.kind, req.job_id)
    except KeyError as exc:
        raise http_error(404, str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise http_error(400, str(exc)) from exc


@router.get("/reports")
def list_reports() -> dict:
    return {"reports": report_service.list_reports()}


@router.get("/reports/{report_id}/files/{filename}")
def download_report_file(report_id: str, filename: str) -> FileResponse:
    try:
        path = report_service.report_file_path(report_id, filename)
    except (ValueError, FileNotFoundError) as exc:
        raise http_error(404, str(exc)) from exc
    media = "application/pdf" if filename.endswith(".pdf") else "application/json" if filename.endswith(".json") else "text/csv"
    return FileResponse(path, media_type=media, filename=filename)
