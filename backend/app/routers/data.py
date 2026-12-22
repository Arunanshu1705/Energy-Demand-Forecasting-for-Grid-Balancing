"""Dataset exploration endpoints (aggregated, bounded; no raw dumps)."""

from __future__ import annotations

from fastapi import APIRouter, Query

from backend.app.deps import get_config, http_error
from backend.app.services import data_service

router = APIRouter(tags=["data"])


def _cfg():
    return get_config()


@router.get("/data/datasets")
def datasets() -> dict:
    return data_service.dataset_catalog(_cfg())


@router.get("/data/summary")
def summary() -> dict:
    return data_service.data_summary(_cfg())


@router.get("/data/schema")
def schema(split: str = Query(..., description="train|val|val_aug|val_sep|test")) -> dict:
    try:
        return data_service.schema_for_split(_cfg(), split)
    except FileNotFoundError as exc:
        raise http_error(404, str(exc)) from exc
    except ValueError as exc:
        raise http_error(400, str(exc)) from exc


@router.get("/data/feeders")
def feeders(
    search: str | None = None,
    substation: str | None = None,
    division: str | None = None,
    circle: str | None = None,
    cold_start_only: bool = False,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
) -> dict:
    return data_service.list_feeders(
        _cfg(),
        search=search,
        substation=substation,
        division=division,
        circle=circle,
        cold_start_only=cold_start_only,
        page=page,
        page_size=page_size,
    )


@router.get("/data/feeders/facets")
def feeder_facets() -> dict:
    return data_service.feeder_facets(_cfg())


@router.get("/data/feeders/{meter_code}/stats")
def feeder_stats(meter_code: str) -> dict:
    try:
        return data_service.feeder_stats(_cfg(), meter_code)
    except ValueError as exc:
        raise http_error(400, str(exc)) from exc


@router.get("/data/feeders/{meter_code}/series")
def feeder_series(
    meter_code: str,
    split: str = "train",
    granularity: str = "day",
    limit_days: int = Query(120, ge=1, le=400),
) -> dict:
    try:
        return data_service.feeder_series(_cfg(), meter_code, split=split, granularity=granularity, limit_days=limit_days)
    except ValueError as exc:
        raise http_error(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise http_error(404, str(exc)) from exc


@router.get("/data/cold-start")
def cold_start() -> dict:
    return data_service.cold_start_feeders(_cfg())


@router.get("/data/series")
def series(
    split: str = "val_aug",
    meter_codes: str | None = None,
    start: str | None = None,
    end: str | None = None,
    granularity: str = "hour",
) -> dict:
    try:
        return data_service.query_series(
            _cfg(), split=split, meter_codes=meter_codes, start=start, end=end, granularity=granularity
        )
    except ValueError as exc:
        raise http_error(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise http_error(404, str(exc)) from exc


@router.get("/data/trend")
def trend(view: str = "daily") -> dict:
    try:
        return data_service.grid_trend(_cfg(), view=view)
    except ValueError as exc:
        raise http_error(400, str(exc)) from exc
