"""Pydantic request/response schemas for the GridPulse AI API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ForecastRequest(BaseModel):
    model: Literal[
        "prev_week_same_interval",
        "prev_28d_same_interval",
        "hist_tod_dow_avg",
        "feeder_seasonal_profile",
    ] = Field(description="Baseline model identifier (ML models require Phase 5 artifacts).")
    protocol: Literal["fixed_origin", "rolling_one_step"] = Field(
        description="fixed_origin = Protocol B month-ahead; rolling_one_step = Protocol A (validation splits only)."
    )
    start: str = Field(description="Forecast window start, ISO datetime (naive IST), e.g. 2026-10-01 00:00:00")
    end: str = Field(description="Forecast window end (exclusive), ISO datetime")
    feeder_ids: list[str] = Field(min_length=1, max_length=25, description="1-25 METER_CODE values")

    @field_validator("feeder_ids")
    @classmethod
    def _check_feeders(cls, v: list[str]) -> list[str]:
        import re

        for m in v:
            if not re.match(r"^[A-Za-z0-9_\-]{1,64}$", m):
                raise ValueError(f"Invalid METER_CODE format: {m!r}")
        return v


class AnomalyRunRequest(BaseModel):
    cutoff: str | None = Field(default=None, description="ISO datetime; defaults to latest observed timestamp")


class ReportRequest(BaseModel):
    kind: Literal["forecast_summary", "evaluation_summary", "system_snapshot"]
    job_id: str | None = Field(default=None, description="Required for forecast_summary")


class SeriesQuery(BaseModel):
    split: str = "val_aug"
    meter_codes: str | None = None
    start: str | None = None
    end: str | None = None
    granularity: Literal["raw", "hour", "day"] = "hour"
