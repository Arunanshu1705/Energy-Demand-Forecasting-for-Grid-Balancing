"""API v1 tests: health, data catalog, validation, forecast job lifecycle, reports.

Heavy dataset scans are exercised through the real pipeline on tiny bounded
windows only; no inference is mocked.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)

# A feeder verified to have training history (from train/2026-07.parquet).
KNOWN_FEEDER = "XXX105277"
# One of the seven documented cold-start feeders.
COLD_FEEDER = "XXX104380"


def _wait_job(job_id: str, timeout_s: int = 240) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        job = client.get(f"/api/v1/forecast/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(2)
    raise TimeoutError(f"Job {job_id} did not finish in {timeout_s}s")


# ---------- health & system ----------

def test_health():
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_legacy_health_and_data_status():
    assert client.get("/api/health").status_code == 200
    r = client.get("/api/data-status")
    assert r.status_code == 200
    assert any(i["available"] for i in r.json()["items"])


def test_system_status():
    r = client.get("/api/v1/system/status")
    assert r.status_code == 200
    body = r.json()
    for key in ("service", "datasets_ready", "models_available", "forecasting_engine"):
        assert key in body


def test_diagnostics_reports_import_failures():
    r = client.get("/api/v1/system/diagnostics")
    assert r.status_code == 200
    body = r.json()
    assert "packages" in body and "python" in body
    names = {p["package"] for p in body["packages"]}
    assert {"numpy", "polars", "fastapi", "lightgbm"} <= names


# ---------- data ----------

def test_data_summary():
    r = client.get("/api/v1/data/summary")
    assert r.status_code == 200
    body = r.json()
    assert body["master"]["distinct_meters"] > 1000
    assert body["splits"]["test"]["row_count"] == body["expected_test_rows"]
    assert body["test_keys_match_expected"] is True


def test_dataset_catalog():
    r = client.get("/api/v1/data/datasets")
    assert r.status_code == 200
    kinds = {d["kind"] for d in r.json()["datasets"]}
    assert {"reference", "train", "val", "test"} <= kinds
    assert all(d["available"] for d in r.json()["datasets"] if d["kind"] in ("reference", "test"))


def test_schema_and_series_validation():
    assert client.get("/api/v1/data/schema?split=test").status_code == 200
    assert client.get("/api/v1/data/schema?split=bogus").status_code == 400
    # test split has no target column -> series must be rejected
    assert client.get("/api/v1/data/series?split=test").status_code == 400
    assert client.get("/api/v1/data/series?granularity=bogus").status_code == 400


def test_series_bounded_query():
    r = client.get(
        "/api/v1/data/series?split=val_aug&granularity=day"
        f"&meter_codes={KNOWN_FEEDER}&start=2026-08-10&end=2026-08-12"
    )
    assert r.status_code == 200
    body = r.json()
    assert body["granularity"] == "day"
    assert body["row_count"] <= 10


def test_feeders_pagination_and_facets():
    r = client.get("/api/v1/data/feeders?page=1&page_size=5")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] > 1000 and len(body["feeders"]) == 5
    facets = client.get("/api/v1/data/feeders/facets").json()
    assert facets["substations"] and facets["circles"]


def test_feeder_stats_and_cold_start():
    stats = client.get(f"/api/v1/data/feeders/{KNOWN_FEEDER}/stats")
    assert stats.status_code == 200
    assert stats.json()["n_obs"] > 0
    cold = client.get("/api/v1/data/cold-start").json()
    assert COLD_FEEDER in cold["cold_start_meters"]
    assert cold["cold_start_count"] == 7


# ---------- models & evaluation ----------

def test_model_catalogue():
    r = client.get("/api/v1/models")
    assert r.status_code == 200
    models = {m["id"]: m for m in r.json()["models"]}
    for base in ("prev_week_same_interval", "prev_28d_same_interval", "hist_tod_dow_avg", "feeder_seasonal_profile"):
        assert models[base]["status"] == "available"
    # ML models may be available only if artifacts exist; structure must be consistent.
    for m in models.values():
        assert m["status"] in ("available", "unavailable")


def test_evaluation_summary_has_phase2_baselines():
    r = client.get("/api/v1/evaluation/summary")
    assert r.status_code == 200
    body = r.json()
    assert body["baselines"], "Phase 2 baseline report should be readable"
    assert all("wape" in b for b in body["baselines"])


# ---------- forecast jobs ----------

def test_forecast_validation_errors():
    base = {"protocol": "fixed_origin", "start": "2026-08-15 00:00:00", "end": "2026-08-15 02:00:00", "feeder_ids": [KNOWN_FEEDER]}
    assert client.post("/api/v1/forecast/jobs", json={**base, "model": "xgb_direct"}).status_code == 422
    # rolling one-step outside validation months must be rejected
    r = client.post("/api/v1/forecast/jobs", json={**base, "model": "prev_week_same_interval", "protocol": "rolling_one_step", "start": "2026-10-01 00:00:00", "end": "2026-10-01 02:00:00"})
    assert r.status_code == 400
    # horizon limit
    r = client.post("/api/v1/forecast/jobs", json={**base, "model": "prev_week_same_interval", "end": "2027-01-01 00:00:00"})
    assert r.status_code == 400
    # unknown feeder
    r = client.post("/api/v1/forecast/jobs", json={**base, "model": "prev_week_same_interval", "feeder_ids": ["NOPE123"]})
    assert r.status_code == 200  # async job -> will fail with clear error
    job = _wait_job(r.json()["id"], timeout_s=60)
    assert job["status"] == "failed"
    assert "Unknown feeder" in job["error"]


def test_forecast_job_lifecycle_and_results():
    r = client.post("/api/v1/forecast/jobs", json={
        "model": "feeder_seasonal_profile",
        "protocol": "fixed_origin",
        "start": "2026-08-15 00:00:00",
        "end": "2026-08-15 02:00:00",
        "feeder_ids": [KNOWN_FEEDER],
    })
    assert r.status_code == 200
    job = _wait_job(r.json()["id"])
    assert job["status"] == "succeeded", job.get("error")
    assert job["result"]["n_rows"] == 8  # 2h * 4 intervals/h * 1 feeder

    res = client.get(f"/api/v1/forecast/jobs/{job['id']}/results").json()
    assert res["row_count"] == 8
    assert set(res["rows"][0]) == {"METER_CODE", "INTERVAL_END_TIME", "pred_kwh_import"}
    assert all(row["pred_kwh_import"] >= 0 for row in res["rows"])

    ev = client.get(f"/api/v1/forecast/jobs/{job['id']}/evaluation").json()
    assert ev["available"] is True
    assert {"wape", "mae", "rmse", "bias"} <= set(ev["metrics"])

    # CSV export
    csv = client.get(f"/api/v1/forecast/jobs/{job['id']}/export.csv")
    assert csv.status_code == 200
    assert "pred_kwh_import" in csv.text


def test_forecast_cold_start_feeder():
    r = client.post("/api/v1/forecast/jobs", json={
        "model": "feeder_seasonal_profile",
        "protocol": "fixed_origin",
        "start": "2026-08-15 00:00:00",
        "end": "2026-08-15 01:00:00",
        "feeder_ids": [COLD_FEEDER],
    })
    job = _wait_job(r.json()["id"])
    assert job["status"] == "succeeded", job.get("error")
    assert COLD_FEEDER in job["result"]["cold_start_feeders"]
    assert job["result"]["n_rows"] == 4


def test_october_forecast_has_no_accuracy():
    r = client.post("/api/v1/forecast/jobs", json={
        "model": "prev_week_same_interval",
        "protocol": "fixed_origin",
        "start": "2026-10-01 00:00:00",
        "end": "2026-10-01 01:00:00",
        "feeder_ids": [KNOWN_FEEDER],
    })
    job = _wait_job(r.json()["id"])
    assert job["status"] == "succeeded", job.get("error")
    ev = client.get(f"/api/v1/forecast/jobs/{job['id']}/evaluation").json()
    assert ev["available"] is False
    assert "test-key" in ev["reason"] or "ground-truth" in ev["reason"]


# ---------- explainability / anomalies / reports ----------

def test_explainability_endpoint_contract():
    r = client.get("/api/v1/explainability/global")
    assert r.status_code == 200
    body = r.json()
    assert "available" in body  # False until Phase 5A runs; True with real SHAP output
    if body["available"]:
        assert "disclaimer" in body


def test_anomalies_endpoint_contract():
    r = client.get("/api/v1/anomalies?page=1&page_size=10")
    assert r.status_code == 200
    assert "available" in r.json()


def test_reports():
    r = client.post("/api/v1/reports", json={"kind": "evaluation_summary"})
    assert r.status_code == 200
    manifest = r.json()
    assert manifest["id"]
    for f in manifest["files"]:
        dl = client.get(f"/api/v1/reports/{manifest['id']}/files/{f}")
        assert dl.status_code == 200, f
    # path traversal must be rejected
    assert client.get(f"/api/v1/reports/{manifest['id']}/files/..%2F..%2Fsecret").status_code in (400, 404, 422)


def test_report_requires_job_for_forecast():
    r = client.post("/api/v1/reports", json={"kind": "forecast_summary"})
    assert r.status_code == 400


# ---------- stabilization additions ----------

def test_feeder_search_matches_metadata_fields():
    """search= should match METER_CODE, substation, division and circle."""
    r = client.get("/api/v1/data/feeders?search=MALIPADA&page_size=5")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] > 0
    assert all("MALIPADA" in (f.get("substation") or "") for f in body["feeders"])


def test_series_raw_granularity_contract():
    """Raw queries return granularity='15m' (frontend contract)."""
    r = client.get(
        "/api/v1/data/series?split=val_aug&granularity=raw"
        f"&meter_codes={KNOWN_FEEDER}&start=2026-08-10&end=2026-08-10"
    )
    assert r.status_code == 200
    body = r.json()
    assert body["granularity"] == "15m"
    if body["rows"]:
        assert set(body["rows"][0]) == {"METER_CODE", "INTERVAL_END_TIME", "kwh"}


def test_failed_job_error_is_sanitized():
    """Job errors must not leak absolute filesystem paths."""
    r = client.post("/api/v1/forecast/jobs", json={
        "model": "prev_week_same_interval",
        "protocol": "fixed_origin",
        "start": "2026-08-15 00:00:00",
        "end": "2026-08-15 01:00:00",
        "feeder_ids": ["NOPE123"],
    })
    job = _wait_job(r.json()["id"], timeout_s=60)
    assert job["status"] == "failed"
    assert "Unknown feeder" in job["error"]
    assert "D:\\" not in job["error"]
    assert "Energy Demand Forecasting" not in job["error"]


def test_system_status_separates_core_and_optional():
    """Core status must be healthy even when optional ML deps fail to import."""
    r = client.get("/api/v1/system/status")
    assert r.status_code == 200
    body = r.json()
    assert body["datasets_ready"] is True
    assert len(body["models_available"]) >= 4  # baselines always available
    diag = client.get("/api/v1/system/diagnostics").json()
    assert isinstance(diag["import_failures"], list)
    assert all("package" in f for f in diag["import_failures"])
