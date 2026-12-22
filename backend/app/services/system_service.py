"""System health & environment diagnostics service."""

from __future__ import annotations

import importlib
import platform
import sys
from importlib import metadata
from typing import Any

from backend.app.deps import get_config
from backend.app.services import catalog_service, data_service, forecast_service

CHECKED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "polars",
    "pyarrow",
    "duckdb",
    "scikit-learn",
    "lightgbm",
    "xgboost",
    "catboost",
    "shap",
    "joblib",
    "fastapi",
    "uvicorn",
    "pydantic",
    "matplotlib",
    "sqlalchemy",
    "psycopg",
    "python-dotenv",
    "pyyaml",
]


def _pkg_status(name: str) -> dict[str, Any]:
    entry: dict[str, Any] = {"package": name}
    try:
        entry["installed_version"] = metadata.version(name)
    except metadata.PackageNotFoundError:
        entry["installed_version"] = None
    try:
        mod = importlib.import_module(name)
        entry["importable"] = True
        entry["import_error"] = None
    except Exception as exc:  # noqa: BLE001 - report, don't hide
        entry["importable"] = False
        entry["import_error"] = f"{type(exc).__name__}: {exc}"
    return entry


def system_status() -> dict[str, Any]:
    cfg = get_config()
    data_status = data_service.data_summary(cfg)
    catalog = catalog_service.artifact_status(cfg)
    mgr = forecast_service.get_job_manager()

    datasets_ready = all(
        s.get("available") for s in data_status["splits"].values()
    )
    models = catalog_service.model_catalogue(cfg)["models"]
    available_models = [m["id"] for m in models if m["status"] == "available"]
    unavailable_models = [m["id"] for m in models if m["status"] != "available"]

    last_forecast = next(
        (j for j in mgr.list_jobs(200) if j.get("type") == "forecast" and j.get("status") == "succeeded"),
        None,
    )

    return {
        "service": "GridPulse AI",
        "version": "0.2.0",
        "api_version": "v1",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "data_root": str(cfg.data_root),
        "datasets_ready": datasets_ready,
        "test_keys_match_expected": data_status.get("test_keys_match_expected"),
        "models_available": available_models,
        "models_unavailable": unavailable_models,
        "artifact_counts": {k: len(v) for k, v in catalog["outputs"].items()},
        "artifact_files": len(catalog["artifacts"]),
        "last_successful_forecast": last_forecast,
        "forecasting_engine": {
            "status": "available" if available_models else "unavailable",
            "note": "Baseline models run on demand inside bounded jobs; ML ensembles require Phase 5 artifacts.",
        },
        "phase5b_inference": "disabled (approval-gated)",
    }


def diagnostics() -> dict[str, Any]:
    """Detailed environment diagnostics for the System Health page."""
    cfg = get_config()
    packages = [_pkg_status(p) for p in CHECKED_PACKAGES]
    importable_failures = [p for p in packages if p.get("installed_version") and not p.get("importable")]
    return {
        "python": {"version": sys.version, "implementation": platform.python_implementation()},
        "platform": platform.platform(),
        "processor": platform.processor(),
        "config": {
            "data_root": str(cfg.data_root),
            "artifacts_dir": str(cfg.artifacts_dir),
            "outputs_dir": str(cfg.outputs_dir),
            "target_column": cfg.target_column,
            "interval_minutes": cfg.interval_minutes,
            "expected_test_rows": cfg.expected_test_rows,
            "duckdb_threads": cfg.duckdb_threads,
            "random_seed": cfg.random_seed,
        },
        "packages": packages,
        "import_failures": importable_failures,
        "notes": [
            "xgboost/shap import failures on restricted Windows environments do not block LightGBM-based baselines; the SHAP module falls back to LightGBM native TreeSHAP when a fitted model exists.",
            "Do not bypass Windows Application Control / Code Integrity restrictions; missing native extensions are reported here instead.",
        ],
    }


def recent_jobs(limit: int = 50) -> list[dict[str, Any]]:
    return forecast_service.get_job_manager().list_jobs(limit)
