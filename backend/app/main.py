"""GridPulse AI — FastAPI backend.

Serves the versioned /api/v1 REST API and the static single-page frontend
located in frontend/ (no build step required).
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.utils.config import load_config

from backend.app.routers import catalog, data, forecast, health, reports

app = FastAPI(
    title="GridPulse AI",
    version="0.2.0",
    description="Intelligent 15-minute energy demand forecasting for Odisha's distribution grid (Odisha Energy Innovation Hackathon 2027 — PS01).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

API_PREFIX = "/api/v1"
for module in (health, data, catalog, forecast, reports):
    app.include_router(module.router, prefix=API_PREFIX)


# --- Backward-compatible legacy endpoints (kept for existing dashboard/tests) ---

@app.get("/api/health")
def legacy_health() -> dict[str, str]:
    return {"status": "ok", "service": "GridPulse AI"}


@app.get("/api/data-status")
def legacy_data_status() -> dict[str, object]:
    cfg = load_config()
    paths = {
        "feeder master": cfg.reference_file,
        "training data": cfg.train_dir,
        "August validation": cfg.val_aug_path,
        "September validation": cfg.val_sep_path,
        "October test keys": cfg.test_path,
    }
    return {
        "data_root": str(cfg.data_root),
        "items": [
            {"name": name, "path": str(path), "available": path.exists()}
            for name, path in paths.items()
        ],
    }


# --- Static SPA ---

_FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(_FRONTEND_DIR / "index.html")


if _FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=_FRONTEND_DIR / "assets"), name="assets")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):  # noqa: ANN001, ANN202
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})
