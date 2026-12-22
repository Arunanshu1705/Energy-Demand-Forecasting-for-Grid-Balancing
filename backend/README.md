# GridPulse AI — Backend (FastAPI)

`backend/app/` implements the versioned REST API (`/api/v1`) and serves the static SPA from `frontend/`.

- `main.py` — app factory, CORS, router wiring, static mount, legacy `/api/*` endpoints.
- `deps.py` — config singleton, TTL caches.
- `schemas.py` — Pydantic request models.
- `services/` — `data_service` (Polars/DuckDB bounded queries), `catalog_service` (models/evaluation/SHAP/anomaly reads from pipeline outputs), `forecast_service` (validated background jobs using `src/models/baselines.py` + `src/evaluation/anomaly_detection.py`), `system_service` (diagnostics), `report_service` (JSON/CSV/PDF exports).
- `routers/` — `health`, `data`, `catalog`, `forecast`, `reports`.

Run: `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` from the repo root with the project venv active. API docs at `/docs`.

Forecast jobs execute the existing Phase 2 baseline models inside a single-worker thread pool; results are written to `outputs/api_jobs/` (git-ignored). ML ensembles remain gated behind Phase 5 artifacts produced by `scripts/run_phase5_experiments.py`.
