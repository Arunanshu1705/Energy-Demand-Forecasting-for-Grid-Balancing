# GridPulse AI — Intelligent Energy Forecasting & Grid Balancing

Odisha Energy Innovation Hackathon 2027 | Problem Statement 01

GridPulse AI forecasts 15-minute electricity demand (`Int-kWh-I`) across Odisha 11 kV feeders. This repository contains the shared source, configuration, scripts, tests, and frontend/backend project areas.

## Collaborating through GitHub

Clone the repository and work on a feature branch. Commit and push source code, tests, configuration, scripts, and documentation. Review changes with pull requests before merging to the shared branch.

```powershell
git clone <github-repository-url>
cd <repository-directory>
```

## Python setup

Python 3.11 or newer is required. From the repository root, create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, invoke `\.venv\Scripts\python.exe` directly without activating the environment.

## Dataset setup

Each teammate must independently obtain their own dataset through the authorized hackathon download process. Do not share, upload, commit, or redistribute the downloaded dataset or any derived data. Dataset files are excluded from Git.

Place the files locally in the configured layout (by default under `data/statement_1/`):

```text
data/statement_1/
├── reference/feeder_master.parquet
├── train/feeder_load_survey/2025-09.parquet ... 2026-07.parquet
├── val/feeder_load_survey/2026-08.parquet
│                            2026-09.parquet
└── test/feeder_load_survey/2026-10.parquet
```

Check the expected directories and essential files after downloading:

```powershell
python scripts/check_data.py
```

For a different local dataset location, set `GRIDPULSE_DATA_ROOT` to its root folder; the `reference`, `train`, `val`, and `test` subdirectories are expected inside it.

## Environment variables

Create a local environment file from the safe template and edit values as needed:

```powershell
Copy-Item .env.example .env
```

`.env` is ignored by Git. Keep passwords and other secrets local; commit updates to `.env.example` only when adding non-secret configuration defaults.

## Tests

Run the test suite from the repository root:

```powershell
python -m pytest
```

## Web application (GridPulse AI dashboard)

The repository includes a complete local web application: a FastAPI backend (`/api/v1`) and a dependency-free single-page frontend served by the backend (no Node.js build step required).

### Architecture

```mermaid
flowchart LR
    subgraph Browser
        SPA[GridPulse SPA<br/>frontend/]
    end
    subgraph FastAPI["backend/app (FastAPI)"]
        API["/api/v1 routers"]
        Jobs["JobManager<br/>(background threads)"]
        Services["data / catalog /<br/>forecast / report services"]
    end
    subgraph Pipeline["src/ (existing Phase 1-5 code)"]
        Loader[data.loader]
        Models[models.baselines]
        Eval[metrics / anomaly_detection]
    end
    Parquet[("data/statement_1/*.parquet")]
    Outputs[("outputs/ reports & job results")]

    SPA -->|fetch /api/v1| API
    API --> Services --> Jobs
    Jobs --> Models
    Services --> Loader --> Parquet
    Services --> Eval
    Jobs --> Outputs
    Services --> Outputs
```

### Start the application (Windows PowerShell)

Terminal 1 — backend + frontend (single process):

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000/> — the SPA is served by FastAPI itself.

For API development with auto-reload:

```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API docs: <http://127.0.0.1:8000/docs>

> **Note on the React scaffold:** the prompt preferred React/Vite, but Node.js is not installed in this environment, so the frontend is implemented as a vanilla-JS SPA (`frontend/index.html` + `frontend/assets/*.js|css`) that requires no build step. It can be migrated to React later without backend changes.

### What the application does

- **Overview** — KPIs computed from the real dataset (feeders, substations, record counts, latest timestamp), grid demand trend, hourly profile, system status.
- **Data Explorer** — dataset catalog, schemas, bounded series queries (hour/day aggregation or capped raw rows), paginated feeder browser. Raw dataset downloads are not exposed.
- **Forecasting Centre** — submits validated forecast jobs to a single-worker background queue. Supports the four Phase 2 baseline models (`prev_week_same_interval`, `prev_28d_same_interval`, `hist_tod_dow_avg`, `feeder_seasonal_profile`) under both protocols:
  - `fixed_origin` (Protocol B): only data strictly before the start time is used — valid for any window including October 2026.
  - `rolling_one_step` (Protocol A): lag features may use actuals inside the window — only inside `val_aug`/`val_sep`, which contain ground truth.
  - Cold-start feeders automatically trigger hierarchical fallback fitted on same-substation/division sibling feeders.
- **Forecast Analysis** — scores completed jobs against actuals (only where ground truth exists) using `src.evaluation.metrics`, plus verified baseline/Phase-5 comparison tables.
- **Model Centre** — model catalogue with real artifact/config status from `configs/phase5.yaml`, `artifacts/`, and pipeline outputs. ML models (LightGBM/XGBoost/CatBoost/ensemble/quantile/cold-start ML) show as *unavailable* until `scripts/run_phase5_experiments.py` produces artifacts.
- **Feeder Intelligence** — per-feeder stats, hourly profile, recent demand, cold-start badge (the 7 known cold-start feeders are detected automatically).
- **Explainability** — serves Phase 5A SHAP outputs when present; otherwise reports unavailability. SHAP = model attribution, not causation.
- **Anomaly Detection** — serves Phase 5A anomaly outputs or runs `detect_feeder_anomalies_pre_cutoff` on demand as a background job. Flags are diagnostic only, not confirmed faults.
- **Reports** — generates JSON/CSV/PDF report bundles under `outputs/reports/api/` (git-ignored) from real results only.
- **System Health** — Python/package diagnostics (including import failures such as the Windows Application Control block on some compiled extensions), dataset/artifact status, recent job log.

### API overview (`/api/v1`)

| Area | Endpoints |
|---|---|
| Health | `GET /health`, `GET /system/status`, `GET /system/diagnostics`, `GET /system/jobs` |
| Data | `GET /data/datasets`, `/data/summary`, `/data/schema`, `/data/feeders`, `/data/feeders/facets`, `/data/feeders/{id}/stats`, `/data/feeders/{id}/series`, `/data/cold-start`, `/data/series`, `/data/trend` |
| Forecast | `POST /forecast/jobs`, `GET /forecast/jobs`, `GET /forecast/jobs/{id}`, `GET .../results`, `GET .../evaluation`, `GET .../export.csv`, `GET /forecast/summary` |
| Models | `GET /models`, `GET /models/{id}`, `GET /models/comparison` |
| Evaluation | `GET /evaluation/summary`, `GET /evaluation/baselines` |
| Explainability | `GET /explainability/global`, `GET /explainability/feeder/{id}` |
| Anomalies | `GET /anomalies`, `POST /anomalies/run` |
| Reports | `POST /reports`, `GET /reports`, `GET /reports/{id}/files/{name}` |

### Known limitations (environment-specific)

- `xgboost`, `catboost`, and `shap` fail to import in the current Windows environment (`KeyError '__reduce_cython__'` / Application Control DLL block). LightGBM works. The System Health page reports this; the SHAP module has a LightGBM-native fallback once a fitted model exists.
- Phase 4/5 experiments have not been run locally (`artifacts/` and `outputs/phase4|5` are empty), so ML ensembles, SHAP reports, and pre-computed anomaly summaries are unavailable until `python scripts/run_phase4_experiments.py` and `python scripts/run_phase5_experiments.py` are executed. The app never trains models automatically.
- `tests/test_phase4_framework.py` and `tests/test_phase5_suite.py` cannot be collected in this environment because `sklearn.metrics` native extensions are blocked by Windows Application Control — a pre-existing restriction, not a code regression.

## Running the project

Run the existing Phase 2 baselines, Phase 3 EDA, and Phase 4 forecasting experiments:

```powershell
python scripts/run_phase2_baselines.py
python scripts/run_phase3_eda.py
python scripts/run_phase4_experiments.py
```

Phase 4 configuration lives in `configs/phase4.yaml`. Reports, charts, predictions, and model outputs are written under `outputs/` (including `outputs/phase4/model_comparison.csv`, `outputs/phase4/feature_ablation.csv`, `outputs/phase4/cold_start_comparison.csv`, and `outputs/phase4/phase4_report.json`), with local model artifacts under `artifacts/phase4/`. The backend and frontend directories contain their respective project notes; consult those READMEs for component-specific setup.

## Git tracking and local files

Git tracks project source (`src/`, `backend/`, `frontend/`), tests, scripts, configuration, dependency manifests, documentation, and `.env.example`. Local `.env` files, virtual environments, caches, the entire `data/` directory, model binaries/artifacts, and generated `outputs/` are ignored. Never force-add hackathon data or derived outputs.
