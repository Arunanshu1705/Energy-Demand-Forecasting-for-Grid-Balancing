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
