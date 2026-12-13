# GridPulse AI — Intelligent Energy Forecasting & Grid Balancing Platform

**Odisha Energy Innovation Hackathon 2027 | Problem Statement 01**

GridPulse AI forecasts 15-minute electricity demand (`Int-kWh-I`) across ~1,435 11 kV feeders in Odisha (TPCODL) for October 2026 using leakage-safe time-series engineering, gradient-boosted models, anomaly detection, and SHAP explainability.

---

## Project Structure

```text
├── backend/              # FastAPI backend (Phase 7)
├── frontend/             # React + Vite + Tailwind + Recharts UI (Phase 8)
├── src/
│   ├── data/             # Polars/DuckDB Parquet loaders & validators
│   ├── features/         # Leakage-safe calendar, lag, rolling & profile features
│   ├── models/           # Baseline & ML forecasting models
│   ├── evaluation/       # WAPE/MAE/RMSE/Bias & chronological split checks
│   ├── pipelines/        # End-to-end validation, training & inference workflows
│   └── utils/            # Config loader & logging
├── configs/              # pipeline.yaml configuration
├── scripts/              # CLI entry points
├── tests/                # Automated pytest suite
├── artifacts/            # Local model artifacts (gitignored)
└── outputs/              # Local predictions & evaluation reports (gitignored)
```

---

## Data Handling Rules

- Raw dataset resides locally under `data/statement_1/` and is **never** committed or modified.
- `Int-kWh-I` is modeled on its original scale (`apply_multiplying_factor: false`).
- Missing intervals are preserved as gaps (`null` lags), never blindly filled with zeros.
- Validation splits `2026-08.parquet` (complete) and `2026-09.parquet` (incomplete source batch) are evaluated separately.
- Cold-start feeders (7 test meters with no train/val history) are supported via hierarchical `substation -> division -> circle -> global` profiles.

---

## Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

---

## Running Phase 2 Verification

### 1. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

### 2. Run Data Validation & Baseline Benchmarks (Aug & Sep 2026)

```powershell
.\.venv\Scripts\python.exe scripts/run_phase2_baselines.py
```

Outputs are written locally to `outputs/phase2/phase2_baseline_report.json` and per-feeder evaluation Parquet files.

### 3. Run Phase 3 EDA, Distribution-Shift & Feature Diagnostics

```powershell
.\.venv\Scripts\python.exe scripts/run_phase3_eda.py
```

Generates diagnostic tables, charts (`outputs/phase3/*.png`), and `outputs/phase3/phase3_report.json` without modifying Phase 2 outputs or raw data.
