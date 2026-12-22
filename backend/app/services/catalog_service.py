"""Catalog service: models, evaluation results, explainability, anomalies, artifacts.

Reads only verified on-disk pipeline outputs (outputs/, artifacts/, configs/).
Nothing is fabricated: when a Phase 4/5 artifact is absent the API reports it
as unavailable with the command needed to produce it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from src.utils.config import PipelineConfig
from src.utils.paths import PROJECT_ROOT

from backend.app.deps import get_config

PHASE5_RUN_COMMAND = "python scripts/run_phase5_experiments.py"
PHASE4_RUN_COMMAND = "python scripts/run_phase4_experiments.py"

BASELINE_MODELS: list[dict[str, Any]] = [
    {
        "id": "prev_week_same_interval",
        "name": "Previous Week Same Interval",
        "algorithm": "Exact-lag baseline (lag 672 = 7 days) with hierarchical cold-start fallback",
        "kind": "baseline",
        "protocols": ["fixed_origin", "rolling_one_step"],
        "source": "src/models/baselines.py::PreviousWeekBaseline",
    },
    {
        "id": "prev_28d_same_interval",
        "name": "Previous 28-Day Same Interval",
        "algorithm": "Exact-lag baseline (lag 2688 = 28 days) with hierarchical cold-start fallback",
        "kind": "baseline",
        "protocols": ["fixed_origin", "rolling_one_step"],
        "source": "src/models/baselines.py::Previous28DayBaseline",
    },
    {
        "id": "hist_tod_dow_avg",
        "name": "Historical Time-of-Day / Day-of-Week Average",
        "algorithm": "Hierarchical slot + day-of-week profile average",
        "kind": "baseline",
        "protocols": ["fixed_origin", "rolling_one_step"],
        "source": "src/models/baselines.py::HistoricalTodDowBaseline",
    },
    {
        "id": "feeder_seasonal_profile",
        "name": "Feeder Seasonal Profile",
        "algorithm": "Feeder x season x 15-min slot x weekend profile with hierarchy fallback",
        "kind": "baseline",
        "protocols": ["fixed_origin", "rolling_one_step"],
        "source": "src/models/baselines.py::FeederSeasonalProfileBaseline",
    },
]

ML_MODEL_DEFS: list[dict[str, Any]] = [
    {
        "id": "lgbm_direct",
        "name": "LightGBM Direct (Huber/L1 objective)",
        "algorithm": "LightGBM gradient boosting, direct multi-horizon features",
        "kind": "ml",
        "artifact_globs": ["phase5/final_lgbm_*.joblib", "phase5/*lgbm*.joblib"],
        "config_section": "phase5.base_lgbm_params + phase5.objectives",
    },
    {
        "id": "xgb_direct",
        "name": "XGBoost Direct",
        "algorithm": "XGBoost gradient boosting (reg:absoluteerror)",
        "kind": "ml",
        "artifact_globs": ["phase5/final_xgb_*.joblib", "phase5/*xgb*.joblib"],
        "config_section": "phase5.base_xgb_params",
    },
    {
        "id": "catboost_direct",
        "name": "CatBoost Direct",
        "algorithm": "CatBoost gradient boosting (MAE loss)",
        "kind": "ml",
        "artifact_globs": ["phase5/final_catboost_*.joblib", "phase5/*catboost*.joblib"],
        "config_section": "phase5.base_catboost_params",
    },
    {
        "id": "lgbm_day_ahead_recursive",
        "name": "LightGBM Day-Ahead Recursive",
        "algorithm": "LightGBM with recursive 15-min lag propagation",
        "kind": "ml",
        "artifact_globs": ["phase5/final_lgbm_day_ahead_recursive*.joblib"],
        "config_section": "phase5.base_lgbm_params + day_ahead_lags",
    },
    {
        "id": "oof_ensemble",
        "name": "Phase 5 OOF-Optimized Ensemble",
        "algorithm": "Convex WAPE-weighted blend of direct ML + seasonal components",
        "kind": "ensemble",
        "artifact_globs": ["phase5/phase5_selection_manifest.json"],
        "config_section": "phase5.ensemble + phase5_selection_manifest.json",
    },
    {
        "id": "quantile_interval",
        "name": "Quantile Interval Model (P10/P50/P90)",
        "algorithm": "LightGBM quantile regression + split-conformal calibration",
        "kind": "ml",
        "artifact_globs": ["phase5/quantile_lgbm_p10_p50_p90.joblib"],
        "config_section": "phase5.uncertainty",
    },
    {
        "id": "lgbm_cold_start",
        "name": "Cold-Start LightGBM",
        "algorithm": "LightGBM on hierarchy/metadata features only (no feeder history)",
        "kind": "ml",
        "artifact_globs": ["phase5/lgbm_cold_start_*.joblib"],
        "config_section": "src/models/cold_start.py + phase5.cold_start",
    },
]


def _read_json(path: Path) -> Any | None:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return None


def _read_csv_records(path: Path, limit: int = 5000) -> list[dict[str, Any]]:
    try:
        if path.exists():
            df = pl.read_csv(path)
            return df.head(limit).to_dicts()
    except Exception:  # noqa: BLE001
        return []
    return []


def _phase5_config() -> dict[str, Any]:
    cfg_path = PROJECT_ROOT / "configs" / "phase5.yaml"
    try:
        with cfg_path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh).get("phase5", {})
    except Exception:  # noqa: BLE001
        return {}


def _find_artifacts(cfg: PipelineConfig, patterns: list[str]) -> list[str]:
    found: list[str] = []
    for pat in patterns:
        for p in cfg.artifacts_dir.glob(pat):
            found.append(str(p.relative_to(cfg.repo_root)))
    return sorted(set(found))


def model_catalogue(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """List all forecast models/strategies with real artifact & config status."""
    cfg = cfg or get_config()
    p5 = _phase5_config()
    manifest = _read_json(cfg.artifacts_dir / "phase5" / "phase5_selection_manifest.json") or {}
    phase5_report_exists = (cfg.outputs_dir / "phase5" / "phase5_report.json").exists()

    models: list[dict[str, Any]] = []
    for m in BASELINE_MODELS:
        models.append({**m, "status": "available", "artifact": None, "note": "Fits on the fly from historical data inside a forecast job."})

    for m in ML_MODEL_DEFS:
        artifacts = _find_artifacts(cfg, m["artifact_globs"])
        status = "available" if artifacts else "unavailable"
        entry = {
            **m,
            "status": status,
            "artifacts": artifacts,
            "note": (
                "Trained artifact present."
                if artifacts
                else f"No trained artifact found under artifacts/. Run `{PHASE5_RUN_COMMAND}` (Phase 5A) to produce it; Phase 5B inference additionally requires approval."
            ),
        }
        if m["id"] == "oof_ensemble" and manifest:
            entry["ensemble_weights"] = manifest.get("selected_october_ensemble_weights")
            entry["best_objective"] = manifest.get("best_known_feeder_objective")
        models.append(entry)

    return {
        "models": models,
        "phase5_config": {
            "known_feeder_features": p5.get("known_feeder_features"),
            "base_lgbm_params": p5.get("base_lgbm_params"),
            "base_xgb_params": p5.get("base_xgb_params"),
            "base_catboost_params": p5.get("base_catboost_params"),
            "objectives": p5.get("objectives"),
            "ensemble_components": (p5.get("ensemble") or {}).get("components"),
            "uncertainty": p5.get("uncertainty"),
            "cold_start": p5.get("cold_start"),
            "explainability": p5.get("explainability"),
            "toggles": p5.get("toggles"),
            "enable_phase5b_inference": bool((p5.get("toggles") or {}).get("enable_phase5b_inference", False)),
        },
        "selection_manifest": manifest or None,
        "phase5_report_available": phase5_report_exists,
        "training_commands": {
            "phase4": PHASE4_RUN_COMMAND,
            "phase5": PHASE5_RUN_COMMAND,
            "october_inference": "python scripts/run_phase5_october_inference.py (approval-gated)",
        },
    }


def evaluation_summary(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """Verified evaluation metrics from pipeline outputs (Phase 2 + Phase 5 when present)."""
    cfg = cfg or get_config()
    result: dict[str, Any] = {"sources": {}, "baselines": [], "phase5": {}}

    p2 = _read_json(cfg.outputs_dir / "phase2" / "phase2_baseline_report.json")
    if p2:
        result["sources"]["phase2_baseline_report"] = "outputs/phase2/phase2_baseline_report.json"
        result["baselines"] = p2.get("baseline_results", [])
        result["phase2_validation"] = p2.get("validation", {})
    else:
        result["sources"]["phase2_baseline_report"] = None

    p4_dir = cfg.outputs_dir / "phase4"
    p4_files = {
        "model_comparison": p4_dir / "model_comparison.csv",
        "feature_ablation": p4_dir / "feature_ablation.csv",
        "cold_start_comparison": p4_dir / "cold_start_comparison.csv",
        "phase4_report": p4_dir / "phase4_report.json",
    }
    result["phase4"] = {
        "available": any(p.exists() for p in p4_files.values()),
        "files": {k: v.exists() for k, v in p4_files.items()},
        "run_command": PHASE4_RUN_COMMAND,
    }
    if p4_files["model_comparison"].exists():
        result["phase4"]["model_comparison"] = _read_csv_records(p4_files["model_comparison"])

    p5_dir = cfg.outputs_dir / "phase5"
    p5_report = _read_json(p5_dir / "phase5_report.json")
    result["phase5"]["report_available"] = p5_report is not None
    if p5_report:
        result["sources"]["phase5_report"] = "outputs/phase5/phase5_report.json"
        fs = p5_report.get("full_val_sep_models") or []
        result["phase5"]["val_sep_models"] = fs
        result["phase5"]["full_val_sep_oof_ensemble"] = p5_report.get("full_val_sep_oof_ensemble")
        result["phase5"]["final_model_selection"] = p5_report.get("final_model_selection")
        result["phase5"]["runtime_memory"] = p5_report.get("runtime_memory")

    csv_map = {
        "bias_objective_comparison": p5_dir / "bias_objective_comparison.csv",
        "recency_experiment_comparison": p5_dir / "recency_experiment_comparison.csv",
        "ensemble_weight_comparison": p5_dir / "ensemble_weight_comparison.csv",
        "ensemble_oof_scores": p5_dir / "ensemble_oof_scores.csv",
        "cold_start_experiment_comparison": p5_dir / "cold_start_experiment_comparison.csv",
        "interval_metrics": p5_dir / "interval_metrics.csv",
        "aggregation_metrics": p5_dir / "aggregation_metrics.csv",
        "feature_importance": p5_dir / "feature_importance.csv",
    }
    result["phase5"]["tables"] = {
        name: {"available": path.exists(), "rows": _read_csv_records(path) if path.exists() else []}
        for name, path in csv_map.items()
    }
    return result


def explainability_report(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """Phase 5 SHAP explainability outputs, when they exist."""
    cfg = cfg or get_config()
    p5_dir = cfg.outputs_dir / "phase5"
    report = _read_json(p5_dir / "explainability_report.json")
    fi_rows = _read_csv_records(p5_dir / "feature_importance.csv")
    if report is None and not fi_rows:
        return {
            "available": False,
            "reason": f"No SHAP explainability outputs found under {p5_dir}. Run `{PHASE5_RUN_COMMAND}` with `run_explainability: true`.",
            "disclaimer": "SHAP values represent model attribution, not causal relationships.",
        }
    return {
        "available": True,
        "model_explained": (report or {}).get("model_explained"),
        "sampling_procedure": (report or {}).get("sampling_procedure"),
        "top_15_global": (report or {}).get("top_15_global", []),
        "top_15_peak_hours": (report or {}).get("top_15_peak_hours", []),
        "cold_start_top_15": (report or {}).get("cold_start_top_15", []),
        "representative_feeders": (report or {}).get("representative_feeders", []),
        "global_feature_importance": fi_rows or (report or {}).get("global_feature_importance", []),
        "disclaimer": "SHAP values represent model attribution, not causal relationships.",
    }


def anomaly_summary(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """Phase 5 pre-cutoff anomaly detection outputs, when they exist."""
    cfg = cfg or get_config()
    p5_dir = cfg.outputs_dir / "phase5"
    report = _read_json(p5_dir / "anomaly_report.json")
    feeders_path = p5_dir / "feeder_anomaly_summary.csv"
    feeders = _read_csv_records(feeders_path, limit=10000) if feeders_path.exists() else []
    if report is None and not feeders:
        return {
            "available": False,
            "reason": f"No anomaly detection outputs found under {p5_dir}. Run `{PHASE5_RUN_COMMAND}` with `run_anomaly_detection: true`, or trigger an on-demand scan.",
            "note": "Anomaly flags are diagnostic patterns only; they do not confirm electrical faults.",
        }
    return {
        "available": True,
        "source": "outputs/phase5",
        "summary": report,
        "feeders": feeders,
        "n_feeders": len(feeders),
        "note": "Anomaly flags are diagnostic patterns only; they do not confirm electrical faults.",
    }


def artifact_status(cfg: PipelineConfig | None = None) -> dict[str, Any]:
    """Scan artifacts/ and outputs/ for pipeline products."""
    cfg = cfg or get_config()
    art = cfg.artifacts_dir
    out = cfg.outputs_dir

    def _ls(base: Path) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    items.append(
                        {
                            "path": str(p.relative_to(cfg.repo_root)),
                            "size_bytes": p.stat().st_size,
                        }
                    )
        return items

    return {
        "artifacts_dir": str(art),
        "artifacts": _ls(art),
        "outputs": {
            "phase2": _ls(out / "phase2"),
            "phase3": _ls(out / "phase3"),
            "phase4": _ls(out / "phase4"),
            "phase5": _ls(out / "phase5"),
            "predictions": _ls(out / "predictions"),
        },
    }
