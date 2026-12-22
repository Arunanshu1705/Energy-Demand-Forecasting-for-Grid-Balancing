"""Model catalogue, evaluation results, explainability, and anomaly read endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query

from backend.app.deps import get_config, http_error
from backend.app.schemas import AnomalyRunRequest
from backend.app.services import catalog_service, forecast_service

router = APIRouter(tags=["catalog"])


@router.get("/models")
def models() -> dict:
    return catalog_service.model_catalogue(_cfg())


@router.get("/models/comparison")
def models_comparison() -> dict:
    ev = catalog_service.evaluation_summary(_cfg())
    return {
        "baselines": ev["baselines"],
        "phase4": ev["phase4"],
        "phase5_val_sep_models": ev["phase5"].get("val_sep_models", []),
        "note": "Lower WAPE/MAE/RMSE indicate better performance. October 2026 is a test-key split; no accuracy is reported for it.",
    }


@router.get("/models/{model_id}")
def model_detail(model_id: str) -> dict:
    cat = catalog_service.model_catalogue(_cfg())
    for m in cat["models"]:
        if m["id"] == model_id:
            return {"model": m, "phase5_config": cat["phase5_config"], "selection_manifest": cat["selection_manifest"]}
    raise http_error(404, f"Model '{model_id}' not found")


@router.get("/evaluation/summary")
def evaluation_summary() -> dict:
    return catalog_service.evaluation_summary(_cfg())


@router.get("/evaluation/baselines")
def evaluation_baselines() -> dict:
    ev = catalog_service.evaluation_summary(_cfg())
    return {"baselines": ev["baselines"], "phase2_validation": ev.get("phase2_validation", {})}


@router.get("/explainability/global")
def explainability_global() -> dict:
    return catalog_service.explainability_report(_cfg())


@router.get("/explainability/feeder/{feeder_id}")
def explainability_feeder(feeder_id: str) -> dict:
    """Per-feeder explanation: representative-feeder SHAP drivers when Phase 5 outputs exist."""
    rep = catalog_service.explainability_report(_cfg())
    if not rep.get("available"):
        return rep
    matches = [r for r in rep.get("representative_feeders", []) if r.get("METER_CODE") == feeder_id]
    return {
        "available": bool(matches),
        "feeder_id": feeder_id,
        "explanations": matches,
        "note": "Per-feeder SHAP is available only for the representative feeders sampled by the Phase 5A report.",
        "disclaimer": rep.get("disclaimer"),
    }


@router.get("/anomalies")
def anomalies(page: int = Query(1, ge=1), page_size: int = Query(100, ge=1, le=1000), flagged_only: bool = False) -> dict:
    cfg = _cfg()
    phase5 = catalog_service.anomaly_summary(cfg)
    if phase5.get("available"):
        feeders = phase5["feeders"]
        if flagged_only:
            feeders = [f for f in feeders if int(f.get("is_anomalous_feeder", 0)) == 1]
        total = len(feeders)
        start = (page - 1) * page_size
        return {
            "available": True,
            "source": phase5.get("source"),
            "summary": phase5.get("summary"),
            "total": total,
            "page": page,
            "page_size": page_size,
            "feeders": feeders[start : start + page_size],
            "note": phase5.get("note"),
        }

    latest = forecast_service.latest_anomaly_scan(cfg)
    if latest:
        feeders = latest.get("feeders", [])
        if flagged_only:
            feeders = [f for f in feeders if int(f.get("is_anomalous_feeder", 0)) == 1]
        total = len(feeders)
        start = (page - 1) * page_size
        return {
            "available": True,
            "source": "on_demand",
            "cutoff": latest.get("cutoff"),
            "total_feeders": latest.get("n_rows"),
            "flagged_feeders": latest.get("flagged_feeders"),
            "total": total,
            "page": page,
            "page_size": page_size,
            "feeders": feeders[start : start + page_size],
            "note": "Diagnostic flags only; not confirmed electrical faults.",
        }
    return {"available": False, "reason": phase5.get("reason"), "feeders": [], "total": 0}


@router.post("/anomalies/run")
def anomalies_run(req: AnomalyRunRequest) -> dict:
    """Queue an on-demand pre-cutoff anomaly scan (background job)."""
    return forecast_service.submit_anomaly_scan(req.cutoff)


def _cfg():
    return get_config()
