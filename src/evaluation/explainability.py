"""SHAP tree explainability for global, peak-period, representative feeder, and cold-start models."""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
import polars as pl

from src.evaluation.protocols import DEFAULT_PEAK_HOURS_IST
from src.models.base_ml import BaseMLDemandModel, extract_feature_matrix


def _compute_shap_matrix(model: BaseMLDemandModel, X: np.ndarray) -> np.ndarray:
    """Compute SHAP values cleanly without altering model state or predictions."""
    # Ensure matplotlib config dir is writable in sandboxed environments
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.expanduser("~"), ".matplotlib_tmp"))
    try:
        import shap  # noqa: PLC0415
    except (ImportError, OSError):
        # SHAP imports scikit-learn even for tree models. In restricted Windows
        # environments that dependency's compiled extension may be blocked, while
        # LightGBM's native TreeSHAP implementation remains available.
        booster = getattr(model.estimator, "booster_", None)
        if booster is None:
            raise
        contributions = np.asarray(booster.predict(X, pred_contrib=True), dtype=np.float64)
        if contributions.ndim != 2 or contributions.shape[1] != X.shape[1] + 1:
            raise ValueError(
                f"Unexpected native LightGBM SHAP shape {contributions.shape} for {X.shape[1]} features"
            )
        arr = contributions[:, :-1]
    else:
        explainer = shap.TreeExplainer(model.estimator)
        vals = explainer.shap_values(X)
        if isinstance(vals, list):
            vals = vals[0]
        arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != X.shape:
        raise ValueError(f"Unexpected SHAP shape {arr.shape} vs X shape {X.shape}")
    return arr


def _summarize_shap_columns(
    shap_mat: np.ndarray,
    feature_cols: Sequence[str],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    mean_signed = np.mean(shap_mat, axis=0)
    total = float(np.sum(mean_abs)) or 1.0
    rows = [
        {
            "feature": col,
            "mean_abs_shap": round(float(ma), 6),
            "mean_signed_shap": round(float(ms), 6),
            "shap_share_pct": round(float(ma) * 100.0 / total, 3),
        }
        for col, ma, ms in zip(feature_cols, mean_abs, mean_signed)
    ]
    rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    return rows[:top_k] if top_k is not None else rows


def generate_shap_explainability_report(
    known_model: BaseMLDemandModel,
    eval_df: pl.DataFrame,
    cold_start_model: BaseMLDemandModel | None = None,
    cold_start_df: pl.DataFrame | None = None,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    sample_size: int = 4000,
    peak_sample_size: int = 1500,
    cold_start_sample_size: int = 1000,
    n_representative_feeders: int = 5,
    interval_minutes: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Compute read-only SHAP feature attributions across:
      1. Global stratified evaluation sample
      2. Peak-period (18:00-22:59 IST) sample
      3. Representative feeders across demand tiers
      4. Cold-start model sample (if provided)
    """
    rng = np.random.default_rng(seed)
    n_avail = eval_df.height
    take_n = min(sample_size, n_avail)
    # Deterministic stride + jittered index selection across time and feeders
    step = max(1, n_avail // max(take_n, 1))
    sample_df = eval_df.gather_every(step).head(take_n)

    X_global = extract_feature_matrix(sample_df, known_model.feature_cols)
    shap_global = _compute_shap_matrix(known_model, X_global)
    global_summary = _summarize_shap_columns(shap_global, known_model.feature_cols)

    # Peak-period SHAP
    start_hour = (pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)).dt.hour()
    peak_pool = eval_df.filter(start_hour.is_in(list(peak_hours)))
    peak_take = min(peak_sample_size, peak_pool.height)
    peak_step = max(1, peak_pool.height // max(peak_take, 1))
    peak_sample = peak_pool.gather_every(peak_step).head(peak_take)
    X_peak = extract_feature_matrix(peak_sample, known_model.feature_cols)
    shap_peak = _compute_shap_matrix(known_model, X_peak)
    peak_summary = _summarize_shap_columns(shap_peak, known_model.feature_cols, top_k=15)

    # Merge peak mean_abs_shap into global summary table
    peak_lookup = {r["feature"]: r["mean_abs_shap"] for r in _summarize_shap_columns(shap_peak, known_model.feature_cols)}
    for row in global_summary:
        row["peak_mean_abs_shap"] = peak_lookup.get(row["feature"], 0.0)

    # Representative feeders across demand quantiles (low, p25, median, p75, high)
    feeder_means = (
        eval_df.group_by("METER_CODE")
        .agg(pl.col("best_feeder_profile_kwh").mean().alias("_lvl"), pl.len().alias("_cnt"))
        .filter(pl.col("_cnt") >= 96)
        .sort("_lvl")
    )
    rep_explanations: list[dict[str, Any]] = []
    if feeder_means.height > 0:
        q_positions = np.linspace(0.10, 0.95, min(n_representative_feeders, feeder_means.height))
        idxs = sorted({int(p * (feeder_means.height - 1)) for p in q_positions})
        for idx in idxs:
            meter = str(feeder_means["METER_CODE"][idx])
            f_df = eval_df.filter(pl.col("METER_CODE") == meter).gather_every(4).head(250)
            X_f = extract_feature_matrix(f_df, known_model.feature_cols)
            s_f = _compute_shap_matrix(known_model, X_f)
            preds_f = known_model.predict_raw(X_f)
            rep_explanations.append(
                {
                    "METER_CODE": meter,
                    "sample_rows": f_df.height,
                    "mean_pred_kwh": round(float(np.mean(preds_f)), 4),
                    "top_5_drivers": _summarize_shap_columns(s_f, known_model.feature_cols, top_k=5),
                }
            )

    # Cold-start SHAP explanations
    cold_summary: list[dict[str, Any]] = []
    cold_sample_rows = 0
    if cold_start_model is not None and cold_start_df is not None and not cold_start_df.is_empty():
        cs_take = min(cold_start_sample_size, cold_start_df.height)
        cs_step = max(1, cold_start_df.height // max(cs_take, 1))
        cs_sample = cold_start_df.gather_every(cs_step).head(cs_take)
        cold_sample_rows = cs_sample.height
        X_cs = extract_feature_matrix(cs_sample, cold_start_model.feature_cols)
        shap_cs = _compute_shap_matrix(cold_start_model, X_cs)
        cold_summary = _summarize_shap_columns(shap_cs, cold_start_model.feature_cols, top_k=15)

    return {
        "model_explained": known_model.name,
        "sampling_procedure": {
            "global_sample_rows": sample_df.height,
            "global_stride_used": step,
            "peak_sample_rows": peak_sample.height,
            "peak_hours_ist": list(peak_hours),
            "cold_start_sample_rows": cold_sample_rows,
            "note": "Deterministic stride sampling across chronological rows; SHAP TreeExplainer is read-only and never alters predictions.",
        },
        "global_feature_importance": global_summary,
        "top_15_global": global_summary[:15],
        "top_15_peak_hours": peak_summary,
        "representative_feeders": rep_explanations,
        "cold_start_top_15": cold_summary,
    }
