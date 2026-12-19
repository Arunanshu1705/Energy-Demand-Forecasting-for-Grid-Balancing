"""Quantile prediction intervals (P10, P50, P90), crossing correction, and coverage diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import polars as pl

from src.data.loader import TARGET_COLUMN
from src.evaluation.protocols import DEFAULT_PEAK_HOURS_IST
from src.models.base_ml import extract_feature_matrix
from src.models.lgbm_model import LightGBMDemandModel
from src.utils.paths import ensure_parent_dir


def enforce_monotonic_quantiles(
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Sort quantile predictions per row to guarantee 0 <= P10 <= P50 <= P90.

    Returns (p10, p50, p90, crossing_rate_pct) before correction.
    """
    a10 = np.asarray(q10, dtype=np.float64)
    a50 = np.asarray(q50, dtype=np.float64)
    a90 = np.asarray(q90, dtype=np.float64)
    if not (np.all(np.isfinite(a10)) and np.all(np.isfinite(a50)) and np.all(np.isfinite(a90))):
        raise ValueError("Non-finite quantile predictions encountered.")

    crossed = (a10 > a50) | (a50 > a90) | (a10 > a90)
    crossing_rate_pct = float(np.mean(crossed) * 100.0) if a10.size > 0 else 0.0

    stacked = np.clip(np.column_stack([a10, a50, a90]), 0.0, None)
    stacked.sort(axis=1)
    return stacked[:, 0], stacked[:, 1], stacked[:, 2], crossing_rate_pct


def compute_pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Compute pinball (quantile) loss for quantile level alpha in (0, 1)."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def evaluate_prediction_intervals(
    df: pl.DataFrame,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    interval_minutes: int = 15,
    target_col: str = TARGET_COLUMN,
    tier_col: str = "best_feeder_profile_kwh",
) -> dict[str, Any]:
    """
    Evaluate empirical P10-P90 coverage, tail miss rates, interval width, pinball loss,
    peak-period coverage, and load-tier coverage.
    """
    required = {"METER_CODE", "INTERVAL_END_TIME", target_col, "pred_p10", "pred_p50", "pred_p90"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Interval evaluation DataFrame missing columns: {sorted(missing)}")

    y = df[target_col].to_numpy().astype(np.float64)
    p10 = df["pred_p10"].to_numpy().astype(np.float64)
    p50 = df["pred_p50"].to_numpy().astype(np.float64)
    p90 = df["pred_p90"].to_numpy().astype(np.float64)

    if np.any(p10 > p50 + 1e-12) or np.any(p50 > p90 + 1e-12):
        raise ValueError("Quantile ordering violated: expected P10 <= P50 <= P90.")

    def _slice_stats(mask: np.ndarray, label: str) -> dict[str, Any]:
        if not np.any(mask):
            return {"segment": label, "n_rows": 0}
        ys = y[mask]
        l_s = p10[mask]
        m_s = p50[mask]
        u_s = p90[mask]
        covered = (ys >= l_s) & (ys <= u_s)
        below = ys < l_s
        above = ys > u_s
        width = u_s - l_s
        mean_y = float(np.mean(ys))
        return {
            "segment": label,
            "n_rows": int(np.sum(mask)),
            "empirical_coverage_80_pct": round(float(np.mean(covered) * 100.0), 3),
            "below_p10_pct": round(float(np.mean(below) * 100.0), 3),
            "above_p90_pct": round(float(np.mean(above) * 100.0), 3),
            "mean_interval_width_kwh": round(float(np.mean(width)), 4),
            "median_interval_width_kwh": round(float(np.median(width)), 4),
            "relative_width_pct_of_mean": round(float(np.mean(width) * 100.0 / mean_y) if mean_y > 0 else 0.0, 2),
            "pinball_p10": round(compute_pinball_loss(ys, l_s, 0.10), 5),
            "pinball_p50": round(compute_pinball_loss(ys, m_s, 0.50), 5),
            "pinball_p90": round(compute_pinball_loss(ys, u_s, 0.90), 5),
        }

    start_hour = (
        df.select((pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)).dt.hour().alias("h"))["h"]
        .to_numpy()
    )
    is_peak = np.isin(start_hour, list(peak_hours))

    segments = [
        _slice_stats(np.ones(df.height, dtype=bool), "overall"),
        _slice_stats(is_peak, "peak_hours_ist"),
        _slice_stats(~is_peak, "offpeak_hours_ist"),
    ]

    if tier_col in df.columns:
        levels = df[tier_col].to_numpy()
        segments.append(_slice_stats(levels < 0.25, "tier_low_lt_0.25"))
        segments.append(_slice_stats((levels >= 0.25) & (levels < 1.50), "tier_medium_0.25_1.50"))
        segments.append(_slice_stats(levels >= 1.50, "tier_high_ge_1.50"))

    return {
        "overall": segments[0],
        "segments": segments,
    }


@dataclass
class QuantileIntervalModel:
    """LightGBM P10 / P50 / P90 quantile interval forecaster with crossing correction & conformal option."""

    feature_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...] = ("circle_idx", "division_idx", "substation_idx")
    params: dict[str, Any] | None = None
    models: dict[float, LightGBMDemandModel] | None = None
    conformal_margin: float = 0.0

    def fit(
        self,
        train_df: pl.DataFrame,
        target_col: str = TARGET_COLUMN,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90),
    ) -> "QuantileIntervalModel":
        base_params = dict(self.params or {})
        fitted: dict[float, LightGBMDemandModel] = {}
        for q in quantiles:
            q_params = {
                "objective": "quantile",
                "alpha": float(q),
                "metric": "quantile",
                "n_estimators": base_params.get("n_estimators", 350),
                "learning_rate": base_params.get("learning_rate", 0.05),
                "num_leaves": base_params.get("num_leaves", 63),
                "min_child_samples": base_params.get("min_child_samples", 100),
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.8,
                "n_jobs": -1,
                "random_state": 42,
                "verbosity": -1,
            }
            m = LightGBMDemandModel(
                name=f"lgbm_q{int(round(q * 100)):02d}",
                feature_cols=self.feature_cols,
                categorical_cols=self.categorical_cols,
                params=q_params,
            ).fit(train_df, target_col=target_col)
            fitted[float(q)] = m
        self.models = fitted
        return self

    def calibrate_conformal(
        self,
        cal_df: pl.DataFrame,
        target_coverage: float = 0.80,
        target_col: str = TARGET_COLUMN,
    ) -> float:
        """
        Compute split-conformal symmetric margin `q_hat` strictly from historical calibration residuals:
        score_i = max(p10_i - y_i, y_i - p90_i).
        """
        preds = self.predict(cal_df, apply_conformal=False)
        y = cal_df[target_col].to_numpy().astype(np.float64)
        p10 = preds["pred_p10"].to_numpy()
        p90 = preds["pred_p90"].to_numpy()
        scores = np.maximum(p10 - y, y - p90)
        n = scores.size
        q_level = min(1.0, max(0.0, float(np.ceil((n + 1) * target_coverage) / n)))
        self.conformal_margin = float(np.quantile(scores, q_level))
        return self.conformal_margin

    def predict(
        self,
        df: pl.DataFrame,
        apply_conformal: bool = True,
    ) -> pl.DataFrame:
        if not self.models:
            raise RuntimeError("QuantileIntervalModel must be fitted before calling predict().")

        X = extract_feature_matrix(df, self.feature_cols)
        q10_raw = self.models[0.10].predict_raw(X)
        q50_raw = self.models[0.50].predict_raw(X)
        q90_raw = self.models[0.90].predict_raw(X)

        if apply_conformal and self.conformal_margin != 0.0:
            q10_raw = np.clip(q10_raw - self.conformal_margin, 0.0, None)
            q90_raw = np.clip(q90_raw + self.conformal_margin, 0.0, None)

        p10, p50, p90, crossing_pct = enforce_monotonic_quantiles(q10_raw, q50_raw, q90_raw)
        self.last_crossing_rate_pct = crossing_pct

        return df.select(["METER_CODE", "INTERVAL_END_TIME"]).with_columns(
            pl.Series("pred_p10", p10, dtype=pl.Float64),
            pl.Series("pred_p50", p50, dtype=pl.Float64),
            pl.Series("pred_p90", p90, dtype=pl.Float64),
        )

    def save(self, path: Path | str) -> Path:
        out_path = Path(path)
        ensure_parent_dir(out_path)
        joblib.dump(self, out_path, compress=3)
        return out_path


def _assign_tier_labels(levels: np.ndarray) -> np.ndarray:
    return np.where(
        levels < 0.25,
        "tier_low_lt_0.25",
        np.where(levels < 1.50, "tier_medium_0.25_1.50", "tier_high_ge_1.50"),
    )


def _conformal_quantile(scores: np.ndarray, target_coverage: float) -> float:
    n = scores.size
    if n == 0:
        return 0.0
    q_level = min(1.0, max(0.0, float(np.ceil((n + 1) * target_coverage) / n)))
    return float(np.quantile(scores, q_level))


def fit_conformal_calibration_spec(
    cal_df: pl.DataFrame,
    raw_preds_df: pl.DataFrame,
    mode: str = "tier_normalized",
    target_coverage: float = 0.80,
    min_scale: float = 0.05,
    min_group_rows: int = 2000,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    interval_minutes: int = 15,
    target_col: str = TARGET_COLUMN,
    tier_col: str = "best_feeder_profile_kwh",
) -> dict[str, Any]:
    """
    Fit conformal quantile calibration strictly on historical calibration residuals
    (never on evaluation target values).
    """
    joined = cal_df.select(["METER_CODE", "INTERVAL_END_TIME", target_col, tier_col]).join(
        raw_preds_df.select(["METER_CODE", "INTERVAL_END_TIME", "pred_p10", "pred_p50", "pred_p90"]),
        on=["METER_CODE", "INTERVAL_END_TIME"],
        how="inner",
    )
    if joined.is_empty():
        raise ValueError("Empty joined calibration DataFrame.")

    y = joined[target_col].to_numpy().astype(np.float64)
    p10 = joined["pred_p10"].to_numpy().astype(np.float64)
    p90 = joined["pred_p90"].to_numpy().astype(np.float64)
    raw_errors = np.maximum(p10 - y, y - p90)
    scales = np.maximum(p90 - p10, float(min_scale))
    norm_scores = raw_errors / scales

    tiers = _assign_tier_labels(joined[tier_col].to_numpy().astype(np.float64))
    start_hour = (
        joined.select((pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)).dt.hour().alias("h"))["h"]
        .to_numpy()
    )
    is_peak = np.isin(start_hour, list(peak_hours))

    is_normalized = mode in {"global_normalized", "tier_normalized", "tier_peak_normalized"}
    scores = norm_scores if is_normalized else raw_errors
    global_q = _conformal_quantile(scores, target_coverage)

    tier_margins: dict[str, float] = {}
    if mode in {"tier_additive", "tier_normalized", "tier_peak_normalized"}:
        for t_lbl in ("tier_low_lt_0.25", "tier_medium_0.25_1.50", "tier_high_ge_1.50"):
            mask = tiers == t_lbl
            tier_margins[t_lbl] = (
                _conformal_quantile(scores[mask], target_coverage) if int(np.sum(mask)) >= min_group_rows else global_q
            )

    tier_peak_margins: dict[str, float] = {}
    if mode == "tier_peak_normalized":
        for t_lbl in ("tier_low_lt_0.25", "tier_medium_0.25_1.50", "tier_high_ge_1.50"):
            for p_flag, p_name in [(True, "peak"), (False, "offpeak")]:
                mask = (tiers == t_lbl) & (is_peak == p_flag)
                key = f"{t_lbl}__{p_name}"
                tier_peak_margins[key] = (
                    _conformal_quantile(scores[mask], target_coverage)
                    if int(np.sum(mask)) >= min_group_rows
                    else tier_margins.get(t_lbl, global_q)
                )

    return {
        "mode": mode,
        "target_coverage": float(target_coverage),
        "is_normalized": is_normalized,
        "min_scale": float(min_scale),
        "n_calibration_rows": joined.height,
        "global_margin": round(global_q, 6),
        "tier_margins": {k: round(v, 6) for k, v in tier_margins.items()},
        "tier_peak_margins": {k: round(v, 6) for k, v in tier_peak_margins.items()},
    }


def apply_conformal_calibration_spec(
    eval_df: pl.DataFrame,
    raw_preds_df: pl.DataFrame,
    cal_spec: dict[str, Any],
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    interval_minutes: int = 15,
    tier_col: str = "best_feeder_profile_kwh",
) -> tuple[pl.DataFrame, float]:
    """Apply frozen calibration specification to raw quantile predictions and enforce monotonic ordering."""
    joined = eval_df.select(["METER_CODE", "INTERVAL_END_TIME", tier_col]).join(
        raw_preds_df.select(["METER_CODE", "INTERVAL_END_TIME", "pred_p10", "pred_p50", "pred_p90"]),
        on=["METER_CODE", "INTERVAL_END_TIME"],
        how="inner",
        maintain_order="left",
    )
    p10 = joined["pred_p10"].to_numpy().astype(np.float64)
    p50 = joined["pred_p50"].to_numpy().astype(np.float64)
    p90 = joined["pred_p90"].to_numpy().astype(np.float64)

    mode = str(cal_spec["mode"])
    is_norm = bool(cal_spec["is_normalized"])
    min_scale = float(cal_spec["min_scale"])
    global_q = float(cal_spec["global_margin"])
    scales = np.maximum(p90 - p10, min_scale) if is_norm else np.ones_like(p10)

    if mode in {"global_additive", "global_normalized"}:
        q_vec = np.full_like(p10, global_q)
    elif mode in {"tier_additive", "tier_normalized"}:
        tiers = _assign_tier_labels(joined[tier_col].to_numpy().astype(np.float64))
        t_map = cal_spec["tier_margins"]
        q_vec = np.array([float(t_map.get(t, global_q)) for t in tiers], dtype=np.float64)
    elif mode == "tier_peak_normalized":
        tiers = _assign_tier_labels(joined[tier_col].to_numpy().astype(np.float64))
        start_hour = (
            joined.select((pl.col("INTERVAL_END_TIME") - pl.duration(minutes=interval_minutes)).dt.hour().alias("h"))["h"]
            .to_numpy()
        )
        is_peak = np.isin(start_hour, list(peak_hours))
        tp_map = cal_spec["tier_peak_margins"]
        q_vec = np.array(
            [
                float(tp_map.get(f"{t}__{'peak' if pk else 'offpeak'}", global_q))
                for t, pk in zip(tiers, is_peak)
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unsupported conformal calibration mode: {mode}")

    deltas = q_vec * scales
    p10_cal, p50_cal, p90_cal, crossing_pct = enforce_monotonic_quantiles(
        np.clip(p10 - deltas, 0.0, None),
        p50,
        np.clip(p90 + deltas, 0.0, None),
    )

    out = joined.select(["METER_CODE", "INTERVAL_END_TIME"]).with_columns(
        pl.Series("pred_p10", p10_cal, dtype=pl.Float64),
        pl.Series("pred_p50", p50_cal, dtype=pl.Float64),
        pl.Series("pred_p90", p90_cal, dtype=pl.Float64),
    )
    return out, crossing_pct
