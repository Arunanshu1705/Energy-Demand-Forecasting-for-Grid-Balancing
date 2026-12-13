"""Aggregate and per-feeder evaluation metrics for GridPulse AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl


@dataclass(frozen=True)
class AggregateMetrics:
    """Forecast accuracy and bias metrics over an evaluation slice."""

    n_rows: int
    n_feeders: int
    actual_sum_kwh: float
    pred_sum_kwh: float
    wape: float
    mae: float
    rmse: float
    bias: float
    relative_bias_pct: float
    median_feeder_wape: float | None = None
    p90_feeder_wape: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_feeders": self.n_feeders,
            "actual_sum_kwh": round(self.actual_sum_kwh, 4),
            "pred_sum_kwh": round(self.pred_sum_kwh, 4),
            "wape": round(self.wape, 6),
            "mae": round(self.mae, 6),
            "rmse": round(self.rmse, 6),
            "bias": round(self.bias, 6),
            "relative_bias_pct": round(self.relative_bias_pct, 4),
            "median_feeder_wape": round(self.median_feeder_wape, 6) if self.median_feeder_wape is not None else None,
            "p90_feeder_wape": round(self.p90_feeder_wape, 6) if self.p90_feeder_wape is not None else None,
        }


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Weighted Absolute Percentage Error: sum(|y - yhat|) / sum(|y|)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    denom = float(np.sum(np.abs(y_t)))
    if denom == 0.0:
        raise ValueError("Cannot compute WAPE when sum(|y_true|) is zero.")
    return float(np.sum(np.abs(y_t - y_p)) / denom)


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_t - y_p)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def compute_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean prediction bias: mean(y_pred - y_true). Positive means over-prediction."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(y_p - y_t))


def evaluate_per_feeder(
    df: pl.DataFrame,
    target_col: str = "Int-kWh-I",
    pred_col: str = "pred_kwh_import",
) -> pl.DataFrame:
    """Compute WAPE, MAE, RMSE, and Bias for each feeder independently."""
    required = {"METER_CODE", target_col, pred_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required evaluation columns: {sorted(missing)}")

    return (
        df.with_columns(
            (pl.col(pred_col) - pl.col(target_col)).alias("_err"),
            (pl.col(pred_col) - pl.col(target_col)).abs().alias("_abs_err"),
            ((pl.col(pred_col) - pl.col(target_col)) ** 2).alias("_sq_err"),
            pl.col(target_col).abs().alias("_abs_true"),
        )
        .group_by("METER_CODE")
        .agg(
            pl.len().alias("n_obs"),
            pl.col(target_col).sum().alias("actual_sum_kwh"),
            pl.col(pred_col).sum().alias("pred_sum_kwh"),
            pl.when(pl.col("_abs_true").sum() > 0)
            .then(pl.col("_abs_err").sum() / pl.col("_abs_true").sum())
            .otherwise(None)
            .alias("wape"),
            pl.col("_abs_err").mean().alias("mae"),
            pl.col("_sq_err").mean().sqrt().alias("rmse"),
            pl.col("_err").mean().alias("bias"),
        )
        .sort("METER_CODE")
    )


def evaluate_predictions(
    df: pl.DataFrame,
    target_col: str = "Int-kWh-I",
    pred_col: str = "pred_kwh_import",
) -> tuple[AggregateMetrics, pl.DataFrame]:
    """Evaluate aggregate and per-feeder forecast metrics on a prediction DataFrame."""
    if df.is_empty():
        raise ValueError("Cannot evaluate empty prediction DataFrame.")

    y_true = df[target_col].to_numpy()
    y_pred = df[pred_col].to_numpy()

    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred)):
        raise ValueError("Non-finite values encountered during evaluation.")

    actual_sum = float(np.sum(y_true))
    pred_sum = float(np.sum(y_pred))
    wape = compute_wape(y_true, y_pred)
    mae = compute_mae(y_true, y_pred)
    rmse = compute_rmse(y_true, y_pred)
    bias = compute_bias(y_true, y_pred)
    rel_bias_pct = ((pred_sum - actual_sum) / actual_sum * 100.0) if actual_sum != 0.0 else 0.0

    per_feeder_df = evaluate_per_feeder(df, target_col=target_col, pred_col=pred_col)
    valid_wapes = per_feeder_df.filter(pl.col("wape").is_not_null())["wape"]
    median_feeder_wape = float(valid_wapes.median()) if valid_wapes.len() > 0 else None
    p90_feeder_wape = float(valid_wapes.quantile(0.90)) if valid_wapes.len() > 0 else None

    agg = AggregateMetrics(
        n_rows=df.height,
        n_feeders=int(df["METER_CODE"].n_unique()),
        actual_sum_kwh=actual_sum,
        pred_sum_kwh=pred_sum,
        wape=wape,
        mae=mae,
        rmse=rmse,
        bias=bias,
        relative_bias_pct=rel_bias_pct,
        median_feeder_wape=median_feeder_wape,
        p90_feeder_wape=p90_feeder_wape,
    )
    return agg, per_feeder_df
