"""Ensemble and baseline residual-correction utilities tuned strictly on validation data."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl

from src.evaluation.metrics import compute_wape


def optimize_blend_weights(
    y_true: np.ndarray,
    pred_vectors: Sequence[np.ndarray],
    step: float = 0.05,
) -> tuple[list[float], float]:
    """
    Find convex combination weights on validation data that minimize WAPE.

    Uses exact simplex grid search for 2 or 3 components to guarantee reproducibility.
    """
    n_models = len(pred_vectors)
    if n_models == 0:
        raise ValueError("pred_vectors cannot be empty.")
    y_t = np.asarray(y_true, dtype=np.float64)
    preds = [np.asarray(p, dtype=np.float64) for p in pred_vectors]

    if n_models == 1:
        return [1.0], compute_wape(y_t, np.clip(preds[0], 0.0, None))

    best_w = [1.0 / n_models] * n_models
    best_wape = float("inf")

    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    if n_models == 2:
        for w0 in grid:
            w1 = round(1.0 - w0, 4)
            blend = np.clip(w0 * preds[0] + w1 * preds[1], 0.0, None)
            score = compute_wape(y_t, blend)
            if score < best_wape:
                best_wape = score
                best_w = [float(w0), float(w1)]
    elif n_models == 3:
        for w0 in grid:
            for w1 in grid:
                if w0 + w1 > 1.0 + 1e-9:
                    continue
                w2 = round(max(0.0, 1.0 - w0 - w1), 4)
                blend = np.clip(w0 * preds[0] + w1 * preds[1] + w2 * preds[2], 0.0, None)
                score = compute_wape(y_t, blend)
                if score < best_wape:
                    best_wape = score
                    best_w = [float(w0), float(w1), float(w2)]
    else:
        raise ValueError("optimize_blend_weights supports up to 3 components for deterministic grid search.")

    return best_w, float(best_wape)


def combine_prediction_frames(
    frames: Sequence[pl.DataFrame],
    weights: Sequence[float],
) -> pl.DataFrame:
    """Combine aligned prediction DataFrames using fixed non-negative weights."""
    if len(frames) != len(weights) or not frames:
        raise ValueError("frames and weights must be non-empty and equal length.")

    base = frames[0].select(["METER_CODE", "INTERVAL_END_TIME"]).with_columns(
        (pl.lit(float(weights[0])) * frames[0]["pred_kwh_import"]).alias("_weighted_sum")
    )
    for frame, w in zip(frames[1:], weights[1:]):
        aligned = base.select(["METER_CODE", "INTERVAL_END_TIME"]).join(
            frame.select(["METER_CODE", "INTERVAL_END_TIME", "pred_kwh_import"]),
            on=["METER_CODE", "INTERVAL_END_TIME"],
            how="inner",
            maintain_order="left",
        )
        base = base.with_columns(
            (pl.col("_weighted_sum") + pl.lit(float(w)) * aligned["pred_kwh_import"]).alias("_weighted_sum")
        )

    return base.select(
        pl.col("METER_CODE"),
        pl.col("INTERVAL_END_TIME"),
        pl.col("_weighted_sum").clip(lower_bound=0.0).cast(pl.Float64).alias("pred_kwh_import"),
    )
