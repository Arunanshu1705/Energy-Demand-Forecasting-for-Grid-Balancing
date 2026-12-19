"""Leakage-safe chronological out-of-fold (OOF) ensemble weight optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy.optimize import minimize

from src.data.loader import TARGET_COLUMN
from src.evaluation.metrics import compute_bias, compute_mae, compute_rmse, compute_wape
from src.evaluation.protocols import DEFAULT_PEAK_HOURS_IST, compute_peak_and_offpeak_wape


@dataclass(frozen=True)
class EnsembleOptimizationResult:
    """Optimized convex ensemble weights and summary metadata."""

    strategy: str
    components: tuple[str, ...]
    weights: dict[str, float]
    oof_wape: float
    method: str


def verify_oof_chronology(oof_df: pl.DataFrame) -> None:
    """Assert that every OOF prediction timestamp is strictly after its fold cutoff_time."""
    required = {"METER_CODE", "INTERVAL_END_TIME", "fold_month", "cutoff_time", TARGET_COLUMN}
    missing = required - set(oof_df.columns)
    if missing:
        raise ValueError(f"OOF DataFrame missing required columns: {sorted(missing)}")

    violations = oof_df.filter(pl.col("INTERVAL_END_TIME") <= pl.col("cutoff_time")).height
    if violations > 0:
        raise ValueError(f"OOF chronology violation: {violations} rows have INTERVAL_END_TIME <= cutoff_time.")

    dup_keys = oof_df.height - oof_df.unique(subset=["METER_CODE", "INTERVAL_END_TIME"]).height
    if dup_keys > 0:
        raise ValueError(f"OOF DataFrame contains {dup_keys} duplicate (METER_CODE, INTERVAL_END_TIME) rows.")


def optimize_convex_wape_weights(
    y_true: np.ndarray,
    pred_matrix: np.ndarray,
    component_names: Sequence[str],
    l2_tiebreak: float = 1e-6,
) -> tuple[dict[str, float], float]:
    """
    Solve min_w WAPE(y_true, pred_matrix @ w) subject to w >= 0, sum(w) = 1.

    Uses multi-start SLSQP over the simplex plus corner/equal-weight checks.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    P = np.asarray(pred_matrix, dtype=np.float64)
    k = P.shape[1]
    if k != len(component_names):
        raise ValueError("pred_matrix columns must match component_names length.")
    denom = float(np.sum(np.abs(y_t)))
    if denom == 0.0:
        raise ValueError("Cannot optimize WAPE when sum(|y_true|) is zero.")

    def objective(w: np.ndarray) -> float:
        blend = np.clip(P @ w, 0.0, None)
        return float(np.sum(np.abs(y_t - blend)) / denom + l2_tiebreak * np.sum(w * w))

    bounds = [(0.0, 1.0)] * k
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    starts: list[np.ndarray] = [np.full(k, 1.0 / k, dtype=np.float64)]
    for i in range(k):
        v = np.zeros(k, dtype=np.float64)
        v[i] = 1.0
        starts.append(v)

    best_w = starts[0]
    best_val = objective(best_w)
    for w0 in starts:
        val0 = objective(w0)
        if val0 < best_val:
            best_val = val0
            best_w = w0.copy()
        res = minimize(
            objective,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-8, "maxiter": 200},
        )
        if res.success and np.all(np.isfinite(res.x)):
            w_cand = np.clip(res.x, 0.0, 1.0)
            s = float(np.sum(w_cand))
            if s > 0:
                w_cand = w_cand / s
                val_cand = objective(w_cand)
                if val_cand < best_val:
                    best_val = val_cand
                    best_w = w_cand

    # Clean negligible weights (< 1e-4) and renormalize cleanly
    best_w = np.where(best_w < 1e-4, 0.0, best_w)
    best_w = best_w / float(np.sum(best_w))
    exact_wape = compute_wape(y_t, np.clip(P @ best_w, 0.0, None))
    weights_dict = {name: round(float(w), 6) for name, w in zip(component_names, best_w)}
    return weights_dict, float(exact_wape)


def assign_precutoff_load_tier(
    df: pl.DataFrame,
    level_col: str = "best_feeder_profile_kwh",
) -> pl.DataFrame:
    """Assign leakage-safe load tier ('low', 'medium', 'high') purely from pre-cutoff profile."""
    if level_col not in df.columns:
        return df.with_columns(pl.lit("medium").alias("load_tier"))
    return df.with_columns(
        pl.when(pl.col(level_col) < 0.25)
        .then(pl.lit("low"))
        .when(pl.col(level_col) < 1.50)
        .then(pl.lit("medium"))
        .otherwise(pl.lit("high"))
        .alias("load_tier")
    )


def apply_weights_to_df(
    df: pl.DataFrame,
    weights: dict[str, float],
) -> pl.Series:
    """Compute clipped non-negative weighted blend column from component columns in df."""
    expr = pl.lit(0.0, dtype=pl.Float64)
    for col, w in weights.items():
        if w > 0.0:
            expr = expr + pl.lit(float(w)) * pl.col(col).cast(pl.Float64)
    return df.select(expr.clip(lower_bound=0.0).alias("pred_kwh_import"))["pred_kwh_import"]


def apply_segment_weights_to_df(
    df: pl.DataFrame,
    segment_weights: dict[str, dict[str, float]],
    fallback_weights: dict[str, float],
    segment_col: str = "load_tier",
) -> pl.Series:
    """Apply segment-specific convex weights using strictly pre-cutoff segment labels."""
    tiers = df[segment_col].to_list()
    comps = list(fallback_weights.keys())
    P = df.select([pl.col(c).cast(pl.Float64) for c in comps]).to_numpy()
    out = np.empty(df.height, dtype=np.float64)
    for tier_val in set(tiers):
        mask = np.array([t == tier_val for t in tiers], dtype=bool)
        w_map = segment_weights.get(str(tier_val), fallback_weights)
        w_vec = np.array([float(w_map.get(c, 0.0)) for c in comps], dtype=np.float64)
        out[mask] = np.clip(P[mask] @ w_vec, 0.0, None)
    return pl.Series("pred_kwh_import", out, dtype=pl.Float64)


def evaluate_ensemble_strategy(
    df: pl.DataFrame,
    pred_series: pl.Series,
    strategy_name: str,
    split_label: str,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Compute WAPE, MAE, RMSE, Bias, and Peak WAPE for an ensemble or component series."""
    y_t = df[target_col].to_numpy()
    y_p = pred_series.to_numpy()
    eval_frame = df.select(["METER_CODE", "INTERVAL_END_TIME", target_col]).with_columns(
        pred_series.alias("pred_kwh_import")
    )
    peak_wape, offpeak_wape = compute_peak_and_offpeak_wape(eval_frame, peak_hours=peak_hours, target_col=target_col)
    actual_sum = float(np.sum(y_t))
    pred_sum = float(np.sum(y_p))
    return {
        "split": split_label,
        "strategy": strategy_name,
        "n_rows": int(df.height),
        "n_feeders": int(df["METER_CODE"].n_unique()),
        "wape": round(compute_wape(y_t, y_p), 6),
        "mae": round(compute_mae(y_t, y_p), 6),
        "rmse": round(compute_rmse(y_t, y_p), 6),
        "bias": round(compute_bias(y_t, y_p), 6),
        "relative_bias_pct": round(((pred_sum - actual_sum) / actual_sum * 100.0) if actual_sum else 0.0, 4),
        "peak_wape": round(peak_wape, 6) if peak_wape is not None else None,
        "offpeak_wape": round(offpeak_wape, 6) if offpeak_wape is not None else None,
    }


def optimize_and_compare_ensembles(
    oof_df: pl.DataFrame,
    component_names: Sequence[str],
    fit_months: Sequence[str],
    eval_months: Sequence[str],
    eval_label: str,
    peak_hours: Sequence[int] = DEFAULT_PEAK_HOURS_IST,
) -> dict[str, Any]:
    """
    Fit global and segment-specific convex weights strictly on `fit_months`
    and evaluate all strategies on `eval_months` (plus OOF summary).
    """
    verify_oof_chronology(oof_df)
    with_tier = assign_precutoff_load_tier(oof_df)
    fit_df = with_tier.filter(pl.col("fold_month").is_in(list(fit_months)))
    eval_df = with_tier.filter(pl.col("fold_month").is_in(list(eval_months)))

    if fit_df.is_empty() or eval_df.is_empty():
        raise ValueError(f"Empty fit ({fit_df.height}) or eval ({eval_df.height}) slice in ensemble optimization.")

    y_fit = fit_df[TARGET_COLUMN].to_numpy()
    P_fit = fit_df.select([pl.col(c).cast(pl.Float64) for c in component_names]).to_numpy()

    # 1. Global OOF optimization
    global_weights, oof_fit_wape = optimize_convex_wape_weights(y_fit, P_fit, component_names)

    # 2. Segment-specific OOF optimization (low / medium / high load_tier)
    segment_weights: dict[str, dict[str, float]] = {}
    for tier_name in ("low", "medium", "high"):
        sub = fit_df.filter(pl.col("load_tier") == tier_name)
        if sub.height >= 1000 and float(sub[TARGET_COLUMN].abs().sum()) > 0.0:
            w_seg, _ = optimize_convex_wape_weights(
                sub[TARGET_COLUMN].to_numpy(),
                sub.select([pl.col(c).cast(pl.Float64) for c in component_names]).to_numpy(),
                component_names,
            )
            segment_weights[tier_name] = w_seg
        else:
            segment_weights[tier_name] = dict(global_weights)

    # 3. Reference weights: equal weight, Phase 4 35/65 LGBM+Seasonal, best single component on fit_df
    k = len(component_names)
    equal_weights = {c: round(1.0 / k, 6) for c in component_names}
    p4_weights = {c: 0.0 for c in component_names}
    if "lgbm_direct" in p4_weights and "feeder_seasonal_profile" in p4_weights:
        p4_weights["lgbm_direct"] = 0.35
        p4_weights["feeder_seasonal_profile"] = 0.65

    best_comp = min(
        component_names,
        key=lambda c: compute_wape(y_fit, np.clip(fit_df[c].to_numpy(), 0.0, None)),
    )
    best_single_weights = {c: (1.0 if c == best_comp else 0.0) for c in component_names}

    comparison_rows: list[dict[str, Any]] = []
    strategies: list[tuple[str, pl.Series]] = [
        (f"best_single ({best_comp})", apply_weights_to_df(eval_df, best_single_weights)),
        ("equal_weight", apply_weights_to_df(eval_df, equal_weights)),
        ("oof_optimized_global", apply_weights_to_df(eval_df, global_weights)),
        (
            "oof_optimized_segment",
            apply_segment_weights_to_df(eval_df, segment_weights, global_weights),
        ),
    ]
    if "lgbm_direct" in component_names and "feeder_seasonal_profile" in component_names:
        strategies.insert(2, ("phase4_35lgbm_65seasonal", apply_weights_to_df(eval_df, p4_weights)))

    for strat_name, pred_s in strategies:
        row = evaluate_ensemble_strategy(eval_df, pred_s, strat_name, eval_label, peak_hours=peak_hours)
        comparison_rows.append(row)

    return {
        "fit_months": list(fit_months),
        "eval_months": list(eval_months),
        "eval_label": eval_label,
        "best_single_component_on_fit": best_comp,
        "oof_fit_wape": round(oof_fit_wape, 6),
        "global_weights": global_weights,
        "segment_weights": segment_weights,
        "equal_weights": equal_weights,
        "phase4_weights": p4_weights,
        "comparison": comparison_rows,
    }
