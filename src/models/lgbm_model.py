"""LightGBM 15-minute feeder electricity demand forecasting model."""

from __future__ import annotations

from typing import Any, Sequence

import lightgbm as lgb
import numpy as np

from src.models.base_ml import BaseMLDemandModel


class LightGBMDemandModel(BaseMLDemandModel):
    """Primary gradient-boosted model using LightGBM with native missing-value and categorical handling."""

    def __init__(
        self,
        name: str = "lgbm_direct",
        feature_cols: Sequence[str] = (),
        categorical_cols: Sequence[str] = ("circle_idx", "division_idx", "substation_idx"),
        params: dict[str, Any] | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "objective": "regression_l1",
            "metric": "mae",
            "n_estimators": 600,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 80,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "n_jobs": -1,
            "random_state": 42,
            "verbosity": -1,
        }
        if params:
            defaults.update(params)
        super().__init__(name=name, feature_cols=feature_cols, categorical_cols=categorical_cols, params=defaults)

    def _fit_array(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        cat_indices = [i for i, col in enumerate(self.feature_cols) if col in self.categorical_cols]
        model = lgb.LGBMRegressor(**self.params)

        fit_kwargs: dict[str, Any] = {}
        if cat_indices:
            fit_kwargs["categorical_feature"] = cat_indices
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=40, verbose=False)]

        model.fit(X_train, y_train, **fit_kwargs)
        self.estimator = model

    def _predict_array(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(X)

    def feature_importance(self) -> list[dict[str, Any]]:
        if self.estimator is None:
            return []
        imp = self.estimator.booster_.feature_importance(importance_type="gain")
        total = float(np.sum(imp)) or 1.0
        rows = [
            {
                "feature": col,
                "gain": round(float(val), 2),
                "gain_pct": round(float(val) * 100.0 / total, 3),
            }
            for col, val in zip(self.feature_cols, imp)
        ]
        return sorted(rows, key=lambda r: r["gain"], reverse=True)
