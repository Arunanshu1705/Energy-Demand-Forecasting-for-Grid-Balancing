"""XGBoost comparison model for 15-minute electricity demand forecasting."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import xgboost as xgb

from src.models.base_ml import BaseMLDemandModel


class XGBoostDemandModel(BaseMLDemandModel):
    """Histogram-based XGBoost regressor with native NaN handling for missing lags/history."""

    def __init__(
        self,
        name: str = "xgb_direct",
        feature_cols: Sequence[str] = (),
        categorical_cols: Sequence[str] = (),
        params: dict[str, Any] | None = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "objective": "reg:absoluteerror",
            "eval_metric": "mae",
            "n_estimators": 450,
            "learning_rate": 0.06,
            "max_depth": 7,
            "min_child_weight": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "tree_method": "hist",
            "n_jobs": -1,
            "random_state": 42,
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
    ) -> None:
        fit_params = dict(self.params)
        if X_val is not None and y_val is not None:
            fit_params["early_stopping_rounds"] = 35
        model = xgb.XGBRegressor(**fit_params)
        if X_val is not None and y_val is not None:
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_train, y_train, verbose=False)
        self.estimator = model

    def _predict_array(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(X)

    def feature_importance(self) -> list[dict[str, Any]]:
        if self.estimator is None:
            return []
        imp = self.estimator.feature_importances_
        rows = [
            {"feature": col, "importance_pct": round(float(val) * 100.0, 3)}
            for col, val in zip(self.feature_cols, imp)
        ]
        return sorted(rows, key=lambda r: r["importance_pct"], reverse=True)
