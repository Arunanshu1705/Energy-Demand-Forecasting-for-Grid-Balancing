"""CatBoost optional third comparison model for 15-minute electricity demand forecasting."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.models.base_ml import BaseMLDemandModel

try:
    from catboost import CatBoostRegressor

    CATBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    CatBoostRegressor = None
    CATBOOST_AVAILABLE = False


class CatBoostDemandModel(BaseMLDemandModel):
    """CatBoost MAE regressor for 15-minute feeder load forecasting."""

    def __init__(
        self,
        name: str = "catboost_direct",
        feature_cols: Sequence[str] = (),
        categorical_cols: Sequence[str] = (),
        params: dict[str, Any] | None = None,
    ) -> None:
        if not CATBOOST_AVAILABLE:
            raise ImportError("CatBoost is not installed in the active environment.")
        defaults: dict[str, Any] = {
            "loss_function": "MAE",
            "iterations": 500,
            "learning_rate": 0.07,
            "depth": 7,
            "l2_leaf_reg": 5.0,
            "random_seed": 42,
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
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
        model = CatBoostRegressor(**self.params)
        fit_kwargs: dict[str, Any] = {"verbose": False}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = (X_val, y_val)
            fit_kwargs["early_stopping_rounds"] = 35
        model.fit(X_train, y_train, **fit_kwargs)
        self.estimator = model

    def _predict_array(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(X)

    def feature_importance(self) -> list[dict[str, Any]]:
        if self.estimator is None:
            return []
        imp = self.estimator.get_feature_importance()
        total = float(np.sum(imp)) or 1.0
        rows = [
            {"feature": col, "importance_pct": round(float(val) * 100.0 / total, 3)}
            for col, val in zip(self.feature_cols, imp)
        ]
        return sorted(rows, key=lambda r: r["importance_pct"], reverse=True)
