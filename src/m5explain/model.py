"""The gradient-boosting forecaster — a thin, deterministic wrapper around scikit-learn.

``HistGradientBoostingRegressor`` with a fixed ``random_state`` so a given dataset always trains the
same model. Kept behind a small class so the rest of the code depends on ``fit``/``predict`` and the
feature names, not on scikit-learn directly.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor


class ForecastModel:
    def __init__(self, feature_names: tuple[str, ...]) -> None:
        self.feature_names = feature_names
        self._gbm = HistGradientBoostingRegressor(
            loss="poisson",  # counts are non-negative; Poisson deviance suits intermittent demand
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=40,
            l2_regularization=1.0,
            random_state=0,
        )

    def fit(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> ForecastModel:
        self._gbm.fit(x, y)
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return cast("NDArray[np.float64]", np.clip(self._gbm.predict(x), 0.0, None))
