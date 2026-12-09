"""Regresor ``ClippedRegressor`` (copia fiel del entrenamiento)."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

TARGET_CLIP = (0, 20)


class ClippedRegressor(RegressorMixin, BaseEstimator):
    """Envuelve un regresor y recorta sus predicciones al rango [0, 20].

    Args:
        estimator: Regresor de scikit-learn (en el modelo final, XGBoost).
        clip: Límites inferior y superior de la predicción.
    """

    def __init__(
        self,
        estimator: object,
        clip: tuple[int, int] = TARGET_CLIP,
    ) -> None:
        self.estimator = estimator
        self.clip = clip

    def fit(self, X: object, y: object) -> "ClippedRegressor":
        """Ajusta una copia del regresor."""
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X: object) -> np.ndarray:
        """Predice y recorta al rango del objetivo."""
        return np.clip(self.estimator_.predict(X), *self.clip)
