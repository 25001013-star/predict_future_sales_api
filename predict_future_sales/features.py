"""Operador ``Mapper`` (copia fiel de la versión usada en el entrenamiento)."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Mapper(BaseEstimator, TransformerMixin):
    """Mapea los valores de una variable con un diccionario.

    Si se da ``output_variable``, el resultado se guarda en una columna nueva
    y la original se conserva. Los valores fuera del diccionario quedan como
    ``NaN`` para que los atienda el imputador categórico del pipeline.

    Args:
        variable: Columna de entrada.
        mappings: Diccionario valor original -> valor nuevo.
        output_variable: Columna de salida (opcional).
    """

    def __init__(
        self,
        variable: str,
        mappings: dict,
        output_variable: str | None = None,
    ) -> None:
        self.variable = variable
        self.mappings = mappings
        self.output_variable = output_variable

    def fit(self, X: pd.DataFrame, y: object = None) -> "Mapper":
        """No aprende nada; existe por compatibilidad con scikit-learn."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica el mapeo y devuelve una copia del DataFrame."""
        X = X.copy()
        out = self.output_variable or self.variable
        X[out] = X[self.variable].map(self.mappings)
        return X
