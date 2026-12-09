"""Carga del pipeline y lógica de predicción con advertencias en el log."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from app.config import (
    COLUMNAS_IMPUTA_PIPELINE,
    COLUMNAS_LAG,
    COLUMNAS_NULO_MODELO,
)

# Prefijo del nombre de columna -> llave de rango en metadata.json
PREFIJOS_RANGO: list[tuple[str, str]] = [
    ("shop_cat_cnt_lag", "shop_cat_cnt_lag"),
    ("item_cnt_lag", "item_cnt_lag"),
    ("shop_cnt_lag", "shop_cnt_lag"),
    ("cat_cnt_lag", "cat_cnt_lag"),
    ("cnt_lag", "cnt_lag"),
]


class Predictor:
    """Envuelve el pipeline completo (``.pkl``) y su metadata.

    Args:
        ruta_modelo: Ruta del archivo ``pipeline_api.pkl``.
        ruta_metadata: Ruta del archivo ``metadata.json``.
        logger: Logger donde se escriben las advertencias.
    """

    def __init__(
        self,
        ruta_modelo: Path,
        ruta_metadata: Path,
        logger: logging.Logger,
    ) -> None:
        self.logger = logger
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipeline = joblib.load(ruta_modelo)
        self.metadata: dict = json.loads(
            ruta_metadata.read_text(encoding="utf-8"))
        self.columnas: list[str] = self.metadata["input_columns"]
        self.tiendas: set[int] = set(self.metadata["shop_ids"])
        self.productos: set[int] = set(self.metadata["item_ids"])
        self.categorias: set[int] = set(self.metadata["item_category_ids"])
        self.rango_pred: tuple[float, float] = tuple(
            self.metadata["rango_prediccion"])

    @property
    def nombre(self) -> str:
        """Descripción corta del modelo cargado."""
        return str(self.metadata.get("modelo", "desconocido"))

    def _rango(self, columna: str) -> tuple[float, float] | None:
        """Rango observado en el entrenamiento para una columna."""
        rangos = self.metadata["rangos"]
        if columna in rangos:
            return tuple(rangos[columna])
        for prefijo, llave in PREFIJOS_RANGO:
            if columna.startswith(prefijo):
                return tuple(rangos[llave])
        return None

    def advertir_y_preparar(
        self, fila: dict, id_solicitud: str
    ) -> dict:
        """Registra advertencias de una fila e imputa los lags nulos con 0.

        El API no rechaza valores raros: solo los advierte en el log.

        Args:
            fila: Valores de entrada ya validados (24 columnas).
            id_solicitud: UUID de la solicitud, para el log.

        Returns:
            La fila lista para el pipeline.
        """
        avisos: list[str] = []
        fila = dict(fila)
        for col in COLUMNAS_LAG:
            if fila[col] is None:
                fila[col] = 0.0
                avisos.append(f"{col} nulo: imputado con 0 por el API")
        for col in COLUMNAS_IMPUTA_PIPELINE:
            if fila[col] is None:
                avisos.append(f"{col} nulo: lo imputa el pipeline")
        for col in COLUMNAS_NULO_MODELO:
            if fila[col] is None:
                avisos.append(
                    f"{col} nulo: el modelo lo trata como faltante")

        vistos = [
            ("shop_id", self.tiendas, "tienda no vista"),
            ("item_id", self.productos, "producto no visto"),
            ("item_category_id", self.categorias, "categoría no vista"),
        ]
        for col, conjunto, texto in vistos:
            valor = fila[col]
            if valor is not None and int(valor) not in conjunto:
                avisos.append(
                    f"{texto} en el entrenamiento: {col}={valor}")

        for col in self.columnas:
            valor = fila[col]
            rango = self._rango(col)
            if valor is None or rango is None:
                continue
            if not rango[0] <= float(valor) <= rango[1]:
                avisos.append(
                    f"{col}={valor} fuera del rango observado "
                    f"[{rango[0]:g}, {rango[1]:g}]")

        for aviso in avisos:
            self.logger.warning("uuid=%s | %s", id_solicitud, aviso)
        return fila

    def predecir(self, filas: list[dict]) -> np.ndarray:
        """Predice ``item_cnt_month`` para una lista de filas preparadas.

        Args:
            filas: Filas con las 24 columnas (lags sin nulos).

        Returns:
            Arreglo con una predicción por fila.
        """
        X = pd.DataFrame(filas, columns=self.columnas).astype("float64")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(self.pipeline.predict(X), dtype="float64")

    def revisar_prediccion(
        self, valor: float, id_solicitud: str
    ) -> bool:
        """Valida una predicción y advierte si sale del rango esperado.

        Args:
            valor: Predicción del modelo.
            id_solicitud: UUID de la solicitud.

        Returns:
            ``True`` si es un número finito; ``False`` si no lo es.
        """
        if not np.isfinite(valor):
            self.logger.error(
                "uuid=%s | predicción no numérica o infinita: %s",
                id_solicitud, valor)
            return False
        bajo, alto = self.rango_pred
        if not bajo <= valor <= alto:
            self.logger.warning(
                "uuid=%s | predicción %.4f fuera del rango esperado "
                "[%g, %g]", id_solicitud, valor, bajo, alto)
        return True
