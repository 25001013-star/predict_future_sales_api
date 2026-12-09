"""Configuración del API: rutas, límites y nombres de columnas."""

from __future__ import annotations

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parents[1]
MODEL_PATH: Path = BASE_DIR / "models" / "pipeline_api.pkl"
METADATA_PATH: Path = BASE_DIR / "models" / "metadata.json"
LOG_DIR: Path = BASE_DIR / "logs"
LOG_PATH: Path = LOG_DIR / "api.log"

MAX_FILAS: int = 1000
TITULO: str = "API de predicción - Predict Future Sales"
VERSION: str = "1.0.0"

# Columnas de lags: si llegan nulas, el API las imputa con 0 (sin ventas),
# igual que el operador de lags del entrenamiento.
COLUMNAS_LAG: list[str] = [
    "cnt_lag_1", "cnt_lag_2", "cnt_lag_3", "cnt_lag_6", "cnt_lag_12",
    "item_cnt_lag_1", "item_cnt_lag_2", "item_cnt_lag_3", "item_cnt_lag_6",
    "item_cnt_lag_12", "shop_cnt_lag_1", "shop_cnt_lag_12", "cat_cnt_lag_1",
    "shop_cat_cnt_lag_1", "shop_cat_cnt_lag_12",
]
# Columnas cuyos nulos imputa el propio pipeline.
COLUMNAS_IMPUTA_PIPELINE: list[str] = [
    "item_category_id", "item_price_last", "item_age", "pair_age",
]
# Columnas que, si llegan nulas, el modelo (XGBoost) trata como faltantes.
COLUMNAS_NULO_MODELO: list[str] = [
    "date_block_num", "shop_id", "item_id", "month", "days_in_month",
]
