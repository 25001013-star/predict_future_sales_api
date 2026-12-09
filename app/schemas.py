"""Esquemas de entrada y salida (Pydantic).

Las 24 columnas son obligatorias: deben venir en el JSON aunque sea con
``null``. Las columnas adicionales se ignoran. Un texto en una columna
numérica produce un error 422.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

ENTERO = int | None
DECIMAL = float | None


class FilaEntrada(BaseModel):
    """Variables de entrada de un par tienda-producto para un mes."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "example": {
                "date_block_num": 34, "shop_id": 5, "item_id": 5037,
                "item_category_id": 19, "cnt_lag_1": 0.0, "cnt_lag_2": 1.0,
                "cnt_lag_3": 3.0, "cnt_lag_6": 1.0, "cnt_lag_12": 1.0,
                "item_cnt_lag_1": 25.0, "item_cnt_lag_2": 108.0,
                "item_cnt_lag_3": 119.0, "item_cnt_lag_6": 87.0,
                "item_cnt_lag_12": 65.0, "shop_cnt_lag_1": 1029.0,
                "shop_cnt_lag_12": 1303.0, "cat_cnt_lag_1": 2435.0,
                "shop_cat_cnt_lag_1": 75.0, "shop_cat_cnt_lag_12": 77.0,
                "item_price_last": 1499.0, "item_age": 14.0,
                "pair_age": 14.0, "month": 10, "days_in_month": 30,
            }
        },
    )

    date_block_num: ENTERO = Field(
        description="Mes consecutivo (0 = ene-2013, 34 = nov-2015)")
    shop_id: ENTERO = Field(description="ID de la tienda")
    item_id: ENTERO = Field(description="ID del producto")
    item_category_id: ENTERO = Field(description="ID de la categoría")
    cnt_lag_1: DECIMAL = Field(description="Ventas del par hace 1 mes")
    cnt_lag_2: DECIMAL = Field(description="Ventas del par hace 2 meses")
    cnt_lag_3: DECIMAL = Field(description="Ventas del par hace 3 meses")
    cnt_lag_6: DECIMAL = Field(description="Ventas del par hace 6 meses")
    cnt_lag_12: DECIMAL = Field(description="Ventas del par hace 12 meses")
    item_cnt_lag_1: DECIMAL = Field(description="Ventas del producto, 1 mes")
    item_cnt_lag_2: DECIMAL = Field(description="Ventas del producto, 2 meses")
    item_cnt_lag_3: DECIMAL = Field(description="Ventas del producto, 3 meses")
    item_cnt_lag_6: DECIMAL = Field(description="Ventas del producto, 6 meses")
    item_cnt_lag_12: DECIMAL = Field(
        description="Ventas del producto, 12 meses")
    shop_cnt_lag_1: DECIMAL = Field(description="Ventas de la tienda, 1 mes")
    shop_cnt_lag_12: DECIMAL = Field(
        description="Ventas de la tienda, 12 meses")
    cat_cnt_lag_1: DECIMAL = Field(
        description="Ventas de la categoría, 1 mes")
    shop_cat_cnt_lag_1: DECIMAL = Field(
        description="Ventas de la categoría en la tienda, 1 mes")
    shop_cat_cnt_lag_12: DECIMAL = Field(
        description="Ventas de la categoría en la tienda, 12 meses")
    item_price_last: DECIMAL = Field(
        description="Último precio promedio conocido del producto")
    item_age: DECIMAL = Field(
        description="Meses desde la primera venta del producto")
    pair_age: DECIMAL = Field(
        description="Meses desde la primera venta del par")
    month: ENTERO = Field(description="Mes del año (0 = enero)")
    days_in_month: ENTERO = Field(description="Días del mes a predecir")

    @field_validator("*", mode="before")
    @classmethod
    def rechazar_texto(cls, valor: object) -> object:
        """Rechaza textos y booleanos en columnas numéricas.

        Args:
            valor: Valor recibido en el JSON.

        Returns:
            El mismo valor si es numérico o nulo.

        Raises:
            ValueError: Si el valor es texto o booleano.
        """
        if isinstance(valor, (str, bool)):
            raise ValueError("la columna es numérica y trae texto")
        return valor


class RespuestaUna(BaseModel):
    """Respuesta de ``/predict_one_row``."""

    uuid: str
    item_cnt_month: float
    timestamp: str


class RespuestaFila(BaseModel):
    """Resultado de una fila de ``/predict_multiple_rows``."""

    uuid: str
    item_cnt_month: float | None
    timestamp: str
    error: str | None


class RespuestaSalud(BaseModel):
    """Respuesta de ``/health``."""

    status: str
    modelo_cargado: bool
    modelo: str | None
    columnas_entrada: int
