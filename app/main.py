"""API de predicción de ventas mensuales (Predict Future Sales).

Levantar con::

    uvicorn app.main:app --reload

Documentación interactiva (Swagger) en http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any
import uuid

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import ValidationError

from app.config import (
    MAX_FILAS,
    METADATA_PATH,
    MODEL_PATH,
    TITULO,
    VERSION,
)
from app.logger import configurar_logger
from app.model import Predictor
from app.schemas import (
    FilaEntrada,
    RespuestaFila,
    RespuestaSalud,
    RespuestaUna,
)

logger = configurar_logger()

MENSAJES: dict[str, str] = {
    "missing": "falta la columna obligatoria",
    "int_parsing": "la columna es numérica y trae texto",
    "float_parsing": "la columna es numérica y trae texto",
    "int_from_float": "la columna debe ser un número entero",
    "int_type": "la columna debe ser un número entero",
    "float_type": "la columna debe ser numérica",
    "value_error": "la columna es numérica y trae texto",
    "list_type": "el cuerpo debe ser un arreglo JSON de filas",
    "model_attributes_type": "el cuerpo debe ser un objeto JSON",
    "dict_type": "cada fila debe ser un objeto JSON",
    "json_invalid": "el cuerpo no es un JSON válido",
}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI) -> AsyncIterator[None]:
    """Carga el pipeline una sola vez al iniciar el API."""
    try:
        app.state.predictor = Predictor(MODEL_PATH, METADATA_PATH, logger)
        logger.info("Modelo cargado: %s", MODEL_PATH.name)
    except Exception as exc:  # noqa: BLE001 - se reporta en /health
        app.state.predictor = None
        logger.error("No se pudo cargar el modelo: %s", exc)
    yield


app = FastAPI(
    title=TITULO,
    version=VERSION,
    description=(
        "Expone el pipeline completo del Proyecto 2 (XGBoost) para estimar "
        "las ventas mensuales (`item_cnt_month`) de un par tienda-producto."
    ),
    lifespan=ciclo_de_vida,
)


def _ahora() -> str:
    """Fecha y hora actual en formato ``YYYY-MM-DD HH:MM:SS``."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _traducir_errores(errores: list[dict[str, Any]]) -> list[dict]:
    """Convierte los errores de Pydantic a mensajes en español."""
    salida = []
    for err in errores:
        loc = [str(p) for p in err.get("loc", []) if p != "body"]
        salida.append({
            "columna": ".".join(loc) or "cuerpo",
            "mensaje": MENSAJES.get(err.get("type", ""), err.get("msg")),
        })
    return salida


@app.exception_handler(RequestValidationError)
async def error_validacion(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Responde 422 con la causa del error en español."""
    detalle = _traducir_errores(exc.errors())
    logger.warning("422 en %s | %s", request.url.path, detalle)
    return JSONResponse(status_code=422, content={"detail": detalle})


def _predictor(request: Request) -> Predictor:
    """Obtiene el predictor cargado o responde 503 si no existe."""
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(status_code=503,
                            detail="El modelo no está cargado")
    return predictor


@app.get("/", include_in_schema=False)
def raiz() -> RedirectResponse:
    """Redirige a la documentación interactiva."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=RespuestaSalud, tags=["Estado"])
def health(request: Request) -> RespuestaSalud:
    """Indica si el API está activo y si el modelo fue cargado."""
    predictor = request.app.state.predictor
    return RespuestaSalud(
        status="ok" if predictor else "sin_modelo",
        modelo_cargado=predictor is not None,
        modelo=predictor.nombre if predictor else None,
        columnas_entrada=len(predictor.columnas) if predictor else 0,
    )


@app.post("/predict_one_row", response_model=RespuestaUna,
          tags=["Predicción"])
def predict_one_row(fila: FilaEntrada, request: Request) -> RespuestaUna:
    """Predice las ventas mensuales de un par tienda-producto."""
    predictor = _predictor(request)
    id_solicitud = str(uuid.uuid4())
    marca = _ahora()
    logger.info("uuid=%s | /predict_one_row | entrada=%s",
                id_solicitud, fila.model_dump())
    preparada = predictor.advertir_y_preparar(fila.model_dump(),
                                              id_solicitud)
    valor = float(predictor.predecir([preparada])[0])
    if not predictor.revisar_prediccion(valor, id_solicitud):
        raise HTTPException(
            status_code=500,
            detail="El modelo generó un valor no numérico o infinito")
    logger.info("uuid=%s | item_cnt_month=%.4f", id_solicitud, valor)
    return RespuestaUna(uuid=id_solicitud, item_cnt_month=round(valor, 4),
                        timestamp=marca)


@app.post("/predict_multiple_rows", response_model=list[RespuestaFila],
          tags=["Predicción"])
def predict_multiple_rows(
    request: Request,
    filas: list[dict[str, Any]] = Body(
        ..., examples=[[FilaEntrada.model_config["json_schema_extra"]
                        ["example"]]]),
) -> list[RespuestaFila]:
    """Predice de 1 a 1,000 pares; una fila inválida no detiene el lote."""
    predictor = _predictor(request)
    if not 1 <= len(filas) <= MAX_FILAS:
        detalle = [{"columna": "cuerpo",
                    "mensaje": f"el arreglo debe tener de 1 a {MAX_FILAS} "
                               f"pares; se recibieron {len(filas)}"}]
        logger.warning("422 en /predict_multiple_rows | %s", detalle)
        return JSONResponse(status_code=422, content={"detail": detalle})

    marca = _ahora()
    id_lote = str(uuid.uuid4())
    logger.info("lote=%s | /predict_multiple_rows | filas=%d",
                id_lote, len(filas))
    resultados: list[RespuestaFila] = []
    validas: list[tuple[int, dict]] = []
    for i, cruda in enumerate(filas):
        id_fila = str(uuid.uuid4())
        resultados.append(RespuestaFila(uuid=id_fila, item_cnt_month=None,
                                        timestamp=marca, error=None))
        try:
            fila = FilaEntrada.model_validate(cruda)
        except ValidationError as exc:
            motivo = "; ".join(
                f"{e['columna']}: {e['mensaje']}"
                for e in _traducir_errores(exc.errors()))
            resultados[i].error = motivo
            logger.warning("lote=%s | uuid=%s | fila %d inválida: %s",
                           id_lote, id_fila, i, motivo)
            continue
        validas.append((i, predictor.advertir_y_preparar(
            fila.model_dump(), id_fila)))

    if validas:
        predicciones = predictor.predecir([f for _, f in validas])
        for (i, _), valor in zip(validas, predicciones):
            res = resultados[i]
            if predictor.revisar_prediccion(float(valor), res.uuid):
                res.item_cnt_month = round(float(valor), 4)
            else:
                res.error = "el modelo generó un valor no numérico"
    logger.info("lote=%s | correctas=%d | con error=%d", id_lote,
                sum(r.error is None for r in resultados),
                sum(r.error is not None for r in resultados))
    return resultados
