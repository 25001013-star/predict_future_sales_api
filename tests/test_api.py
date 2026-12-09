"""Pruebas del API con el cliente de pruebas de FastAPI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import LOG_PATH
from app.main import app

EJEMPLOS = json.loads(
    (Path(__file__).resolve().parents[1] / "models" / "ejemplo_entrada.json")
    .read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cliente() -> TestClient:
    """Cliente con el ciclo de vida activo (carga el modelo)."""
    with TestClient(app) as c:
        yield c


def test_health(cliente: TestClient) -> None:
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json()["modelo_cargado"] is True


def test_una_fila(cliente: TestClient) -> None:
    r = cliente.post("/predict_one_row", json=EJEMPLOS[0])
    assert r.status_code == 200
    cuerpo = r.json()
    assert set(cuerpo) == {"uuid", "item_cnt_month", "timestamp"}
    assert 0 <= cuerpo["item_cnt_month"] <= 20
    assert len(cuerpo["timestamp"]) == 19


def test_misma_prediccion_que_entrenamiento(cliente: TestClient) -> None:
    r = cliente.post("/predict_one_row", json=EJEMPLOS[0])
    assert r.json()["item_cnt_month"] == pytest.approx(0.5182, abs=1e-3)


def test_nulos_y_columnas_extra(cliente: TestClient) -> None:
    fila = dict(EJEMPLOS[1], item_price_last=None, cnt_lag_1=None,
                item_age=None, columna_extra="se ignora")
    r = cliente.post("/predict_one_row", json=fila)
    assert r.status_code == 200
    assert "cnt_lag_1 nulo" in LOG_PATH.read_text(encoding="utf-8")


def test_falta_columna(cliente: TestClient) -> None:
    fila = dict(EJEMPLOS[0])
    fila.pop("shop_id")
    r = cliente.post("/predict_one_row", json=fila)
    assert r.status_code == 422
    assert r.json()["detail"][0]["columna"] == "shop_id"


def test_texto_en_numerica(cliente: TestClient) -> None:
    r = cliente.post("/predict_one_row",
                     json=dict(EJEMPLOS[0], cnt_lag_1="tres"))
    assert r.status_code == 422
    assert "texto" in r.json()["detail"][0]["mensaje"]


def test_varias_filas_con_una_invalida(cliente: TestClient) -> None:
    lote = [EJEMPLOS[0], dict(EJEMPLOS[1], item_id="x"), EJEMPLOS[2]]
    r = cliente.post("/predict_multiple_rows", json=lote)
    assert r.status_code == 200
    res = r.json()
    assert len(res) == 3
    assert res[1]["item_cnt_month"] is None and res[1]["error"]
    assert res[0]["error"] is None and res[2]["error"] is None
    assert len({x["timestamp"] for x in res}) == 1


@pytest.mark.parametrize("cuerpo", [[], {"filas": []}, "texto"])
def test_lote_invalido(cliente: TestClient, cuerpo: object) -> None:
    r = cliente.post("/predict_multiple_rows", json=cuerpo)
    assert r.status_code == 422


def test_lote_muy_grande(cliente: TestClient) -> None:
    r = cliente.post("/predict_multiple_rows", json=[EJEMPLOS[0]] * 1001)
    assert r.status_code == 422


def test_ids_no_vistos_se_advierten(cliente: TestClient) -> None:
    r = cliente.post("/predict_one_row",
                     json=dict(EJEMPLOS[0], shop_id=999))
    assert r.status_code == 200
    assert "tienda no vista en el entrenamiento" in LOG_PATH.read_text(
        encoding="utf-8")
