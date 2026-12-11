# API de predicción · Predict Future Sales

API con **FastAPI** que expone el pipeline completo del Proyecto 2 (XGBoost con el pipeline de feature-engine) para estimar las **ventas mensuales (`item_cnt_month`) de un par tienda-producto** de la cadena 1C Company (Kaggle *Predict Future Sales*).

Es la pieza 2 del producto:

```
1. Investigación (Proyectos #1 y #2)  →  2. API (FastAPI :8000)  →  3. Web app (Streamlit :8501)
   repo fs-pd-predict-future-sales        este repositorio            predict_future_sales_webapp
```

**Autor:** Fabio Suruy · Maestría, curso Product Development

## Cómo levantarlo

```bash
cd predict_future_sales_api
conda create -n pfs_api python=3.11 -y      # o: python -m venv .venv
conda activate pfs_api
pip install -r requirements.txt
uvicorn app.main:app --reload               # http://127.0.0.1:8000
```

- Documentación interactiva (Swagger): http://127.0.0.1:8000/docs
- Pruebas: `pip install -r requirements-dev.txt` y luego `pytest`. Incluye una prueba que confirma que el API da la misma predicción que el entrenamiento.

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Indica que el API está activo y que el modelo se cargó correctamente |
| POST | `/predict_one_row` | Predice las ventas mensuales de un par tienda-producto |
| POST | `/predict_multiple_rows` | Predice de 1 a 1,000 pares. Una fila inválida no detiene el lote |

### Ejemplo con curl

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
  -H "Content-Type: application/json" \
  -d '{"date_block_num": 34, "shop_id": 5, "item_id": 5037, "item_category_id": 19,
       "cnt_lag_1": 0, "cnt_lag_2": 1, "cnt_lag_3": 3, "cnt_lag_6": 1, "cnt_lag_12": 1,
       "item_cnt_lag_1": 25, "item_cnt_lag_2": 108, "item_cnt_lag_3": 119,
       "item_cnt_lag_6": 87, "item_cnt_lag_12": 65,
       "shop_cnt_lag_1": 1029, "shop_cnt_lag_12": 1303, "cat_cnt_lag_1": 2435,
       "shop_cat_cnt_lag_1": 75, "shop_cat_cnt_lag_12": 77,
       "item_price_last": 1499.0, "item_age": 14, "pair_age": 14,
       "month": 10, "days_in_month": 30}'
```

> En PowerShell usa `curl.exe` (no el alias `curl`), o el archivo de ejemplo: `curl.exe -X POST http://127.0.0.1:8000/predict_multiple_rows -H "Content-Type: application/json" -d "@models/ejemplo_entrada.json"`.

Respuesta (200):

```json
{"uuid": "d52a0ebc-db86-4a21-85a2-a0028d111b5d", "item_cnt_month": 0.5182, "timestamp": "2026-12-09 20:10:36"}
```

`/predict_multiple_rows` recibe un **arreglo JSON sin llave contenedora** y devuelve una lista en el mismo orden de la entrada:

```json
[{"uuid": "…", "item_cnt_month": 0.5182, "timestamp": "2026-12-09 20:11:02", "error": null},
 {"uuid": "…", "item_cnt_month": null,   "timestamp": "2026-12-09 20:11:02", "error": "item_id: la columna es numérica y trae texto"}]
```

### Códigos de error

| Código | Cuándo |
|---|---|
| 422 | Falta una columna obligatoria o una columna numérica trae texto. En el lote, también si el cuerpo no es un arreglo, está vacío o tiene más de 1,000 pares. El cuerpo trae `detail` con la columna y la causa en español |
| 500 | El modelo genera un valor no numérico o infinito |
| 503 | El modelo no se pudo cargar al iniciar el API |

## Columnas de entrada

Las **24 columnas son obligatorias**: deben venir en el JSON aunque sea con `null`. Las columnas adicionales se ignoran.

Los lags y el resto de variables los calculó el pipeline del Proyecto 2 a partir del historial mensual. En el producto los calcula la web app, que permite editarlos.

| Columna | Descripción | Tipo | Valores válidos | Si llega `null` |
|---|---|---|---|---|
| `date_block_num` | Mes consecutivo a predecir (0 = ene-2013, 34 = nov-2015) | entero | 0–34 (34 = mes de test) | El modelo lo ignora (se elimina en el pipeline) |
| `shop_id` | ID de la tienda | entero | 57 IDs vistos (0–59, sin 0, 1 y 11, que se unificaron con 57, 58 y 10) | El pipeline imputa la ciudad más frecuente |
| `item_id` | ID del producto | entero | 0–22169 | El modelo lo ignora (se elimina en el pipeline) |
| `item_category_id` | ID de la categoría del producto | entero | 0–83 | El pipeline imputa el grupo de categoría más frecuente |
| `cnt_lag_k` (k = 1, 2, 3, 6, 12) | Unidades vendidas del par tienda-producto hace *k* meses (recortadas a [0, 20]) | decimal | 0–20 | El API imputa 0 (sin ventas) |
| `item_cnt_lag_k` (k = 1, 2, 3, 6, 12) | Unidades del producto en todas las tiendas hace *k* meses | decimal | 0–962 | El API imputa 0 |
| `shop_cnt_lag_1`, `shop_cnt_lag_12` | Unidades de la tienda hace 1 y 12 meses | decimal | 0–12,942 | El API imputa 0 |
| `cat_cnt_lag_1` | Unidades de la categoría (todas las tiendas) hace 1 mes | decimal | 0–33,542 | El API imputa 0 |
| `shop_cat_cnt_lag_1`, `shop_cat_cnt_lag_12` | Unidades de la categoría en la tienda hace 1 y 12 meses | decimal | 0–3,358 | El API imputa 0 |
| `item_price_last` | Último precio promedio mensual conocido del producto (rublos) | decimal | 0.1–50,999 | El pipeline imputa la mediana (producto nuevo) |
| `item_age` | Meses desde la primera venta del producto | decimal | 1–34 | El pipeline imputa 0 y marca el faltante (producto nuevo) |
| `pair_age` | Meses desde la primera venta del par tienda-producto | decimal | 1–34, ≤ `item_age` | El pipeline imputa 0 y marca el faltante (par nuevo) |
| `month` | Mes del año del mes a predecir (0 = enero … 11 = diciembre) | entero | 0–11 (= `date_block_num % 12`) | XGBoost lo trata como faltante |
| `days_in_month` | Días del mes a predecir | entero | 28–31 | XGBoost lo trata como faltante |

**Validación:** el API valida la presencia y el tipo de cada columna, pero **no** la coherencia entre columnas (por ejemplo, que `month` corresponda a `date_block_num` o que la categoría sea la del producto). Esa validación le corresponde a la web app.

## Registro (logs)

Cada solicitud se registra en **`logs/api.log`** (un solo archivo) con su `uuid`, la entrada y la predicción. También se registran como `WARNING`:

- tiendas, productos o categorías **no vistos** en el entrenamiento;
- **valores imputados**, ya sea por el API (lags nulos → 0) o por el pipeline;
- valores **fuera del rango observado** en el entrenamiento;
- predicciones **fuera del rango esperado** [0, 20].

El API no rechaza valores raros: los advierte en el log y responde igual.

## El archivo del modelo

La web app que consume este API está en
[predict_future_sales_webapp](https://github.com/25001013-star/predict_future_sales_webapp).

`models/pipeline_api.pkl` (8.5 MB) **se incluye en el repositorio**. Se generó desde el [repo de investigación](https://github.com/25001013-star/fs-pd-predict-future-sales) con:

```bash
python -m predict_future_sales.export_product --api-dir ../predict_future_sales_api --webapp-dir ../predict_future_sales_webapp
```

Es el `pipeline_completo.pkl` del Proyecto 2 **sin su primer paso** (`crear_lags`, que calculaba los lags desde el historial guardado dentro del pkl). El resto (14 pasos: mapeos, imputación, codificación, outliers, transformaciones, escalado y XGBoost) está intacto y ajustado. El script de exportación verifica que ambos pipelines den **exactamente la misma predicción**.

- `models/metadata.json`: columnas, IDs vistos y rangos usados para las advertencias.
- `models/ejemplo_entrada.json`: 5 filas reales de noviembre 2015 para probar.
- `predict_future_sales/`: copia mínima de las dos clases propias del pipeline (`Mapper` y `ClippedRegressor`), necesaria para que `joblib` cargue el pkl sin instalar el repo de investigación.

Las versiones de `requirements.txt` (scikit-learn 1.9.1, feature-engine 1.9.4 y xgboost 3.2.0) son las mismas del entrenamiento.

## Estructura

```
app/
├── main.py      # FastAPI: endpoints, manejo de errores 422/500/503
├── schemas.py   # Pydantic: 24 columnas obligatorias (aceptan null)
├── model.py     # Carga del pkl (una sola vez), advertencias y predicción
├── logger.py    # logs/api.log
└── config.py    # Rutas y listas de columnas
models/          # pipeline_api.pkl, metadata.json, ejemplo_entrada.json
predict_future_sales/  # Clases propias del pipeline (para cargar el pkl)
tests/           # pytest
```
