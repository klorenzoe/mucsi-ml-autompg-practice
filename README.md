# mucsi-ml-autompg-practice

Regresión de `mpg` (consumo) sobre el dataset Auto MPG con un pipeline de scikit-learn: baseline `DummyRegressor` vs. `KNeighborsRegressor`, evaluados con MAE en validación cruzada (3 folds).

## Estructura

```
model.py            # constantes, limpieza (preparar_autos) y construir_pipeline
train.py            # descarga datos, CV, entrenamiento final y predicción de ejemplo
predict.py          # descarga y verifica el modelo seleccionado (load_model)
api.py              # servicio de predicción (FastAPI)
seleccion.json      # run de MLflow elegido para servir
up.sh               # levanta el servidor de MLflow
artifacts/          # candidatos de cada entrenamiento y modelo exportado (model_selected/)
tests/              # tests de la API
tracking/           # base de datos y artefactos de MLflow (se crea sola)
```

## Comandos

Todos se ejecutan desde la raíz del repo.

### Preparar el entorno

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest httpx   # solo para los tests
```

En cada terminal nueva hay que volver a activar el entorno con `source .venv/bin/activate`; si no, `python` no encuentra `fastapi`, `mlflow`, etc. Para salir: `deactivate`.

### Levantar MLflow

```bash
bash up.sh
```

UI en `http://localhost:5001`. En Codespaces, el host del puerto reenviado se detecta solo; para usar otro:

```bash
MLFLOW_HOST=otro.host bash up.sh
```

### Entrenar

```bash
# baseline
python train.py --model dummy

# KNN (por defecto 5 vecinos)
python train.py --model knn
python train.py --model knn --neighbors 10
```

Salida:

| Campo | Significado |
|---|---|
| `mae_cv` | MAE medio en validación cruzada |
| `mae_std` | desviación estándar del MAE entre folds |
| `sha256` | hash del CSV descargado (reproducibilidad) |
| `example_prediction` | `mpg` predicho para el coche de `EXAMPLE` |

El KNN debe tener un `mae_cv` claramente menor que el dummy.

Cada entrenamiento deja su candidato en `artifacts/<modelo>_<vecinos>.json`. Copia el elegido a `seleccion.json` en la raíz del repo; es el modelo que servirá la API.

## Servicio de predicción

### 1. Exportar el modelo seleccionado

Con el servidor de MLflow levantado:

```bash
python predict.py
```

Descarga el modelo de `seleccion.json` en `artifacts/model_selected/` (solo si aún no existe), guarda dentro una copia de la selección e imprime la predicción del coche de ejemplo. Para cambiar de modelo, borra `artifacts/model_selected/` y vuelve a ejecutarlo.

Al arrancar, la API comprueba con `load_model()` que:

- el `run_id` exportado coincide con el de `seleccion.json`;
- la predicción del coche de ejemplo coincide con `prediccion_ejemplo`.

Si alguna comprobación falla, la API no arranca.

### 2. Levantar la API

```bash
uvicorn api:app --reload --port 8000
```

- `http://localhost:8000/docs`: documentación interactiva (Swagger).
- `GET /health`: devuelve `{"status": "ok"}`.

### Contrato de `POST /predict`

Entrada (`Vehiculo`): se rechaza con **422** cualquier campo extra o valor fuera de rango.

| Campo | Tipo | Regla |
|---|---|---|
| `cylinders` | int | 1–16 |
| `displacement` | float | ≥ 0 |
| `horsepower` | float \| null | ≥ 0, opcional (se imputa si falta) |
| `weight` | float | > 0 (libras) |
| `acceleration` | float | > 0 |
| `year` | int | año del modelo en 2 cifras (p. ej. `78`) |
| `origin` | `"USA"` \| `"Europe"` \| `"Japan"` | |

Salida (`Prediccion`):

| Campo | Tipo | Significado |
|---|---|---|
| `prediction_mpg` | float | consumo predicho (> 0, nunca NaN/inf) |
| `model_run_id` | str | `run_id` de MLflow del modelo servido |
| `unit` | `"mpg"` | unidad de la predicción |

Ejemplo:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"cylinders": 4, "displacement": 140, "horsepower": 90, "weight": 2500,
       "acceleration": 16, "year": 78, "origin": "USA"}'
```

```json
{"prediction_mpg": 25.54, "model_run_id": "07e57ca0b51e418f90eb830b6cd1ebb8", "unit": "mpg"}
```

## Tests

Necesitan el modelo ya exportado en `artifacts/model_selected/` (paso 1). No hace falta tener MLflow ni uvicorn en marcha: `TestClient` levanta la API en memoria.

```bash
source .venv/bin/activate
python -m pytest -q tests
```

Cubren:

- `/health`;
- que `/predict` devuelve `unit == "mpg"`, el `run_id` de `seleccion.json` y la predicción de referencia;
- que se rechazan con 422 un campo extra (incluido `mpg`), `cylinders=0`, `weight=0` y un `origin` desconocido.
