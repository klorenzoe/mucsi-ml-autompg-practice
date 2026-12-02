from functools import partial
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fastapi.testclient import TestClient

from api import app
from auditar import contexto, guardar
from model import ENTRADAS, EJEMPLO

ORIGENES = { "usa": 1, "europe": 2, "japan": 3}
ORIGENES_API = {"usa": "USA", "europe": "Europe", "japan": "Japan"}


def a_formato_api(vehiculo):
    # El modelo usa model_year y origin en minúsculas; la API, year y "USA"/"Europe"/"Japan"
    datos = dict(vehiculo)
    datos["year"] = datos.pop("model_year")
    datos["origin"] = ORIGENES_API[datos["origin"]]
    return datos

def consultar_api(vehiculos):
    respuestas = []

    with TestClient(app) as client:
        for vehiculo in vehiculos:
            respuesta = client.post("/predict", json=a_formato_api(vehiculo))
            respuesta.raise_for_status()
            respuestas.append(respuesta.json())
    return respuestas

def codificar(tabla):
    copia = tabla[ENTRADAS].copy()
    copia["origin"] = copia["origin"].map(ORIGENES)
    return copia.to_numpy(dtype=float)

def predecir_shap(modelo, matriz):
    tabla = pd.DataFrame(matriz, columns=ENTRADAS)
    tabla["origin"] = tabla["origin"].map({v: k for k, v in ORIGENES.items()})
    if tabla.origin.isna().any():
        raise ValueError("Algunos valores de 'origin' no son válidos")

    return modelo.predict(tabla)

def calcular_shap(modelo, desarrollo, vehiculos, respuestas):
    fondo = desarrollo.sample(24, random_state=42)
    matriz = codificar(pd.DataFrame(vehiculos, columns=ENTRADAS))
    pred = np.array([r["prediction_mpg"] for r in respuestas])

    predictor = partial(predecir_shap, modelo)
    np.testing.assert_allclose(predictor(matriz), pred)

    explicador = shap.PermutationExplainer(
        predictor, codificar(fondo), feature_names=ENTRADAS, seed=42
    )

    valores = explicador(matriz, max_evals=75)

    # la respuesta de a API = base + 7 contribuciones de SHAP
    np.testing.assert_allclose(pred, valores.base_values + valores.values.sum(axis=1), rtol=1e-6)
    return valores

def graficar(valores, vehiculos):
    for i, vehiculo in enumerate(["control", "peso3000"]):
        local = shap.Explanation(
            values=valores.values[i],
            base_values=valores.base_values[i],
            data=codificar(pd.DataFrame([vehiculos[i]], columns=ENTRADAS))[0],
            feature_names=ENTRADAS,
        )
        shap.plots.waterfall(local, max_display=len(ENTRADAS), show=False)
        plt.savefig(f"reports/s17_waterfall_{vehiculo}.png", dpi=140, bbox_inches="tight")
        plt.close()

if __name__ == "__main__":
    modelo, selection, desarrollo, _ = contexto()
    vehiculos = [EJEMPLO, {**EJEMPLO, "weight": 3000}]
    respuestas = consultar_api(vehiculos)
    assert all(r["model_run_id"] == selection["run_id"] for r in respuestas)
    valores = calcular_shap(modelo, desarrollo, vehiculos, respuestas)
    graficar(valores, vehiculos)

    guardar("shap", selection, {"entradas": vehiculos, "respuestas": respuestas, "base_mpg": valores.base_values.tolist(), "variables": ENTRADAS, "shap_mpg": valores.values.tolist()})