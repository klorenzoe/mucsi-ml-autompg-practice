import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

VEHICULO = {
    "cylinders": 4,
    "displacement": 140.0,
    "horsepower": 90.0,
    "weight": 2500.0,
    "acceleration": 16.0,
    "year": 78,
    "origin": "USA",
}


@pytest.fixture(scope="module")
def selection():
    return json.loads((RAIZ / "seleccion.json").read_text())


@pytest.fixture(scope="module")
def client():
    # load_model() usa rutas relativas a la raíz del repo
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(RAIZ)
        from api import app

        with TestClient(app) as c:  # el "with" ejecuta el lifespan (carga el modelo)
            yield c


def test_health(client):
    respuesta = client.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"status": "ok"}


def test_prediction(client, selection):
    respuesta = client.post("/predict", json=VEHICULO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["unit"] == "mpg"
    assert cuerpo["model_run_id"] == selection["run_id"]
    assert cuerpo["prediction_mpg"] == pytest.approx(selection["prediccion_ejemplo"], rel=1e-5)


def test_campo_extra_rechazado(client):
    respuesta = client.post("/predict", json={**VEHICULO, "color": "rojo"})
    assert respuesta.status_code == 422


def test_valor_invalido_rechazado(client):
    respuesta = client.post("/predict", json={**VEHICULO, "cylinders": 0})
    assert respuesta.status_code == 422


def test_origen_desconocido_rechazado(client):
    respuesta = client.post("/predict", json={**VEHICULO, "origin": "Mars"})
    assert respuesta.status_code == 422


@pytest.mark.parametrize("cambio", [{"weight": 0.0}, {"mpg": 30.0}])
def test_entrada_invalida(client, cambio):
    respuesta = client.post("/predict", json={**VEHICULO, **cambio})
    assert respuesta.status_code == 422

def test_potencia_ausente(client):
    respuesta = client.post("/predict", json={**VEHICULO, "horsepower": None})
    assert respuesta.status_code == 200
    assert respuesta.json()["prediction_mpg"] > 0