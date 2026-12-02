import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from model import ENTRADAS, URL_AUTOS
from predict import load_model

def contexto():
    modelo, seleccion = load_model()
    ruta = Path("artifacts/datos_s17.csv")

    # Se guardan y comparan los bytes originales: to_csv los reescribiría y cambiaría el hash
    if ruta.exists():
        contenido = ruta.read_bytes()
    else:
        with urlopen(URL_AUTOS, timeout=30) as f:
            contenido = f.read()

    if hashlib.sha256(contenido).hexdigest() != seleccion["data_sha256"]:
        raise ValueError("Los datos han sido modificados.")

    if not ruta.exists():
        ruta.parent.mkdir(exist_ok=True)
        ruta.write_bytes(contenido)

    datos = pd.read_csv(io.BytesIO(contenido))

    desarrollo, test = train_test_split(datos, test_size=0.2, random_state=seleccion["parametros"]["seed"])

    return modelo, seleccion, desarrollo, test


def guardar(nombre, seleccion, resultado):
    informe = { "run_id": seleccion["run_id"], "datos_sha256": seleccion["data_sha256"], **resultado }
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/s17_{nombre}.json").write_text(json.dumps(informe, indent=2, allow_nan=False), encoding="utf-8")


def evaluar(modelo, seleccion, test):
    pred = modelo.predict(test[ENTRADAS])
    filas = test.assign(error_abs=abs(pred - test["mpg"]))
    grupos = filas.groupby("origin").agg(n=("mpg", "size"), mae_mpg=("error_abs", "mean"))
    metricas = {
        "mae_mpg": float(mean_absolute_error(test["mpg"], pred)),
        "rmse_mpg": float(root_mean_squared_error(test["mpg"], pred)),
        "r2": float(r2_score(test["mpg"], pred)),
    }

    guardar("evaluacion", seleccion, {
        "n_test": len(test),
        **metricas,
        "grupos": grupos.to_dict(orient="index"),
    })

    print(pd.Series(metricas).round(3))
    print(grupos.round(3))


def importancia_global(modelo, seleccion, test):
    importancias = permutation_importance(
        modelo,
        test[ENTRADAS],
        test["mpg"],
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=seleccion["parametros"]["seed"],
    )
    guardar("importancia_global", seleccion, {
        "importancias": importancias.importances_mean.tolist(),
        "features": ENTRADAS,
    })
    tabla = pd.DataFrame(
        {"media": importancias.importances_mean, "std": importancias.importances_std},
        index=ENTRADAS,
    )
    tabla = tabla.sort_values(by="media", ascending=False)
    guardar("permutacion", seleccion, tabla.to_dict())
    print(tabla.round(3))

    # barh dibuja de abajo arriba: se invierte para que la más importante quede arriba
    tabla.iloc[::-1].plot.barh(y="media", xerr="std", legend=False, figsize=(7, 4))
    plt.xlabel("Aumento del MAE (mpg)")
    plt.tight_layout()
    plt.savefig("reports/s17_importancia_global.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    modelo, seleccion, desarrollo, test = contexto()
    evaluar(modelo, seleccion, test)
    importancia_global(modelo, seleccion, test)
