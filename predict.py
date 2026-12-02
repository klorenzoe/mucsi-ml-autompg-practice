import json
from pathlib import Path
import  mlflow.artifacts
import mlflow.sklearn
import numpy as np
import pandas as pd
from model import EJEMPLO

def load_model():
    destiny = Path("artifacts") / "model_selected"
    seleccion = json.loads(Path("seleccion.json").read_text())
    copy = json.loads((destiny/"seleccion.json").read_text())

    if copy["run_id"] != seleccion["run_id"]:
        raise RuntimeError("The exporting correspond to another selection")

    modelo = mlflow.sklearn.load_model(str(destiny))
    control = float(modelo.predict(pd.DataFrame([EJEMPLO]))[0])

    if not np.isclose(control, float(seleccion["prediccion_ejemplo"]), rtol=1e-5, atol=1e-9):
        raise RuntimeError("The model prediction does not match the expected value")

    return modelo, seleccion

if __name__ == "__main__":
    seleccion = json.loads(Path("seleccion.json").read_text())
    destiny = Path("artifacts") / "model_selected"
    if not destiny.exists():
        mlflow.set_tracking_uri("http://localhost:5001")
        mlflow.artifacts.download_artifacts(artifact_uri=seleccion["model_uri"], dst_path=str(destiny))
        (destiny/"seleccion.json").write_text(json.dumps(seleccion))
    modelo, seleccion = load_model()
    print(modelo.predict(pd.DataFrame([EJEMPLO])))