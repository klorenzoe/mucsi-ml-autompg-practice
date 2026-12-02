import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from model import EJEMPLO, ENTRADAS, SEED, URL_AUTOS, construir_pipeline

import mlflow
import mlflow.sklearn


def train(name, neighbors):
    with urlopen(URL_AUTOS, timeout=30) as res:
        content = res.read()
    digest = hashlib.sha256(content).hexdigest()
    data = pd.read_csv(io.BytesIO(content))

    dev, _ = train_test_split(data, test_size=0.2, random_state=SEED)
    X, y = dev[ENTRADAS], dev["mpg"]

    folds = list(KFold(n_splits=3, shuffle=True, random_state=SEED).split(X))

    pipeline = construir_pipeline(name, neighbors)

    maes = -cross_val_score(
        pipeline,
        X,
        y,
        cv=folds,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
        error_score="raise",
    )

    pipeline.fit(X, y)

    example = pd.DataFrame([EJEMPLO])
    for col in example.columns.difference(["origin"]):
        example[col] = example[col].astype(float)

    return pipeline, maes, digest, example


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["dummy", "knn"], default="knn")
    parser.add_argument("--neighbors", type=int, default=5)
    args = parser.parse_args()

    pipeline, maes, digest, example = train(args.model, args.neighbors)

    mlflow.set_tracking_uri("http://localhost:5001")
    mlflow.set_experiment("SESION 16 Auto MPG")
    with mlflow.start_run() as run:
        pipeline, maes, digest, ejemplo = train(args.model, args.neighbors)

        parameters = {"model": args.model, "seed": SEED, "folds": 3}
        if args.model == "knn":
            parameters["neighbors"] = args.neighbors

        mlflow.log_params(parameters)
        mlflow.log_metric("mae_cv", float(maes.mean()))
        mlflow.log_metric("std_cv", float(maes.std()))

        commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()
        mlflow.set_tag("git_commit", commit)
        mlflow.set_tag("datos_sha256", digest)
        mlflow.log_dict({"mae_for_fold": maes.tolist()}, "cv.json")

        info = mlflow.sklearn.log_model(pipeline, name="pipeline", code_paths=["model.py"], input_example=ejemplo, pip_requirements="requirements.txt")

        candidato = {
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "parametros": parameters,
            "mae_cv": float(maes.mean()),
            "data_sha256": digest,
            "git_commit": commit,
            "prediccion_ejemplo": float(pipeline.predict(example)[0])
        }

    Path("artifacts").mkdir(exist_ok=True)
    ruta = Path("artifacts") / f"{args.model}_{args.neighbors}.json"
    ruta.write_text(json.dumps(candidato, indent=2))
    print("Candidato:", ruta)

    print(
        {
            "model": args.model,
            "neighbors": args.neighbors if args.model == "knn" else None,
            "mae_cv": float(maes.mean()),
            "desviacion": float(maes.std()),
            "sha256": digest,
            "prediccion_ejemplo": float(pipeline.predict(example)[0]),
        }
    )
