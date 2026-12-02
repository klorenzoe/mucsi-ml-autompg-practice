python train.py --modelo knn --neighboors 5

MLFLOW_HOST="{CODESPACE_NAME}-5001.${GITHUB_CODESPACES_FORWARDING_DOMAIN}:-app.github.dev}"

mlflow server --host 0.0.0.0 --port 5001 --workers 1 --backend-store-uri sqlite://tracking/mlflow.db --artifacts