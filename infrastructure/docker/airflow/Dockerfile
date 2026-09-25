FROM apache/airflow:2.9.3-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 build-essential && rm -rf /var/lib/apt/lists/*
USER airflow

COPY pyproject.toml /tmp/pyproject.toml
RUN pip install --no-cache-dir "apache-airflow==2.9.3" \
    pandas numpy scikit-learn==1.5.2 scipy pyyaml joblib \
    mlflow==2.16.2 pyarrow requests prometheus-client \
    xgboost lightgbm catboost optuna evidently
# Not using AWS operators; drop the provider to silence pyOpenSSL GEN_EMAIL import errors
RUN pip uninstall -y apache-airflow-providers-amazon || true
