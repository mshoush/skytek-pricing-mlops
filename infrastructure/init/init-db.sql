-- Runs once on first Postgres container init.
-- Creates the MLflow database and seeds the experiments Skytek uses.
-- Airflow uses the default `mlops` DB; MLflow uses a separate `mlflow` DB.

CREATE DATABASE mlflow;
GRANT ALL PRIVILEGES ON DATABASE mlflow TO mlops;

-- Seed the three experiments Skytek's pipeline expects. MLflow's schema
-- is created by `mlflow db upgrade` on the MLflow container's first boot,
-- but we can't insert into experiments until then. So the seed is done
-- by the MLflow container itself, not here (see mlflow Dockerfile CMD).
