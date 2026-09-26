from __future__ import annotations
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "skytek",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    "ingestion",
    schedule="0 6 * * *",
    start_date=datetime(2026, 9, 26),  # pinned near now to suppress backfill
    catchup=False,
    default_args=default_args,
    tags=["skytek", "ingestion"],
) as dag:
    load = BashOperator(task_id="load", bash_command="cd /opt/airflow && python -m pipelines.load")
    preprocess = BashOperator(task_id="preprocess", bash_command="cd /opt/airflow && python -m pipelines.preprocess")
    features = BashOperator(task_id="features", bash_command="cd /opt/airflow && python -m pipelines.features")
    load >> preprocess >> features