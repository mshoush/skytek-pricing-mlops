from __future__ import annotations
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "skytek",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    "training",
    schedule="0 4 * * 1",  # weekly, Monday 04:00
    start_date=datetime(2026, 9, 26),  # pinned near now to suppress backfill
    catchup=False,
    default_args=default_args,
    tags=["skytek", "training"],
) as dag:
    train = BashOperator(task_id="train", bash_command="cd /opt/airflow && python -m pipelines.train")
    route = BashOperator(task_id="route", bash_command="cd /opt/airflow && python -m pipelines.route")
    evaluate = BashOperator(task_id="evaluate", bash_command="cd /opt/airflow && python -m pipelines.evaluate")
    promote = BashOperator(task_id="promote", bash_command="cd /opt/airflow && python -m pipelines.promote")
    train >> route >> evaluate >> promote