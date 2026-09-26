"""Inference monitoring DAG.

Runs every 6 hours:
  1. prepare_windows  — slice the current window from the processed dataset
  2. run_detection    — compute drift severity for that window
  3. branch           — critical → trigger retrain, else → no_retrain
"""
from __future__ import annotations

import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.utils.trigger_rule import TriggerRule

default_args = {
    "owner": "skytek",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

WINDOW_PATH = Path("/opt/airflow/data/windows/current.parquet")


def _branch(**context) -> str:
    sev = context["ti"].xcom_pull(task_ids="run_detection", key="combined_severity")
    if hasattr(sev, "value"):
        sev = sev.value
    sev = str(sev).lower() if sev is not None else ""
    print(f"[branch] combined_severity={sev!r} -> "
          f"{'trigger_retrain' if sev == 'critical' else 'no_retrain'}")
    return "trigger_retrain" if sev == "critical" else "no_retrain"


def _prepare_windows() -> None:
    """Skip cleanly when there is no window to process.

    A missing window is a cold-start condition, not a failure: the
    upstream pipeline hasn't produced one yet. Marking the task
    ``skipped`` (rather than ``failed``) keeps the DAG run green and
    cascades a skip to every downstream task.
    """
    if not WINDOW_PATH.exists():
        raise AirflowSkipException(
            f"No current window at {WINDOW_PATH}. "
            "Run `make drift-demo` on the host to generate one."
        )
    subprocess.run(["python", "-m", "scripts.prepare_windows"], check=True)


with DAG(
    "inference_monitoring",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 9, 26),  # pinned near now to suppress backfill
    catchup=False,
    default_args=default_args,
    tags=["skytek", "monitoring"],
) as dag:
    prepare = PythonOperator(
        task_id="prepare_windows",
        python_callable=_prepare_windows,
    )

    def _run_detection_main(**context):
        """Lazy import — avoids ModuleNotFoundError at DAG parse time.

        Airflow's parser doesn't reliably have /opt/airflow on sys.path,
        so importing `scripts` at module level fails. We import inside
        the callable instead, where the task runner's environment is
        fully set up.
        """
        from scripts.run_detection import main as _main
        return _main()

    detect = PythonOperator(
        task_id="run_detection",
        python_callable=_run_detection_main,
    )

    branch = BranchPythonOperator(
        task_id="branch",
        python_callable=_branch,
    )

    retrain = TriggerDagRunOperator(
        task_id="trigger_retrain",
        trigger_dag_id="training",
    )

    no_retrain = BashOperator(
        task_id="no_retrain",
        bash_command="echo 'no retrain needed'",
        trigger_rule=TriggerRule.ALL_DONE,
    )

    prepare >> detect >> branch >> [retrain, no_retrain]
