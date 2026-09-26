"""Weekly Optuna tuning DAG.

Runs the (population × channel × family) tuning sweep. Heavy compute — the
Airflow container has 1 CPU, so this DAG dispatches to the host when the
`host_dispatch` flag is on (default), or runs in-process otherwise.

Logs every study to MLflow under `skytek_pricing_tuning`. Writes
`data/processed/v2/tuned_params.json`, which the training DAG consumes.
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

default_args = {
    "owner": "skytek",
    "retries": 0,                 # tuning is long; don't auto-retry
    "retry_delay": timedelta(minutes=30),
}

TUNED_PARAMS = Path("/opt/airflow/data/processed/v2/tuned_params.json")
HOST_DISPATCH = os.environ.get("TUNING_HOST_DISPATCH", "false").lower() == "true"


def _run_tuning() -> dict:
    """Run the tuning sweep, or wait for an externally-produced checkpoint.

    When TUNING_HOST_DISPATCH=true, this task expects the tuning to have
    been run on the host (`make tune`), and just verifies the checkpoint
    file exists. When false, it runs the sweep in-process.
    """
    import json

    if HOST_DISPATCH:
        if not TUNED_PARAMS.exists():
            raise RuntimeError(
                f"host_dispatch=true but {TUNED_PARAMS} not found. "
                f"Run `make tune` on the host first."
            )
        state = json.loads(TUNED_PARAMS.read_text())
        print(f"[tuning_dag] host-dispatch mode: {len(state)} checkpoints found")
        return state

    # in-process: run pipelines.tune_v2 as a subprocess so it inherits env
    result = subprocess.run(
        [sys.executable, "-m", "pipelines.tune_v2"],
        cwd="/opt/airflow",
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"tune_v2 exit code {result.returncode}")
    if TUNED_PARAMS.exists():
        return json.loads(TUNED_PARAMS.read_text())
    return {}


def _verify_checkpoint(ti=None) -> None:
    import json
    if not TUNED_PARAMS.exists():
        raise RuntimeError(f"{TUNED_PARAMS} missing after tuning")
    state = json.loads(TUNED_PARAMS.read_text())
    combos = len(state)
    tuned_ridges = sum(1 for v in state.values() if v.get("ridge"))
    tuned_cbs   = sum(1 for v in state.values() if v.get("catboost"))
    print(f"[tuning_dag] checkpoints: {combos} combos, "
          f"{tuned_ridges} ridges tuned, {tuned_cbs} catboosts tuned")
    if combos < 5:
        raise RuntimeError(f"only {combos} combos tuned — expected at least 5")


with DAG(
    "tuning",
    schedule="0 3 * * 0",         # weekly, Sunday 03:00 UTC
    start_date=datetime(2026, 9, 26),  # pinned near now to suppress backfill
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["skytek", "tuning"],
) as dag:

    tune = PythonOperator(
        task_id="tune_families",
        python_callable=_run_tuning,
        execution_timeout=timedelta(hours=4),
    )

    verify = PythonOperator(
        task_id="verify_checkpoint",
        python_callable=_verify_checkpoint,
    )

    tune >> verify
