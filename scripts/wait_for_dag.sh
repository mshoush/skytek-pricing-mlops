#!/usr/bin/env bash
# Wait for the latest DAG run to reach a terminal state.
# Usage: wait_for_dag.sh <dag_id> [timeout_secs] [poll_secs]
set -euo pipefail

DAG_ID="${1:?usage: wait_for_dag.sh <dag_id> [timeout_mins] [poll_secs]}"
TIMEOUT_MINS="${2:-480}"
TIMEOUT=$((TIMEOUT_MINS * 60))
POLL="${3:-30}"

# Clear any queued/running/scheduled runs so a backfill can't race our trigger
for run_id in $(airflow dags list-runs -d "$DAG_ID" -o plain 2>/dev/null \
                  | tail -n +2 \
                  | awk '$3 ~ /queued|running|scheduled/ {print $2}'); do
    echo "    clearing prior run: $run_id"
    airflow tasks clear "$DAG_ID" -s "$run_id" -e "$run_id" -y >/dev/null 2>&1 || true
done

echo "    triggering $DAG_ID..."
airflow dags trigger "$DAG_ID" >/dev/null 2>&1

# Give the scheduler a moment to create the run, then grab its id
sleep 5
run_id="$(airflow dags list-runs -d "$DAG_ID" -o plain 2>/dev/null \
            | tail -n +2 | head -1 | awk '{print $2}')"

if [ -z "${run_id:-}" ]; then
    echo "FAIL: no run found for $DAG_ID after trigger" >&2
    exit 1
fi

echo "    run_id: $run_id"
start_ts=$(date +%s)

while true; do
    state="$(airflow dags list-runs -d "$DAG_ID" -o plain 2>/dev/null \
        | tail -n +2 | grep -F "$run_id" | awk '{print $3}' | head -1)"

    printf "    %s  %s\n" "$(date +%H:%M:%S)" "${state:-unknown}"

    case "$state" in
        success) echo "    OK: $DAG_ID succeeded"; exit 0 ;;
        failed|upstream_failed)
            echo "    FAIL: $DAG_ID is $state" >&2
            exit 1
            ;;
    esac

    now=$(date +%s)
    if [ $((now - start_ts)) -ge "$TIMEOUT" ]; then
        echo "    FAIL: $DAG_ID timed out after ${TIMEOUT}s" >&2
        exit 1
    fi
    sleep "$POLL"
done
