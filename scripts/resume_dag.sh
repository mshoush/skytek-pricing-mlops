#!/usr/bin/env bash
# Resume the latest run of a DAG from where it failed.
#
#   - run succeeded        -> no-op
#   - run failed/running   -> clear failed tasks, wait for the run to finish
#   - no run yet           -> trigger fresh, wait
set -euo pipefail

DAG_ID="${1:?usage: resume_dag.sh <dag_id> [timeout_mins] [poll_secs]}"
TIMEOUT_MINS="${2:-480}"
POLL="${3:-30}"
TIMEOUT=$((TIMEOUT_MINS * 60))

latest() {
    airflow dags list-runs -d "$DAG_ID" -o plain 2>/dev/null | tail -n +2 | head -1
}

run_id=$(latest | awk '{print $2}')
state=$(latest | awk '{print $3}')
exec_date=$(latest | awk '{print $4}')

if [ -z "${run_id:-}" ]; then
    echo "    no prior run — triggering fresh"
    airflow dags trigger "$DAG_ID" >/dev/null 2>&1
    sleep 5
    run_id=$(latest | awk '{print $2}')
elif [ "$state" = "success" ]; then
    echo "    already succeeded: $run_id"
    exit 0
else
    echo "    resuming run_id=$run_id (state=$state)"
    # clear every task that is failed OR blocked by a failed upstream
    failed=$(airflow tasks states-for-dag-run "$DAG_ID" "$run_id" 2>/dev/null \
        | grep -E "failed|upstream_failed" \
        | awk -F'|' '{gsub(/^ +| +$/,"",$3); print $3}' || true)
    for t in $failed; do
        echo "      clearing: $t"
        airflow tasks clear "$DAG_ID" -s "$exec_date" -e "$exec_date" -t "$t" -y >/dev/null 2>&1 || true
    done
    echo "    waiting 25s for scheduler to pick up cleared tasks..."
    sleep 25
fi

[ -z "${run_id:-}" ] && { echo "    FAIL: no run_id"; exit 1; }

echo "    run_id: $run_id"
start_ts=$(date +%s)

while true; do
    dag_state=$(airflow dags list-runs -d "$DAG_ID" -o plain 2>/dev/null \
        | tail -n +2 | grep -F "$run_id" | awk '{print $3}' | head -1)
    active=$(airflow tasks states-for-dag-run "$DAG_ID" "$run_id" 2>/dev/null \
        | grep -cE "running|queued|scheduled" || true)
    failed=$(airflow tasks states-for-dag-run "$DAG_ID" "$run_id" 2>/dev/null \
        | grep -cE "failed|upstream_failed" || true)

    printf "    %s  dag=%-9s  active=%s  failed=%s\n" \
        "$(date +%H:%M:%S)" "${dag_state:-?}" "$active" "$failed"

    if [ "$dag_state" = "success" ]; then
        echo "    OK: $DAG_ID succeeded"
        exit 0
    fi

    # only treat as terminal failure when nothing is active and a task is failed
    if [ "$failed" -gt 0 ] && [ "$active" = "0" ]; then
        echo "    FAIL: $DAG_ID has $failed failed task(s), nothing running" >&2
        exit 1
    fi

    now=$(date +%s)
    if [ $((now - start_ts)) -ge "$TIMEOUT" ]; then
        echo "    FAIL: $DAG_ID timed out after ${TIMEOUT_MINS}m" >&2
        exit 1
    fi
    sleep "$POLL"
done
