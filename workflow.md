# Skytek Pricing MLOps — Workflow

Every command lives in the `Makefile`. You should rarely need to type
`docker compose ...` or `uv run ...` by hand. This document is the operating
manual for the stack: what to run, in what order, and what to do when a
component misbehaves.

---

## Table of contents

1. [First-time setup](#1-first-time-setup)
2. [Daily workflow](#2-daily-workflow)
3. [The stack — services and URLs](#3-the-stack--services-and-urls)
4. [Common tasks](#4-common-tasks)
5. [Airflow operations](#5-airflow-operations)
6. [MLflow operations](#6-mlflow-operations)
7. [Drift demo workflow](#7-drift-demo-workflow)
8. [Monitoring stack](#8-monitoring-stack)
9. [Troubleshooting](#9-troubleshooting)
10. [Cleanup and reset](#10-cleanup-and-reset)
11. [Reference — every make target](#11-reference--every-make-target)

---

## 1. First-time setup

From a clean checkout:

```bash
make setup          # installs uv, Python 3.11, deps, writes .env
make env-check      # verify .env has every required variable
make verify         # offline end-to-end check (no Docker)
make pipeline       # train + route + conformal + promote on the host
```

`make setup` will:
- install `uv` if missing
- install Python 3.11 via uv
- sync dependencies from `uv.lock`
- copy `.env.example` → `.env`
- append `AIRFLOW_UID=$(id -u)` so container processes can write to bind-mounted volumes

`make pipeline` produces the model artifacts the Docker stack will serve:
- `models/store/*.joblib` — per-segment models
- `models/routing_table.json` — routing decisions
- `models/conformal_q.json` — conformal intervals
- `data/processed/features.parquet` — for the dashboard

Bring up the Docker stack:

```bash
make up             # cached images, quick
# or, if this is the very first boot (or after code changes):
make rebuild        # rebuild all images then start
```

Wait ~2 minutes for Airflow's DB migration on first boot, then:

```bash
make smoke          # one-screen health check of all 8 services
```

If all endpoints return `200`, you're running.

---

## 2. Daily workflow

**Starting the day:**

```bash
cd ~/skytek-pricing-mlops
make up             # bring the stack up (no rebuild)
make smoke          # verify
```

**Making a prediction via the API:**

```bash
make api-health     # {"status": "ok", "model_loaded": true, ...}
make api-predict    # Gen11 / Grade B / 128 GB / B2B / October 2026
make api-info       # routing table + conformal q_hat
```

**Getting a full price sheet (host-side, no HTTP):**

```bash
make forecast       # October 2026 price sheet
make offer OFFER=neptune_2026_10
```

**Looking at the UIs:**

```bash
make dashboard-open    # → http://localhost:8501
make mlflow-ui         # → http://localhost:5000
make grafana-open      # → http://localhost:3000
```

**Running tests:**

```bash
make test
make lint
make fmt
```

**Ending the day:**

```bash
make down           # stop the stack (keeps volumes)
```

---

## 3. The stack — services and URLs

| Service | URL | Credentials | Purpose |
|---|---|---|---|
| Airflow | http://localhost:8080 | admin / admin | DAG orchestration |
| MLflow | http://localhost:5000 | — | Experiment tracking + model registry |
| FastAPI | http://localhost:8000 | — | Prediction API (`/docs` for OpenAPI) |
| Streamlit | http://localhost:8501 | — | 6-page data/model/drift dashboard |
| Grafana | http://localhost:3000 | admin / admin | Metrics dashboards |
| Prometheus | http://localhost:9090 | — | Metric scrape + alert evaluation |
| Pushgateway | http://localhost:9091 | — | Metrics pushed by Airflow |
| Postgres | — | mlops / mlops | Airflow + MLflow backend |

**Health check for the whole lot:**

```bash
make smoke          # containers + endpoints in one view
make stats          # live CPU/mem per container
make port-check     # confirm each published port is listening
```

---

## 4. Common tasks

### Rebuild just one service

After editing Python under `src/`, `pipelines/`, or `scripts/`:

```bash
make recreate-api           # rebuild + restart the API
make recreate-dashboard     # rebuild + restart Streamlit
```

Both images `COPY` the source at build time, so cached images won't pick up
your edits. Plain `make up` uses the cache.

### Rebuild everything

```bash
make rebuild        # docker compose up -d --build
```

### Full clean restart

```bash
make up-fresh       # down + rebuild + up
```

Use this when the stack is wedged and you want a known state.

### Tailing logs

```bash
make logs                       # all services, tail 200
make logs-api SVC=airflow       # one service, follow
make logs-api SVC=api TAIL=50   # one service, last 50, follow
```

### Environment

```bash
make env-check      # show which .env vars are set / missing
```

Required vars: `AIRFLOW_UID`, `POSTGRES_USER`, `POSTGRES_PASSWORD`,
`POSTGRES_DB`, `AIRFLOW_ADMIN_USER`, `AIRFLOW_ADMIN_PASSWORD`,
`GRAFANA_ADMIN_PASSWORD`.

---

## 5. Airflow operations

### Listing DAGs and runs

```bash
make airflow-dags                       # all DAGs
make airflow-runs DAG=training          # last runs for one DAG
make airflow-tasks DAG=training         # task states for the latest run
make airflow-states                     # alias for inference_monitoring
```

### Reading a task log

```bash
make airflow-task-log DAG=training TASK=train
make airflow-task-log DAG=inference_monitoring TASK=run_detection
make airflow-task-log DAG=ingestion TASK=features
```

Prints the path of the latest `attempt=N.log` and its last 50 lines.

### Retrying a run

```bash
make airflow-clear DAG=training         # clears today's runs, DAG re-runs
```

By default the clear covers the 2026-09-25 date range (the demo start date
in the DAG definitions). Edit the `airflow-clear` target's `-s`/`-e` if you
need a different window.

### Triggering

```bash
make airflow-trigger-ingestion
make airflow-trigger-training
make airflow-trigger-monitoring
make airflow-trigger-all                # all three at once
```

### Pause / unpause

```bash
make airflow-pause DAG=training
make airflow-unpause DAG=training
make airflow-unpause-all
```

Pause a DAG if it keeps failing on a cold start and you want to stop the
red rows while you fix something.

### Reloading DAG files from disk

Airflow picks up changes to `dags/` every 30 s. To force it:

```bash
make airflow-reload
```

### The three DAGs

**`ingestion`** — scheduled daily at 06:00 UTC
- `load` → `preprocess` → `features`
- Reads raw listings, writes `data/processed/features.parquet`

**`training`** — scheduled weekly, also triggered by `inference_monitoring`
- `train` → `route` → `evaluate` → `promote`
- Fits per-segment models, sets the `production` alias in MLflow

**`inference_monitoring`** — scheduled every 6 hours
- `prepare_windows` → `run_detection` → `branch` → `trigger_retrain` | `no_retrain`
- If drift severity is `critical`, kicks off `training`
- If a window file is missing, `prepare_windows` **skips** (not fails) and
  the whole run short-circuits to `skipped` — this is by design for cold
  starts

---

## 6. MLflow operations

### Registered models

```bash
make mlflow-models       # list registered model names + versions
make mlflow-aliases      # show the production alias per model
make mlflow-runs         # last 15 runs from the tracking server
```

### Promoting a version

```bash
make mlflow-promote VERSION=42
```

Sets `skytek_pricing@production = v42`. The API reads this alias on startup,
so restart it after promoting:

```bash
make recreate-api
```

### The MLflow UI

http://localhost:5000

- **Experiments** tab — all training runs, sortable by metric
- **Models** tab — registered models + aliases
- Individual run pages show params, metrics, and artifacts

---

## 7. Drift demo workflow

The demo path that exercises monitoring → branch → retrain end to end.

### One-command run

```bash
make drift-fire
```

This does four things:

1. Runs `make drift-demo` on the host to inject drift into
   `data/windows/current.parquet`
2. Clears the last `inference_monitoring` run so Airflow retries
3. Waits 5 seconds
4. Triggers `inference_monitoring`

Then:

```bash
sleep 60
make airflow-states
```

Expect the branch to fire `trigger_retrain` when severity is `critical`, and
the `training` DAG to kick off. Verify:

```bash
make airflow-runs DAG=training
make airflow-tasks DAG=training
```

### The pieces, individually

```bash
make drift-demo SCENARIO=covariate_shift    # also: concept_drift, label_shift
make drift-status                           # show current window stats
make drift-clear                            # clear last monitoring run
make drift-disable                          # turn off injection
```

### What `drift-fire` calls under the hood

| Step | Underlying target |
|---|---|
| Inject | `make drift-demo SCENARIO=$(SCENARIO)` |
| Clear | `make airflow-clear DAG=inference_monitoring` |
| Trigger | `make airflow-trigger-monitoring` |

All three use the same `SCENARIO` value, so `make drift-fire SCENARIO=concept_drift`
propagates cleanly.

---

## 8. Monitoring stack

### Prometheus

http://localhost:9090

**Targets** — http://localhost:9090/targets

Expected targets: `prometheus`, `pushgateway`, `api`. (If you have
`mlflow` in the scrape config and it's `DOWN`, that's because MLflow doesn't
expose `/metrics`; remove that job from
`infrastructure/docker/prometheus/prometheus.yml`.)

From the shell:

```bash
make prometheus-targets
```

**Graph** — http://localhost:9090/graph

Try these queries:

- `up` — which targets are alive
- `up{job="api"}` — just the API
- `drift_severity` — the value pushed by the monitoring DAG
- `http_request_duration_seconds_bucket` — API latency histogram

**Alerts** — http://localhost:9090/alerts

Rules defined in `infrastructure/docker/prometheus/alert_rules.yml`:
- `ApiDown` — critical
- `HighPredictionLatency` — warning
- `DriftDetected` — warning

### Pushgateway

http://localhost:9091

Shows metrics pushed by `scripts/run_detection.py`. After a monitoring run,
this is where `drift_*` metrics appear. From the shell:

```bash
make pushgateway-metrics
```

Empty output means the DAG hasn't run since the container started, or the
push failed. Run `make airflow-trigger-monitoring`, wait 60 s, retry.

### Grafana

http://localhost:3000 (admin / admin)

**Datasource** — Prometheus, provisioned automatically from
`infrastructure/grafana/provisioning/`. Verify under
**Connections → Data sources**.

**Create a dashboard:**

1. Left menu → **Dashboards → New → New dashboard**
2. **Add visualization** → pick the Prometheus datasource
3. Query `up` → Save
4. Repeat with `drift_severity` for a second panel

**Import a pre-built dashboard:**

1. Left menu → **Dashboards → New → Import**
2. ID `3662` (Prometheus 2.0 Overview) → Load → pick datasource → Import

---

## 9. Troubleshooting

### "Everything is broken"

In order:

```bash
make ps             # are containers actually up?
make smoke          # endpoints reachable?
make stats          # anything pegged at 100%?
make logs           # tail everything, look for the first error
```

### "Service X is unhealthy"

```bash
make logs-api SVC=api
make logs-api SVC=mlflow
make logs-api SVC=airflow
make logs-api SVC=postgres
```

Look for the first `ERROR` or traceback.

### "A DAG run failed"

```bash
make airflow-runs DAG=<dag>             # which run? what state?
make airflow-tasks DAG=<dag>            # which task? what state?
make airflow-task-log DAG=<dag> TASK=<task>   # what did it print?
```

### "Task X is `up_for_retry` and stuck"

```bash
make airflow-clear DAG=<dag>            # clear it, retrigger fresh
make airflow-trigger-<dag>
```

Or just wait — Airflow's retry is a fixed 2 min delay.

### "`make api-predict` returns `json_invalid`"

The Makefile recipe sends malformed JSON to curl. Check:

```bash
grep -A4 '^api-predict:' Makefile
```

The `-d '...'` line must be **one line of JSON with no trailing backslash
inside the single quotes**. See the working recipe in the Makefile.

### "`PermissionError` in a DAG task"

Container UID doesn't match host file ownership. Confirm:

```bash
make env-check | grep AIRFLOW_UID
docker compose exec -T airflow id
```

If they disagree, set `AIRFLOW_UID=$(id -u)` in `.env` and:

```bash
docker compose up -d --force-recreate airflow
```

### "Model is stale — API serving old version"

After `make mlflow-promote VERSION=N`:

```bash
make recreate-api
make api-health     # check the model_version field
```

The API resolves the `production` alias **once at startup**. Restarting is
required.

### "MLflow shows 404 on /metrics"

MLflow doesn't expose Prometheus metrics. Remove that job from
`infrastructure/docker/prometheus/prometheus.yml`:

```bash
grep -n "mlflow" infrastructure/docker/prometheus/prometheus.yml
```

Then `make restart`.

### "Too much AWS provider noise in Airflow logs"

Add to `infrastructure/docker/airflow/Dockerfile`:

```dockerfile
RUN pip uninstall -y apache-airflow-providers-amazon || true
```

Then `make rebuild`.

---

## 10. Cleanup and reset

### Soft reset (keeps Docker volumes)

```bash
make data-clean      # wipe data/, models/, reports/, mlruns/
make pipeline        # rebuild models on the host
make drift-demo      # recreate the current window
```

### Hard reset

```bash
make nuke            # docker compose down + docker volume prune
make up-fresh        # clean rebuild
make pipeline        # regenerate host-side artifacts
make drift-demo
```

This wipes Postgres data (Airflow history + MLflow tracking runs). Only use
when you want a truly clean slate.

### Docker housekeeping

```bash
make docker-prune    # docker system prune -f
```

### Regenerate one thing

```bash
make data-reset      # just recreate data/ dir structure
make reports-clean   # empty reports/
make mlruns-clean    # empty local mlruns/
make routing-evidence  # rebuild backtest_evidence.csv from backtest_oos.parquet
```

---

## 11. Reference — every make target

### Setup

| Target | Effect |
|---|---|
| `make setup` | uv + Python + deps + .env |
| `make sync` | re-sync from `uv.lock` |
| `make lock` | refresh `uv.lock` |
| `make upgrade` | upgrade all deps, re-lock |
| `make env-setup` | write `.env` from `.env.example` |
| `make env-check` | audit `.env` for required vars |
| `make clean-env` | remove `.venv` and re-sync |

### Stack

| Target | Effect |
|---|---|
| `make up` | bring up (uses cached images) |
| `make rebuild` | rebuild all images, bring up |
| `make up-fresh` | down + rebuild + up |
| `make down` | stop |
| `make logs` | tail all services |
| `make logs-api SVC=x` | tail one service |
| `make ps` | container status |
| `make stats` | live resource usage |
| `make smoke` | health check (containers + endpoints) |
| `make port-check` | confirm ports are listening |
| `make restart` | restart all containers |
| `make recreate-api` | rebuild + restart API |
| `make recreate-dashboard` | rebuild + restart dashboard |

### Pipeline (host)

| Target | Effect |
|---|---|
| `make pipeline` | full pipeline |
| `make pipeline-<stage>` | one stage |
| `make forecast` | October 2026 price sheet |
| `make offer OFFER=x` | evaluate an offer |
| `make verify` | offline end-to-end check |
| `make verify-config` | validate YAML configs |

### Airflow

| Target | Effect |
|---|---|
| `make airflow-dags` | list DAGs |
| `make airflow-runs DAG=x` | recent runs for a DAG |
| `make airflow-tasks DAG=x` | task states for latest run |
| `make airflow-states` | alias for `inference_monitoring` |
| `make airflow-task-log DAG=x TASK=y` | read the task's log |
| `make airflow-clear DAG=x` | clear latest run |
| `make airflow-trigger-ingestion` | trigger ingestion |
| `make airflow-trigger-training` | trigger training |
| `make airflow-trigger-monitoring` | trigger monitoring |
| `make airflow-trigger-all` | all three |
| `make airflow-reload` | reserialize DAGs |
| `make airflow-pause DAG=x` | pause |
| `make airflow-unpause DAG=x` | unpause |
| `make airflow-unpause-all` | unpause all |
| `make airflow-logs` | tail Airflow service |

### MLflow

| Target | Effect |
|---|---|
| `make mlflow-models` | list registered models |
| `make mlflow-aliases` | show aliases |
| `make mlflow-runs` | last 15 runs |
| `make mlflow-promote VERSION=N` | set production alias |

### API + UI

| Target | Effect |
|---|---|
| `make api-health` | `/health` |
| `make api-predict` | POST a sample prediction |
| `make api-info` | routing + q_hat |
| `make api-metrics` | `/metrics` |
| `make dashboard-open` | print Streamlit URL |
| `make dashboard-health` | HTTP 200 check |

### Monitoring

| Target | Effect |
|---|---|
| `make prometheus-targets` | target states |
| `make pushgateway-metrics` | current metrics |
| `make grafana-open` | print Grafana URL |

### Drift

| Target | Effect |
|---|---|
| `make drift-demo SCENARIO=x` | inject drift |
| `make drift-fire` | demo + clear + trigger |
| `make drift-clear` | clear monitoring run |
| `make drift-disable` | disable injection |
| `make drift-status` | current window stats |

### Database

| Target | Effect |
|---|---|
| `make db-tables` | list tables |
| `make db-shell` | interactive psql |

### Dev

| Target | Effect |
|---|---|
| `make test` | pytest |
| `make test-slow` | pytest with `@slow` |
| `make lint` | ruff check |
| `make fmt` | ruff check --fix |
| `make typecheck` | mypy (if installed) |

### Cleanup

| Target | Effect |
|---|---|
| `make data-clean` / `make clean` | wipe data, models, reports, mlruns |
| `make data-reset` | recreate dir structure |
| `make reports-clean` | empty `reports/` |
| `make mlruns-clean` | empty local `mlruns/` |
| `make nuke` | down + volume prune |
| `make docker-prune` | `docker system prune` |

### Diagnostics

| Target | Effect |
|---|---|
| `make doctor` | versions of everything |
| `make help` | list targets |

---

## Quick reference card

The five commands you'll actually type 90% of the time:

```bash
make up                    # start
make smoke                 # verify
make airflow-trigger-all   # run all DAGs
make dashboard-open        # look at the UI
make down                  # stop
```

When something breaks:

```bash
make ps
make smoke
make logs-api SVC=<the-failing-thing>
make airflow-task-log DAG=<dag> TASK=<task>
```

When you want a fresh start:

```bash
make up-fresh
```