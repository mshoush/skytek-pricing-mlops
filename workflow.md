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
5. [Pipeline orchestration](#5-pipeline-orchestration)
6. [Engine switching (v1 legacy ↔ v2 closure)](#6-engine-switching-v1-legacy--v2-closure)
7. [Airflow operations](#7-airflow-operations)
8. [MLflow operations](#8-mlflow-operations)
9. [Drift demo workflow](#9-drift-demo-workflow)
10. [Monitoring stack](#10-monitoring-stack)
11. [Troubleshooting](#11-troubleshooting)
12. [Cleanup and reset](#12-cleanup-and-reset)
13. [Reference — every make target](#13-reference--every-make-target)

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
- `models/store/*.joblib` (v1) or `models/store_v2/*.joblib` (v2) — per-segment models
- `models/routing_table.json` — routing decisions
- `data/conformal_q.json` — conformal intervals
- `data/processed/features.parquet` — for the dashboard

Which store the pipeline writes is decided by the `engine` key in
`configs/pipeline.yaml` — see [Engine switching](#6-engine-switching-v1-legacy--v2-closure).

Bring up the Docker stack:

```bash
make up             # cached images, quick — prints all URLs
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
make api-metrics    # /metrics (Prometheus exposition)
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

`make smoke` hits 7 HTTP endpoints (Postgres has no HTTP surface, so it's
only covered by the container-status half of the report). `make up` also
prints the full URL roster when it finishes.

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

Also useful:

```bash
make lock           # refresh uv.lock
make upgrade        # upgrade all deps, re-lock, re-sync
make clean-env      # rm -rf .venv uv.lock, then re-sync
```

---

## 5. Pipeline orchestration

There are two ways to run the pipeline: **host-side** (no Docker, trains on
the host) and **orchestrated** (drives the Airflow DAGs, waits for each to
finish, then reloads the API).

### Host-side

```bash
make pipeline            # all stages: load → train → route → evaluate → promote
make pipeline-load
make pipeline-preprocess
make pipeline-features
make pipeline-train
make pipeline-route
make pipeline-evaluate
make pipeline-promote
make pipeline-tune       # alias: make tune
make pipeline-offer      # offer-evaluation stage
```

These call `scripts/run_pipeline.py --stage <name>` directly, so they need
`uv` and the host venv but no Docker.

### Orchestrated — the two big ones

```bash
make pipeline-full       # closure/v2: ingestion → tuning → training → API reload  (~1–1.5 h)
make pipeline-fast       # legacy/v1:  ingestion → training → API reload           (~15–25 min)
make pipeline-resume     # continue each DAG from its last failed task
```

`pipeline-full` and `pipeline-fast` both:
1. Set the engine (`closure` or `legacy` respectively — override with `ENGINE=…`)
2. Unpause + trigger each DAG in order, polling until each completes
   (`PIPELINE_TIMEOUT_MINS=480`, `PIPELINE_POLL_INTERVAL=30` by default)
3. Rebuild the API image (`docker compose build --no-cache api`) and restart it
4. Print a completion report with UI URLs and quick checks

`pipeline-resume` runs `scripts/resume_dag.sh` inside the Airflow container
for each of `ingestion tuning training`, then reloads the API the same way.
Use this after fixing a failed task instead of re-running the full pipeline.

### Orchestrated — the small ones

```bash
make pipeline-tune-only     # run the tuning DAG only
make pipeline-train-only    # run the training DAG only
```

### Tunables

Override any of these on the command line:

| Variable | Default | Used by |
|---|---|---|
| `ENGINE` | varies | `engine-set`, `pipeline-full`, `pipeline-fast` |
| `PIPELINE_TIMEOUT_MINS` | `480` | `pipeline-full`, `pipeline-fast`, `pipeline-resume` |
| `PIPELINE_POLL_INTERVAL` | `30` | same |
| `DAG` | `inference_monitoring` | all `airflow-*` targets |
| `TASK` | `run_detection` | `airflow-task-log` |
| `SVC` | `api` | `logs-api` |
| `TAIL` | `200` | `logs`, `logs-api`, `airflow-logs` |

---

## 6. Engine switching (v1 legacy ↔ v2 closure)

Two model families ship with the repo, selected by the `engine` key in
`configs/pipeline.yaml`:

- **v1 / `legacy`** — fast single-model-per-segment store at `models/store/`
- **v2 / `closure`** — the tuning-driven closure engine at `models/store_v2/`

```bash
make engine                    # show the current value
make engine-v2                 # switch to v2 (closure)
make engine-v1                 # switch to v1 (legacy)
make engine-set ENGINE=legacy  # explicit form
make paths                     # show resolved paths for the active engine
```

`make paths` prints something like:

```
engine:        closure
is_v2:         True
evidence_csv:  reports/v2/backtest_evidence.csv
oos_parquet:   data/processed/v2/backtest_oos.parquet
model_store:   models/store_v2
```

After switching, the API needs to be restarted so it resolves the new store:

```bash
make recreate-api
```

The orchestrated pipelines select an engine automatically:
- `make pipeline-full` → forces `closure` (v2)
- `make pipeline-fast` → forces `legacy` (v1)

Override with `ENGINE=` on the command line.

---

## 7. Airflow operations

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
make airflow-clear DAG=training         # clears runs in the 2026-09-25 window, DAG re-runs
```

The clear uses `-s 2026-09-25 -e 2026-09-25` (the demo start date baked into
the DAG definitions). Edit the `airflow-clear` target's `-s`/`-e` if you
need a different window.

### Triggering

```bash
make airflow-trigger-ingestion
make airflow-trigger-tuning
make airflow-trigger-training
make airflow-trigger-monitoring
make airflow-trigger-all                # ingestion + training + monitoring
```

### Pause / unpause

```bash
make airflow-pause DAG=training
make airflow-unpause DAG=training
make airflow-unpause-all                # unpauses ingestion, training, inference_monitoring
```

Pause a DAG if it keeps failing on a cold start and you want to stop the
red rows while you fix something.

### Reloading DAG files from disk

Airflow picks up changes to `dags/` every 30 s. To force it:

```bash
make airflow-reload
```

### The DAGs

**`ingestion`** — scheduled daily at 06:00 UTC
- `load` → `preprocess` → `features`
- Reads raw listings, writes `data/processed/features.parquet`

**`tuning`** — the v2 closure engine's hyperparameter search. Run by
`pipeline-full` and `pipeline-tune-only`; skipped by `pipeline-fast`.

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

## 8. MLflow operations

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

```bash
make mlflow-ui          # prints http://localhost:5000
```

- **Experiments** tab — all training runs, sortable by metric
- **Models** tab — registered models + aliases
- Individual run pages show params, metrics, and artifacts

---

## 9. Drift demo workflow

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
| Clear | `make drift-clear` → `make airflow-clear DAG=inference_monitoring` |
| Trigger | `make airflow-trigger-monitoring` |

All three use the same `SCENARIO` value, so `make drift-fire SCENARIO=concept_drift`
propagates cleanly.

---

## 10. Monitoring stack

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

```bash
make grafana-open       # prints http://localhost:3000  (admin / admin)
```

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

## 11. Troubleshooting

### "Everything is broken"

In order:

```bash
make ps             # are containers actually up?
make smoke          # endpoints reachable?
make stats          # anything pegged at 100%?
make logs           # tail everything, look for the first error
```

If you suspect a stale image, `make rebuild` or `make up-fresh`.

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

### "A DAG failed mid-pipeline — I don't want to restart everything"

```bash
make pipeline-resume
```

This resumes `ingestion`, `tuning`, and `training` from their last failed
task and reloads the API at the end.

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

### "The `/forecast` endpoint isn't there"

`make api-forecast` will tell you: the HTTP endpoint isn't implemented in
this build. Use the host-side `make forecast` instead, which runs
`src.api.cli forecast --month 2026-10`.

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

### "I switched engine but the API is still serving the old store"

Same cause — the API resolves the store path at startup. After
`make engine-v2` / `make engine-v1`:

```bash
make recreate-api
```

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

### "I just want to know what versions I'm on"

```bash
make doctor
```

Prints OS/shell, uv/docker/compose versions, project file presence, and the
versions of pandas, sklearn, mlflow, xgboost, lightgbm, catboost, streamlit,
and evidently inside the project venv.

---

## 12. Cleanup and reset

### Soft reset (keeps Docker volumes)

```bash
make data-clean      # wipe data/, models/, reports/, mlruns/ (v1 + v2)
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
make data-reset        # recreate data/ + models/ dir structure (v1 + v2)
make reports-clean     # empty reports/
make mlruns-clean      # empty local mlruns/
make routing-evidence  # rebuild backtest_evidence.csv from backtest_oos.parquet
```

---

## 13. Reference — every make target

### Setup

| Target | Effect |
|---|---|
| `make setup` | uv + Python + deps + .env |
| `make sync` | re-sync from `uv.lock` |
| `make lock` | refresh `uv.lock` |
| `make upgrade` | upgrade all deps, re-lock, re-sync |
| `make env-setup` | write `.env` from `.env.example` |
| `make env-check` | audit `.env` for required vars |
| `make clean-env` | remove `.venv` + `uv.lock`, re-sync |

### Engine

| Target | Effect |
|---|---|
| `make engine` | print current `engine` value |
| `make engine-set ENGINE=x` | set `engine` to `legacy` or `closure` |
| `make engine-v1` | alias for `engine-set ENGINE=legacy` |
| `make engine-v2` | alias for `engine-set ENGINE=closure` |
| `make paths` | show resolved paths for the active engine |

### Stack

| Target | Effect |
|---|---|
| `make up` | bring up (uses cached images) + print URLs |
| `make rebuild` | rebuild all images, bring up |
| `make up-fresh` | down + rebuild + up |
| `make down` | stop |
| `make logs` | tail all services |
| `make logs-api SVC=x` | tail one service |
| `make ps` | container status |
| `make stats` | live resource usage |
| `make smoke` | health check (containers + endpoints) |
| `make port-check` | confirm ports are listening |
| `make dashboard-health` | HTTP 200 check for Streamlit |
| `make restart` | restart all containers |
| `make recreate-api` | rebuild + restart API |
| `make recreate-dashboard` | rebuild + restart dashboard |

### Pipeline (host)

| Target | Effect |
|---|---|
| `make pipeline` | full pipeline (`--stage all`) |
| `make pipeline-load` | load stage |
| `make pipeline-preprocess` | preprocess stage |
| `make pipeline-features` | features stage |
| `make pipeline-train` | train stage |
| `make pipeline-route` | route stage |
| `make pipeline-evaluate` | evaluate stage |
| `make pipeline-promote` | promote stage |
| `make pipeline-tune` / `make tune` | run `pipelines.tune_v2` |
| `make pipeline-offer` | offer-evaluation stage |
| `make forecast` | October 2026 price sheet |
| `make offer OFFER=x` | evaluate an offer |
| `make offer-eval OFFER=x` | same as `offer` |

### Pipeline (orchestrated)

| Target | Effect |
|---|---|
| `make pipeline-full` | closure/v2: ingestion → tuning → training → API reload |
| `make pipeline-fast` | legacy/v1: ingestion → training → API reload |
| `make pipeline-resume` | resume each DAG from last failed task |
| `make pipeline-tune-only` | run tuning DAG only |
| `make pipeline-train-only` | run training DAG only |

### Verification

| Target | Effect |
|---|---|
| `make verify` / `make verify-offline` | offline end-to-end check |
| `make verify-api` | API verification script |
| `make verify-config` | validate YAML configs |
| `make verify-smoke` | config + parquet shape check |
| `make routing-evidence` | rebuild `backtest_evidence.csv` |

### Airflow

| Target | Effect |
|---|---|
| `make airflow-dags` | list DAGs |
| `make airflow-runs DAG=x` | recent runs for a DAG |
| `make airflow-tasks DAG=x` | task states for latest run |
| `make airflow-states` | alias for `inference_monitoring` |
| `make airflow-task-log DAG=x TASK=y` | read the task's log |
| `make airflow-clear DAG=x` | clear run in the 2026-09-25 window |
| `make airflow-trigger-ingestion` | trigger ingestion |
| `make airflow-trigger-tuning` | trigger tuning |
| `make airflow-trigger-training` | trigger training |
| `make airflow-trigger-monitoring` | trigger monitoring |
| `make airflow-trigger-all` | ingestion + training + monitoring |
| `make airflow-reload` | reserialize DAGs |
| `make airflow-pause DAG=x` | pause |
| `make airflow-unpause DAG=x` | unpause |
| `make airflow-unpause-all` | unpause ingestion, training, inference_monitoring |
| `make airflow-logs` | tail Airflow service |

### MLflow

| Target | Effect |
|---|---|
| `make mlflow-models` | list registered models |
| `make mlflow-aliases` | show aliases |
| `make mlflow-runs` | last 15 runs |
| `make mlflow-promote VERSION=N` | set production alias |
| `make mlflow-ui` | print MLflow URL |

### API + UI

| Target | Effect |
|---|---|
| `make api-health` | `/health` |
| `make api-predict` | POST a sample prediction |
| `make api-forecast` | POST `/forecast` (stub — usually not implemented) |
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
| `make data-clean` / `make clean` | wipe data, models, reports, mlruns (v1 + v2) |
| `make data-reset` | recreate dir structure (v1 + v2) |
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

The commands you'll actually type 90% of the time:

```bash
make up                    # start
make smoke                 # verify
make pipeline-full         # closure pipeline via Airflow (~1–1.5 h)
make pipeline-fast         # legacy pipeline via Airflow (~15–25 min)
make dashboard-open        # look at the UI
make down                  # stop
```

When something breaks:

```bash
make ps
make smoke
make logs-api SVC=<the-failing-thing>
make airflow-task-log DAG=<dag> TASK=<task>
make pipeline-resume       # resume from last failed task
```

Switching engines:

```bash
make engine-v2             # closure
make recreate-api
make paths                 # confirm resolved paths
```

When you want a fresh start:

```bash
make up-fresh
```