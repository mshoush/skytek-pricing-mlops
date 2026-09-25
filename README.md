# Skytek Pricing MLOps

[![CI](https://github.com/mshoush/skytek-pricing-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/mshoush/skytek-pricing-mlops/actions/workflows/ci.yml)

An end-to-end MLOps stack that predicts **used aircraft part prices** with
conformal confidence intervals, and monitors the deployed model for drift
with automatic retraining on critical drift.

**Highlights**

- 45 per-segment models (ridge, xgboost, lightgbm, catboost) chosen per
  (population × channel) via an auto-generated routing table
- Weighted split conformal intervals on every prediction
- Closed-loop drift monitoring that fires retraining when severity is critical
- 8-service Docker stack: Airflow, MLflow, FastAPI, Streamlit, Prometheus,
  Pushgateway, Grafana, Postgres
- All operations exposed as `make` targets — see `workflow.md`

---

## What you get

A running stack with these UIs:

| Service | URL | Credentials |
|---|---|---|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5000 | — |
| FastAPI | http://localhost:8000/docs | — |
| Streamlit | http://localhost:8501 | — |
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | — |
| Pushgateway | http://localhost:9091 | — |

Plus the underlying Postgres for Airflow + MLflow metadata, on the Docker
network (no host port needed).

---

## Prerequisites

- **Docker** (20.10+) and **Docker Compose** (v2)
- **`uv`** — installed automatically by `make setup` if missing
- **Python 3.11** — installed by `uv` on demand
- **Make** — for the command interface
- **~6 GB disk** — images + Postgres volume + model artifacts
- **~4 GB RAM** — the Airflow container is the largest

Tested on Linux (Ubuntu 22.04, Debian 12) and macOS (with Docker Desktop).
Windows works under WSL2.

---

## Quick start (fresh machine)

```bash
# 1. Clone
git clone https://github.com/mshoush/skytek-pricing-mlops.git
cd skytek-pricing-mlops

# 2. Install uv, Python, dependencies, and write .env
make setup

# 3. Verify the pipeline runs offline (no Docker needed)
make verify

# 4. Train the initial models on the demo dataset
make pipeline

# 5. Bring up the 8-service stack
make rebuild

# 6. Wait ~2 minutes for Airflow's DB migration on first boot, then:
make smoke
```

`make smoke` prints a one-screen health check. If all endpoints return
`200`, you're running.

---

## First-run walkthrough

After `make smoke`, try these in order.

**1. Health check the API**

```bash
make api-health
# → {"status": "ok", "model_loaded": true, "model_version": "...", ...}
```

**2. Make a prediction**

```bash
make api-predict
# → {"price": 445.31, "lo": 288.14, "hi": 602.49, "model": {...}}
```

**3. Open the dashboards**

```bash
make dashboard-open    # → http://localhost:8501
make mlflow-ui         # → http://localhost:5000
make grafana-open      # → http://localhost:3000
```

The Streamlit dashboard has six pages: Overview, Data Explorer, Features,
Models, Predict, Drift. Click through all six.

**4. Trigger a monitoring cycle end to end**

```bash
make drift-fire                # injects drift, clears the DAG, triggers it
sleep 60
make airflow-states            # → should show trigger_retrain success
make airflow-runs DAG=training # → training DAG kicked off automatically
```

**5. Get a full price sheet**

```bash
make forecast
```

---

## Common commands

```bash
make up                 # bring the stack up (uses cached images)
make down               # stop everything (keeps volumes)
make smoke              # health check every service
make logs               # tail all logs
make logs-api SVC=api   # tail one service
make stats              # live CPU/memory usage
```

Airflow:

```bash
make airflow-dags
make airflow-runs DAG=training
make airflow-tasks DAG=training
make airflow-trigger-all
```

MLflow:

```bash
make mlflow-models      # registered models
make mlflow-aliases     # which version is production?
make mlflow-runs        # last 15 runs
```

Drift demo:

```bash
make drift-fire
make drift-status
make drift-disable
```

Full list:

```bash
make help
```

---

## Project layout

```
skytek-pricing-mlops/
├── src/                    Python package
│   ├── api/                FastAPI service + inference logic
│   ├── conformal/          Weighted split conformal prediction
│   ├── routing/            Model routing table loader + selector
│   ├── monitoring/         Drift detectors + Pushgateway pusher
│   ├── data/               Data loading, drift injection
│   ├── offer/              Offer evaluation logic
│   ├── dashboard/          Streamlit app (6 pages)
│   ├── config.py           YAML config loader
│   └── storage.py          Path helper for data/models/reports
├── pipelines/              Training pipeline stages
│   ├── load.py             raw → interim
│   ├── preprocess.py       interim → processed
│   ├── features.py         feature engineering
│   ├── train.py            per-segment model fitting
│   ├── route.py            build routing table
│   ├── evaluate.py         backtest the routing table
│   └── promote.py          set MLflow production alias
├── scripts/                CLI entry points
│   ├── run_pipeline.py     orchestrate stages locally
│   ├── verify_offline.py   end-to-end offline check
│   ├── drift_demo.py       inject drift into a window
│   ├── prepare_windows.py  reference + current window split
│   ├── run_detection.py    drift detectors + pushgateway push
│   └── ...
├── dags/                   Airflow DAG definitions
│   ├── ingestion_dag.py
│   ├── training_dag.py
│   └── inference_monitoring_dag.py
├── configs/                YAML configuration
│   ├── schema.yaml         column types + validation rules
│   ├── pipeline.yaml       runtime paths, review thresholds
│   ├── models.yaml         per-family hyperparameters
│   ├── routing.yaml        routing rules + fallbacks
│   ├── drift_thresholds.yaml
│   └── offers/             sample offer configs
├── infrastructure/         Docker + provisioning
│   ├── docker/airflow/     Airflow image
│   ├── docker/mlflow/      MLflow image
│   ├── docker/prometheus/  Scrape config + alert rules
│   ├── grafana/            Provisioned datasources + dashboards
│   └── init/init-db.sql    Postgres bootstrap
├── data/                   Data artifacts (gitignored)
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── windows/
├── models/                 Trained model artifacts (gitignored)
│   ├── store/              one .joblib per segment
│   ├── routing_table.json
│   ├── conformal_q.json
│   └── promotion_state.json
├── reports/                Generated reports (gitignored)
├── docker-compose.yml      8-service definition
├── Makefile                Command interface (source of truth)
├── workflow.md             Day-to-day operating manual
├── architecture.md         Component + data flow overview
├── documentation.md        Deep reference
└── pyproject.toml          Python deps + tool config
```

---

## Where to go next

| Document | Purpose |
|---|---|
| `workflow.md` | Day-to-day commands, troubleshooting recipes |
| `architecture.md` | Component map, data flow, design rationale |
| `documentation.md` | Full reference: configs, pipeline stages, DAGs, monitoring |

---

## Running on a different machine

The repo is self-contained. On a new machine:

```bash
git clone https://github.com/mshoush/skytek-pricing-mlops.git
cd skytek-pricing-mlops
make setup      # installs uv, Python 3.11, deps, writes .env with AIRFLOW_UID
make verify     # sanity check without Docker
make pipeline   # generate the demo dataset + train models on the host
make rebuild    # build all 4 custom images and start 8 services
sleep 2m        # Airflow needs ~2 min for its first DB migration
make smoke
```

**No secrets, no cloud credentials, no external dependencies.** Everything
runs on the local machine.

The only machine-specific bit is `AIRFLOW_UID`, which `make setup` sets to
`$(id -u)`. This is why the container can write to the bind-mounted `data/`
directory: the container user and host user share a UID.

---

## CI

Every push to `main` runs three jobs (`.github/workflows/ci.yml`):

| Job | Runtime | What it catches |
|---|---|---|
| `lint-and-test` | ~2 min | ruff violations, broken YAML configs, test regressions |
| `pipeline-verify` | ~5 min | end-to-end pipeline failures (no Docker) |
| `docker-build` | ~12 min | Dockerfile regressions |

No secrets required. See the badge at the top for current status.

---

## License

Internal. Contact the maintainer for reuse.

---

## Maintainer

Mahmoud Shoush — [@mshoush](https://github.com/mshoush)