# Skytek Pricing MLOps

[![CI](https://github.com/mshoush/skytek-pricing-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/mshoush/skytek-pricing-mlops/actions/workflows/ci.yml)

An end-to-end MLOps stack that predicts **used aircraft part prices** with
conformal confidence intervals, evaluates bulk offers against a policy
engine, and monitors the deployed model for drift with automatic retraining
on critical drift.

**Highlights**

- **90 per-segment models** across 5 populations × 3 channels × 6 families,
  chosen per cell by a **54-entry routing table**
- **Weighted split conformal intervals** on every prediction
- **Closed-loop drift monitoring** — critical severity fires retraining
- **Optuna + Hyperband tuning** per (population, channel) with an
  MLflow-logged leaderboard
- **Bulk-offer policy engine** — ACCEPT / COUNTER / CONDITIONAL / REJECT
  verdicts with counter ranges and floors
- **8-service Docker stack** — Airflow, MLflow, FastAPI, Streamlit,
  Prometheus, Pushgateway, Grafana, Postgres
- **Slide-deck dashboard page** built for presentation screenshots
- Everything is a `make` target — see `workflow.md`

---

## What you get

A running stack with seven UIs:

| Service | URL | Credentials |
|---|---|---|
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5000 | — |
| FastAPI | http://localhost:8000/docs | — |
| Streamlit | http://localhost:8501 | — |
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | — |
| Pushgateway | http://localhost:9091 | — |

Plus the underlying Postgres for Airflow + MLflow metadata on the Docker
network (no host port needed).

---

## Prerequisites

- **Docker** (20.10+) and **Docker Compose** (v2)
- **`uv`** — installed automatically by `make setup` if missing
- **Python 3.11** — installed by `uv` on demand
- **Make** — for the command interface
- **~8 GB disk** — images + Postgres volume + model artifacts
- **~6 GB RAM** — the Airflow container is the largest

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

# 6. Wait ~3 minutes for Airflow's DB migration on first boot, then:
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
# → {"status": "ok", "model_loaded": true, "model_version": 1, ...}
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

The Streamlit dashboard has **10 pages**: Slide Deck, Overview, Data
Explorer, Features, Models, Predict, Forecast, Offer, Drift, Tuning.

**4. Run the full pipeline end to end**

```bash
make pipeline-full     # ingestion → tuning → training → API reload (~1-1.5h)
# or, faster:
make pipeline-fast     # ingestion → training → API reload, no tuning (~15-25m)
```

**5. Trigger a monitoring cycle**

```bash
make drift-fire                # injects drift, clears and triggers the DAG
sleep 60
make airflow-states            # → trigger_retrain should be success
make airflow-runs DAG=training # → training DAG kicked off automatically
```

**6. Get a full price sheet**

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

Pipeline:

```bash
make pipeline-full      # closure engine (v2) — full tuning + 90 models
make pipeline-fast      # legacy engine (v1) — no tuning, 45 models
make pipeline-resume    # continue from the last failed task in each DAG
make pipeline-tune-only # run the tuning DAG only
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

Engine control:

```bash
make engine             # show the active engine (legacy|closure)
make engine-v1          # switch to v1 (legacy)
make engine-v2          # switch to v2 (closure)
make paths              # show resolved paths for the active engine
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

## Two engines, one codebase

The pipeline supports two modes, selected by `training.engine` in
`configs/pipeline.yaml`:

| Engine | Paths | Families | Populations × Channels × Families | Backtest |
|---|---|---|---|---|
| `legacy` | `data/processed/`, `models/store/` | ridge, linear, catboost | 5 × 3 × 3 = **45** | 4-fold expanding |
| `closure` | `data/processed/v2/`, `models/store_v2/` | naive_decay, recent_median, rolling_ridge, rolling_catboost, rolling_catboost_tuned, rolling_catboost_mono | 5 × 3 × 6 = **90** | rolling monthly origins |

The closure engine adds Optuna tuning, OOF smoothed target encoding, a
monotone-age CatBoost variant, and rule-based baselines. Every reader and
writer resolves paths through `src/paths.py`, so switching engines is a
single config change — `make engine-v2`.

Both engines produce a **54-cell routing table** (3 generations × 3 grades
× 3 storages × 2 channels).

---

## Project layout

```
skytek-pricing-mlops/
├── src/                    Python package
│   ├── api/                FastAPI service + inference logic
│   ├── conformal/          Weighted split conformal prediction
│   ├── routing/            Routing table loader + selector
│   ├── monitoring/         Drift detectors + Pushgateway pusher
│   ├── models/             Family closures, backtest harness, encoders, tuning
│   ├── data/               Data loading, drift injection
│   ├── offer/              Bulk-offer policy engine
│   ├── dashboard/          Streamlit app (10 pages)
│   ├── config.py           YAML config loader
│   ├── paths.py            Engine-aware path resolver
│   └── storage.py          Low-level file helpers
├── pipelines/              Pipeline stages
│   ├── load.py / preprocess.py / features.py
│   ├── train.py / train_v2.py
│   ├── route.py / evaluate.py / promote.py
│   └── tune_v2.py
├── scripts/                CLI + helpers (run_pipeline, drift_demo, wait_for_dag, ...)
├── dags/                   Airflow DAG definitions (4)
├── configs/                YAML configuration
├── infrastructure/         Docker + Prometheus + Grafana + Postgres init
├── data/                   Data artifacts (gitignored)
├── models/                 Model artifacts (gitignored)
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
| `documentation.md` | Full reference: configs, stages, DAGs, monitoring |

---

## Running on a different machine

```bash
git clone https://github.com/mshoush/skytek-pricing-mlops.git
cd skytek-pricing-mlops
make setup      # installs uv, Python 3.11, deps, writes .env with AIRFLOW_UID
make verify     # sanity check without Docker
make pipeline   # generate the demo dataset + train models on the host
make rebuild    # build all 4 custom images and start 8 services
sleep 3m        # Airflow needs ~3 min for its first DB migration
make smoke
```

**No secrets, no cloud credentials, no external dependencies.** Everything
runs on the local machine.

The only machine-specific bit is `AIRFLOW_UID`, which `make setup` sets to
`$(id -u)` — that's why the container can write to the bind-mounted `data/`
directory.

---

## CI

Every push to `main` runs three jobs (`.github/workflows/ci.yml`):

| Job | Runtime | What it catches |
|---|---|---|
| `lint-and-test` | ~2 min | ruff violations, broken YAML configs, test regressions |
| `pipeline-verify` | ~5 min | end-to-end pipeline failures (no Docker) |
| `docker-build` | ~10 min | Dockerfile regressions (uses `free-disk-space` + an nccl stub) |

No secrets required. See the badge at the top for current status.

---

## License

Internal. Contact the maintainer for reuse.

---

## Maintainer

Mahmoud Shoush — [@mshoush](https://github.com/mshoush)