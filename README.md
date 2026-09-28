# Skytek Pricing MLOps

[![CI](https://github.com/mshoush/skytek-pricing-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/mshoush/skytek-pricing-mlops/actions/workflows/ci.yml)

An end-to-end MLOps stack that predicts **used aircraft part prices** with
conformal confidence intervals, evaluates bulk offers against a policy
engine, and monitors the deployed model for drift with automatic retraining
on critical drift.

**Highlights**

- **90 per-segment models** across 5 populations × 3 channels × 6 families,
  chosen per cell by a **129-entry routing table**
- **Weighted split conformal intervals** on every prediction, keyed by
  (generation, grade, storage, channel) with recency-weighted calibration
- **Closed-loop drift monitoring** — critical severity fires retraining
- **Optuna + Hyperband tuning** per (population, channel), with an
  MLflow-logged leaderboard and a **content-addressed checkpoint** that
  invalidates automatically when the feature spec or backtest code changes
- **Bulk-offer policy engine** — ACCEPT / COUNTER / CONDITIONAL / REJECT
  verdicts with counter ranges, binding floor, and strategic-justification
  overrides
- **Notebook-aligned feature contract** — one `src/features/spec.py`
  imported by training, tuning, serving, and the Task 1 / Task 2 forecast
  path, so production and the analysis notebook read the same 19 features
- **8-service Docker stack** — Airflow, MLflow, FastAPI, Streamlit,
  Prometheus, Pushgateway, Grafana, Postgres
- Everything is a `make` target — see `workflow.md`

---

## Two ways to look at this

This repo ships **two entry points** to the same pricing system. Pick
whichever matches what you want to see:

| | **Notebook** (fast path) | **Full stack** (production path) |
|---|---|---|
| Setup | `make setup` + open the notebook | `make setup` + `make rebuild` (8 Docker services) |
| Runtime to first result | a few minutes | ~5–10 minutes to boot, plus training |
| What you see | The full modelling story end-to-end — EDA, feature engineering, tuning, routing, conformal intervals, Task 1 forecast, Task 2 offer evaluation | Live API, dashboards, MLflow UI, Grafana, Airflow DAGs |
| Best for | A first look, a code review, understanding the design | Demos, integrations, monitoring |

Both paths share the **same code** — the notebook imports the same
`src/features/spec.py` contract, the same `src/models/*` family definitions,
and the same recommendation engine the API uses in production. A result
you see in the notebook is the result the API would produce.

> **For a fast look, open `notebook/skytek_pricing.ipynb`.** Set up the
> environment, place the raw data at the path in the config cell, and run
> the notebook top-to-bottom. You'll see the full system in action — the
> candidate models, the routing decisions, the conformal intervals, and
> both Task 1 and Task 2 answered with real numbers.

The rest of this README describes the **full MLOps stack** — the part
that turns the notebook's methodology into a running, monitored,
auto-retraining service.

---

## What the full stack gives you

A running stack with seven UIs:

| Service | URL | Why it's used | Value it adds |
|---|---|---|---|
| **Airflow** | http://localhost:8080 | Orchestrates the pipeline DAGs — `train >> route >> evaluate >> promote`, plus ingestion, tuning, and the drift-triggered retraining DAG | Turns the notebook's methodology into scheduled, dependency-aware workflows; enables closed-loop retraining when drift fires, with per-task retries and resume-from-failure (`make pipeline-resume`) |
| **MLflow** | http://localhost:5000 | Tracks experiments, logs the per-(population, channel) tuning leaderboard, and registers/serves model versions with aliases | Gives a single source of truth for *which* model version is in production, keeps an auditable comparison of Optuna/Hyperband runs, and lets promotion be a first-class, versioned operation |
| **FastAPI** | http://localhost:8000/docs | Serves the pricing system as an HTTP API — `/predict`, `/predict/batch`, `/forecast` (Task 1), `/offer` (Task 2), plus health/model-info/metrics | The production interface: any downstream system (UI, integration, notebook) hits the same code the models were trained on, so a notebook result *is* the API result — no train/serve skew |
| **Streamlit** | http://localhost:8501 | Human-facing dashboard with 10 pages — Slide Deck, Overview, Data Explorer, Features, Models, Predict, Forecast (T1), Offer (T2), Drift, Tuning | Makes the whole system inspectable without CLI/curl — reviewers, stakeholders, and demo audiences can see routing decisions, conformal intervals, and Task 1/2 answers with real numbers |
| **Grafana** | http://localhost:3000 | Visualizes metrics scraped by Prometheus — prediction latency, drift severity, model state, tuning progress | The "is it healthy?" view: dashboards make drift and degradation obvious at a glance, and support alerting for critical severity that should fire retraining |
| **Prometheus** | http://localhost:9090 | Time-series metrics store, scraping the API's `/metrics` endpoint | The durable record behind Grafana: lets you query drift trends, coverage, and request volume over time — the evidence base for *when* to retrain |
| **Pushgateway** | http://localhost:9091 | Accepts pushed metrics from short-lived jobs (batch pipeline stages, drift detectors) that Prometheus can't scrape directly | Closes the monitoring gap for batch work — drift severity, q_hat coverage, and pipeline outcomes from jobs that finish before a scrape lands |

The short version of the split:

- **Airflow** = *when* things run
- **MLflow** = *which* model is which, and its lineage
- **FastAPI** = *how* the outside world calls the system
- **Streamlit** = *how humans* see it
- **Prometheus + Pushgateway** = *what* is happening over time
- **Grafana** = *how you notice* when something is wrong

Plus the underlying Postgres for Airflow + MLflow metadata on the Docker
network (no host port needed).

The FastAPI service exposes:

| Endpoint | Purpose |
|---|---|
| `GET  /health` | liveness + loaded-model + promotion state + legacy-bundle count |
| `POST /predict` | point + conformal interval for a single (gen, storage, grade, channel) cell |
| `POST /predict/batch` | batch variant of `/predict` — one HTTP round-trip for many rows |
| `POST /forecast` | Task 1 — full price sheet (36 rows) with recent-actuals cross-check and status |
| `POST /offer` | Task 2 — four-way valuation + recommendation engine for a bulk offer |
| `GET  /model-info` | routing-table size, model count, q_hat coverage, legacy-bundle list |
| `GET  /metrics` | Prometheus exposition |
| `GET  /tuning-status` | checkpoint progress of the tuning sweep |
| `GET  /tuning-leaderboard` | MLflow leaderboard of tuning studies |

---



## Data flow at a glance

```
        ┌─────────────────┐
        │  Raw listings   │   data/raw/*.parquet
        └────────┬────────┘
                 │  pipelines/load.py
                 ▼
        ┌─────────────────┐
        │  Interim data   │   data/interim/listings.parquet
        └────────┬────────┘
                 │  pipelines/preprocess.py
                 ▼
        ┌─────────────────────────────────────────┐
        │  Features (v2 contract — 19 columns)    │   data/processed/features.parquet
        │  static → calendar → segment → fallback │
        └────────┬────────────────────────────────┘
                 │  pipelines/features.py  (calls src/features/build.py)
                 ▼
        ┌─────────────────────────────────────────┐
        │  Tuning (closure engine only)           │
        │  Optuna + Hyperband per (pop × channel) │
        │  Checkpoint + content-addressed         │
        │  fingerprint (invalidates on input      │
        │  change)                                │
        │  Logs to MLflow skytek_pricing_tuning   │
        │  Writes data/processed/v2/              │
        │         tuned_params.json               │
        └────────┬────────────────────────────────┘
                 │  pipelines/tune_v2.py  (via Airflow tuning DAG)
                 ▼
        ┌─────────────────────────────────────────┐
        │  Training pipeline                      │
        │  ─ per-segment model fitting (closure)  │
        │  ─ rolling backtest per family          │
        │  ─ routing table generation             │
        │  ─ conformal calibration                │
        │  ─ MLflow logging + model registry      │
        │  ─ feature-alignment check              │
        └────────┬────────────────────────────────┘
                 │  train >> route >> evaluate >> promote
                 │  (all four are tasks in the training DAG)
                 ▼
        ┌─────────────────┐
        │  MLflow         │   Registered models + aliases
        │  Model Registry │   skytek_pricing@production → vN
        └────────┬────────┘
                 │  loaded at API startup
                 ▼
        ┌─────────────────────────────────────────┐
        │  FastAPI serving                        │
        │  /health, /predict, /predict/batch,     │
        │  /forecast (Task 1), /offer (Task 2),   │
        │  /model-info, /metrics,                 │
        │  /tuning-status, /tuning-leaderboard    │
        └────────┬────────────────────────────────┘
                 │
        ┌────────┴──────────┬─────────────────┬────────────────┐
        ▼                   ▼                 ▼                ▼
   Streamlit           Bulk-offer        Downstream       Inference
   dashboard (10p)     policy engine     apps             monitoring
                                                            (Airflow DAG)
```
---

## Prerequisites

- **Docker** (20.10+) and **Docker Compose** (v2)
- **`uv`** — installed automatically by `make setup` if missing
- **Python 3.11** — installed by `uv` on demand
- **Make** — for the command interface
- **~8 GB disk** — images + Postgres volume + model artifacts
- **~6 GB RAM** — the Airflow container is the largest

Tested on Linux (Ubuntu 22.04).

---

## Quick start

### Fast path — the notebook

```bash
# 1. Clone
git clone https://github.com/mshoush/skytek-pricing-mlops.git
cd skytek-pricing-mlops

# 2. Install Python + deps
make setup

# 3. Place the raw data where the notebook expects it
#    (see DATASET_PATH in the notebook's §1 config cell —
#     default: ../data/raw/dataset2026.parquet)

# 4. Open the notebook and run it top-to-bottom
jupyter lab notebook/skytek_pricing.ipynb
```

The notebook executes the full pipeline in-process. It writes its artifacts
to `notebook/artifacts/` — figures, tables, fitted models, and the final
October forecast + Neptune recommendation. You don't need Docker.

### Full stack — the MLOps system

```bash
# 1–2. Same setup as above
git clone https://github.com/mshoush/skytek-pricing-mlops.git
cd skytek-pricing-mlops
make setup

# 3. Verify the pipeline runs offline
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

## First-run walkthrough (full stack)

After `make smoke`, try these in order.

**1. Health check the API**

```bash
make api-health
# → {"status": "ok", "model_loaded": true, "n_models": 90,
#    "n_routes": 129, "n_q_hat": 129, "n_legacy_bundles": 0}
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
Explorer, Features, Models, Predict, Forecast (T1), Offer (T2), Drift,
Tuning.

**4. Run the full pipeline end to end**

```bash
make pipeline-full     # ingestion → tuning → training → API reload (~1-1.5h)
# or, faster:
make pipeline-fast     # ingestion → training → API reload, no tuning (~15-25m)
```

The `route` step runs as a downstream task inside the training DAG
(`train >> route >> evaluate >> promote`), so a single `make pipeline-full`
regenerates **both** the routing table and the conformal `q_hat`.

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

**7. Evaluate the Neptune offer (Task 2)**

```bash
make offer

# or via the API:
curl -sS -X POST http://localhost:8000/offer \
  -H 'Content-Type: application/json' \
  -d '{
    "generation": 11, "storage_gb": 128, "customer_type": "B2B",
    "month": "2026-10-01",
    "grades": [
      {"grade": "Grade A", "qty": 100},
      {"grade": "Grade B", "qty": 300},
      {"grade": "Grade C", "qty": 600}
    ],
    "offer_total_eur": 370000,
    "cost_total_eur":  312092,
    "monthly_decay":   0.012
  }' | python3 -m json.tool
```

---

## Common commands

```bash
make up                 # bring the stack up (uses cached images)
make down               # stop everything (keeps volumes)
make smoke              # health check every service
make smoke-v2           # host-side smoke test of the v2 training pipeline
make smoke-service      # host-side smoke test of the API's Service layer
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
make tune-force         # clear the tuning checkpoint and retune from scratch
make tune-status        # show per-combo tuning state (done / failed / cached)
```

Airflow:

```bash
make airflow-dags
make airflow-runs DAG=training
make airflow-tasks DAG=training
make airflow-task-log DAG=training TASK=route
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
├── notebook/               The fast-path notebook
│   ├── skytek_pricing.ipynb    Full narrative: EDA → features → models → Tasks 1 & 2
│   └── artifacts/              Figures, tables, fitted models (gitignored)
├── src/                    Python package
│   ├── api/                FastAPI service + inference logic
│   ├── conformal/          Weighted split conformal prediction
│   ├── routing/            Routing table loader + selector
│   ├── monitoring/         Drift detectors + Pushgateway pusher
│   ├── models/             Family closures, backtest harness, encoders, tuning
│   ├── features/           v2 feature contract + engineering
│   │   ├── spec.py         Canonical 19-feature list (single source of truth)
│   │   ├── build.py        Orchestrator: static → calendar → segment → fallback
│   │   ├── static.py       Identity, age, interaction features
│   │   ├── calendar.py     Cyclic calendar encodings (optional)
│   │   └── segment_dynamics.py  Horizon-aware seg_* features + hierarchical fallback
│   ├── forecast/           Task 1 + Task 2 orchestration
│   │   ├── segment_stats.py     latest_segment_stats (inference-time)
│   │   ├── build_rows.py        build_forecast_rows (October grid)
│   │   └── forecast_table.py    route → predict → conformal → cross-check
│   ├── offer/              Bulk-offer policy engine + recommendation
│   ├── data/               Data loading, drift injection
│   ├── dashboard/          Streamlit app (10 pages)
│   ├── config.py           YAML config loader
│   ├── paths.py            Engine-aware path resolver
│   └── storage.py          Low-level file helpers
├── pipelines/              Pipeline stages
│   ├── load.py / preprocess.py / features.py
│   ├── train.py / train_v2.py
│   ├── route.py / evaluate.py / promote.py
│   └── tune_v2.py          Optuna + Hyperband, fingerprint-guarded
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

## Feature pipeline — single source of truth

Every stage of the pipeline — training, tuning, serving, **and the
notebook** — imports its feature list from `src/features/spec.py`:

```python
STATIC_FEATURES      = [age_months, log_launch_price, grade_ord,
                        storage_gb, ym_idx]
CATEGORICAL_FEATURES = [generation, customer_type, gen_grade, channel_grade,
                        gen_storage, gen_customer, storage_appearance,
                        sale_country, color]
SEGMENT_FEATURES     = [seg_prev_month_median, seg_roll_3m_median,
                        seg_roll_6m_median, seg_momentum_3m, seg_slope_6m]

FULL_FEATURES = STATIC + CATEGORICAL + SEGMENT   # 19 features
```

Target transform is `log1p` in, `expm1` out — the same convention across
the notebook, the pipeline, and the API.

`assert_v2(features)` is called at every entry point: any v1-era column
(`months_on_market`, `recent_price_30d`, `month_sin`, ...) that leaks into
a feature list fails loudly at import time.

### Cold-start fallback

`add_segment_dynamics` may leave NaN in the earliest rows of a segment's
history (before a prior month exists to draw from). `fill_level_features`
closes that gap using a **strictly backward-looking hierarchical chain**:

```
exact segment → gen+grade+customer → gen+grade → gen → global
```

relaxed in stages if needed, with a documented warm-up compromise for the
very first rows in the dataset. `assert_no_nan` guarantees no NaN reaches
the models.

---

## Where to go next

| Document | Purpose |
|---|---|
| `notebook/skytek_pricing.ipynb` | Full narrative — the fast path |
| `workflow.md` | Day-to-day commands, troubleshooting recipes |
| `architecture.md` | Component map, data flow, design rationale |
| `documentation.md` | Full reference: configs, stages, DAGs, monitoring |

---

## Running on a different machine

```bash
git clone https://github.com/mshoush/skytek-pricing-mlops.git
cd skytek-pricing-mlops
make setup      # installs uv, Python 3.11, deps, writes .env with AIRFLOW_UID

# Fast path:
jupyter lab notebook/skytek_pricing.ipynb

# Full stack:
make verify     # sanity check without Docker
make pipeline   # generate the demo dataset + train models on the host
make rebuild    # build all 4 custom images and start 8 services
sleep 3m        # Airflow needs ~3 min for its first DB migration
make smoke
```

The only machine-specific bit is `AIRFLOW_UID`, which `make setup` sets to
`$(id -u)` — that's why the container can write to the bind-mounted `data/`
directory.

---

## CI

Every push to `main` and every PR runs three jobs
(`.github/workflows/ci.yml`):

| Job | Runtime | What it catches |
|---|---|---|
| `lint-and-test` | ~2 min | ruff, YAML config validation, pytest, `paths` sanity |
| `pipeline-verify` | ~10 min | end-to-end pipeline (legacy engine), artifact assertions |
| `docker-build` | ~10 min | `Dockerfile.app` + `Dockerfile.streamlit` regressions |

`make pipeline-full` runs locally and in the Docker stack, not in CI.

---

## License

Internal. Contact the maintainer for reuse.

---

## Maintainer

Mahmoud Shoush — [@mshoush](https://github.com/mshoush)