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

## What you get

A running stack with seven UIs:

| Service | URL |
|---|---|
| Airflow | http://localhost:8080 |
| MLflow | http://localhost:5000 |
| FastAPI | http://localhost:8000/docs |
| Streamlit | http://localhost:8501 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |
| Pushgateway | http://localhost:9091 |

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

## Prerequisites

- **Docker** (20.10+) and **Docker Compose** (v2)
- **`uv`** — installed automatically by `make setup` if missing
- **Python 3.11** — installed by `uv` on demand
- **Make** — for the command interface
- **~8 GB disk** — images + Postgres volume + model artifacts
- **~6 GB RAM** — the Airflow container is the largest

Tested on Linux (Ubuntu 22.04).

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
regenerates **both** the routing table and the conformal `q_hat`. No
separate step needed.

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

Every stage of the pipeline — training, tuning, serving, and the Task 1 /
Task 2 forecast path — imports its feature list from
`src/features/spec.py`:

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