# Skytek Pricing MLOps — Documentation

Deep reference for the stack. Read `README.md` first for the quick start,
`architecture.md` for the component map, `workflow.md` for day-to-day
commands. This document fills in the details.

---

## Table of contents

1. [Configuration files](#1-configuration-files)
2. [Pipeline stages](#2-pipeline-stages)
3. [Airflow DAGs](#3-airflow-dags)
4. [Model layer](#4-model-layer)
5. [Conformal prediction](#5-conformal-prediction)
6. [Serving API](#6-serving-api)
7. [Offer policy engine](#7-offer-policy-engine)
8. [Monitoring and drift](#8-monitoring-and-drift)
9. [Dashboard](#9-dashboard)
10. [Docker stack](#10-docker-stack)
11. [Local development](#11-local-development)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Configuration files

All runtime configuration lives in `configs/`. Loader is `src/config.py`.
Everything is YAML; no env vars for business logic.

### `configs/schema.yaml`

Column types and validation rules. Also declares `time.horizon_months`,
which the tuning and training modules read to size the backtest.

```yaml
dataset:
  name: skytek_edge
  source: data/raw/dataset2026.parquet

time:
  sale_date: sale_date
  release_date: release_date
  last_observed_month: "2026-08-30"
  forecast_month: "2026-10-01"
  horizon_months: 2

target:
  name: total_price
  transform: log

segment_keys: [generation, grade, storage_gb, customer_type]

features:
  numerical:
    - storage_gb
    - months_on_market
    - age_at_sale_days
  temporal:
    - month_sin
    - month_cos
    - quarter
  rolling:
    - recent_price_30d
    - recent_volume_30d
    - seg_roll_3m_median
    - seg_slope_6m
  categorical:
    - generation
    - grade
    - customer_type
```

**Used by:** feature engineering, the API's `_feature_row()`, the drift
detectors, and `src/paths.py` indirectly (via `config.pipeline()`).

### `configs/pipeline.yaml`

Runtime paths, review thresholds, tuning knobs, and the engine selector.

```yaml
training:
  engine: closure          # legacy | closure
  backtest:
    horizon_months: 2
    min_train_months: 12
  tuning:
    n_trials: 20

forecast:
  generations: [8, 10, 11]
  grades: ["Grade A", "Grade B", "Grade C"]

review:
  flag_if_divergence_from_recent_pct: 25.0

retraining:
  min_improvement_pct: 2.0

conformal:
  target_coverage: 0.9
  half_life_months: 6
```

**Used by:** `src/paths.py` (engine), `pipelines/train_v2.py` (backtest
window), `pipelines/tune_v2.py` (trial count), `Service.predict` (review
threshold), `pipelines/promote.py` (min improvement).

### `configs/models.yaml`

Two family registries — one per engine.

```yaml
families:                  # legacy engine
  ridge:    {module: sklearn.linear_model, class: Ridge,    params: {alpha: 1.0}}
  linear:   {module: sklearn.linear_model, class: LinearRegression}
  catboost: {module: catboost, class: CatBoostRegressor,
             params: {iterations: 400, depth: 6, learning_rate: 0.05, verbose: 0}}

closure_families:          # closure engine
  naive_decay:              {closure: naive_decay,              params: {}, complexity: 1}
  recent_median:            {closure: recent_median,            params: {}, complexity: 1}
  rolling_ridge:            {closure: rolling_ridge,
                             params: {alpha: 1.0, encoder_type: target, smoothing: 20.0},
                             complexity: 2}
  rolling_catboost:         {closure: rolling_catboost,
                             params: {iterations: 400, depth: 6, learning_rate: 0.05},
                             complexity: 5}
  rolling_catboost_tuned:   {closure: rolling_catboost,
                             params: {iterations: 800, depth: 4, learning_rate: 0.02},
                             complexity: 5}
  rolling_catboost_mono:    {closure: rolling_catboost_mono,
                             params: {iterations: 400, depth: 6, learning_rate: 0.05,
                                      monotone_feature: months_on_market,
                                      monotone_direction: -1},
                             complexity: 5}
```

**Used by:** `available_families()` (legacy) and
`build_family_closure()` (closure).

### `configs/routing.yaml`

Rules for which population and channel each cell belongs to.

```yaml
rules:
  - match: { generation: 8 }
    population: Gen8
  - match: { generation: 10 }
    population: Gen10
  - match: { generation: 11, grade: "Grade B" }
    population: Gen11_B
  - match: { generation: 11 }
    population: Gen11
  - default: { population: AllGen }

channels:
  - { customer_type: B2B, channel: B2B }
  - { customer_type: B2C, channel: B2C }
  - { default: { channel: Combined } }
```

**Used by:** `src/routing/selector.py` at both build and serve time.

### `configs/drift_thresholds.yaml`

Per-detector thresholds and combined-vote weights.

```yaml
data_drift:       {psi_warning: 0.1, psi_critical: 0.2}
prediction_drift: {ks_warning: 0.05, ks_critical: 0.15}
concept_drift:    {rmse_ratio_warning: 1.2, rmse_ratio_critical: 2.0}
combined:
  weights: {data: 0.3, prediction: 0.4, concept: 0.2, quality: 0.1}
```

### `configs/offers/*.yaml`

Per-offer inputs. Used by `make offer OFFER=<name>` and by the dashboard's
Offer page.

---

## 2. Pipeline stages

Each stage lives in `pipelines/<name>.py` and exposes `run()`. Host-side
runs go through `scripts/run_pipeline.py --stage <name>`; container-side
through Airflow.

### `load.py` — raw → interim

Reads `data/raw/dataset2026.parquet`, validates against `schema.yaml`,
coerces dtypes, writes `data/interim/listings.parquet` and
`data/raw/listings_raw.csv`. Generates a synthetic dataset if the source
is missing.

### `preprocess.py` — interim → processed

Cleans outliers (target clips at 1st/99th percentile), normalizes
categories, drops null targets.

### `features.py` — feature engineering

Adds the 10 derived columns listed in `schema.yaml`:

| Feature | Derivation |
|---|---|
| `age_at_sale_days` | `sale_date - release_date[generation]` |
| `months_on_market` | `age_at_sale_days / 30.44` |
| `month_sin`, `month_cos` | cyclical month encoding |
| `quarter` | `sale_date.quarter` |
| `recent_price_30d` | rolling 30-obs mean of `total_price` per segment |
| `recent_volume_30d` | rolling 30-obs count |
| `seg_roll_3m_median` | trailing 90-day median of `total_price` per segment |
| `seg_slope_6m` | OLS slope of `log(price)` vs. days over the trailing 180 days |

Output: overwrites `data/processed/features.parquet`.

### `tune_v2.py` — Optuna tuning (closure engine only)

For every (population, channel):

1. Build the segment frame
2. Run `tune_family(..., family="ridge")` — 20 Optuna trials with Hyperband
3. Run `tune_family(..., family="catboost")` — same
4. Log the parent run + every trial to MLflow under `skytek_pricing_tuning`
5. Write `data/processed/v2/tuned_params.json` **incrementally** — a crash
   doesn't lose completed studies; a rerun skips combos already present

15 combos × 2 families = **30 studies**. ETA ~15–30 min on 8+ cores.

### `train.py` — dispatcher

Reads `training.engine` and either:

- `legacy` → runs the v1 loop inline
- `closure` → imports and calls `pipelines.train_v2.run()`

### `train_v2.py` — closure training

For each of the 90 combinations (5 pops × 3 chans × 6 families):

1. `build_family_closure(name, params, features)` — returns a `fit_predict`
   closure
2. `run_backtest(fit_predict_fn, segment_df, features, cats)` — rolling
   monthly origins
3. `summarise_backtest(bt)` — MAE / MAPE / overfit gap
4. Final fit on 100% of segment data via `model_sink`
5. Dump a **bundle dict** to `models/store_v2/<pop>__<chan>__<fam>.joblib`
6. Log one MLflow run to `skytek_pricing_v2`
7. Write cell-level evidence to `data/processed/v2/backtest_evidence.csv`

The `rolling_catboost_tuned` and `rolling_catboost_mono` families read
per-(pop, chan) tuned params from `tuned_params.json`.

**Bundle shape** (see `src/api/predictor.py`):

```python
{
    "family":          "RollingTrendRegression" | "CatBoost" | "CatBoost_MonotonicAge" | "NaiveDecay" | "RecentMedian",
    "closure":         "rolling_ridge" | "rolling_catboost" | ...,
    "params":          {...},
    "model":           fitted estimator (or None for rule-based),
    "encoder":         SmoothedTargetEncoder (or None),
    "feature_columns": [...],
    "num_cols":        [...],
    "cat_cols":        [...],
    "smearing":        float,
    "trained_at":      ISO datetime,
    "n_train":         int,
    "metrics":         {...}
}
```

### `route.py` — routing table

Reads `paths.evidence_csv()`, picks the best family per cell, writes
`data/routing_table.json` (54 entries). Then reads
`paths.oos_parquet()` and computes conformal q_hat per cell, writing
`models/conformal_q.json`.

### `evaluate.py` — routing backtest

Re-runs the OOS predictions with the router's picks, produces a per-cell
roll-up. Confirms the router improves on any single global model.

### `promote.py` — promotion gate

Reads `paths.evidence_csv()`, computes median MAE, compares against
`data/promotion_state.json`. If improvement ≥
`retraining.min_improvement_pct`, bumps the `version` counter. Writes the
new state file.

---

## 3. Airflow DAGs

Four DAGs, all in `dags/`. All tasks use `BashOperator` or
`PythonOperator`; no custom operators.

### `ingestion_dag.py`

```
load → preprocess → features
```

- Schedule: daily 06:00 UTC
- Retries: 1, 2 min delay
- All tasks: `cd /opt/airflow && python -m pipelines.<stage>`

The `cd` prefix is required because `BashOperator` runs in a temp
directory.

### `tuning_dag.py`

```
tune_families → verify_checkpoint
```

- Schedule: weekly Sunday 03:00 UTC
- Retries: 0 (tuning is long; don't auto-retry)
- `tune_families` runs `python -m pipelines.tune_v2` inside the container.
- Set `TUNING_HOST_DISPATCH=false` in the airflow env to run in-process.
- `verify_checkpoint` reads `tuned_params.json` and asserts it exists with
  at least 5 combos.

### `training_dag.py`

```
train → route → evaluate → promote
```

- Schedule: weekly Monday 04:00 UTC
- Retries: 1, 2 min delay
- Triggered by `inference_monitoring.trigger_retrain`
- All tasks: `cd /opt/airflow && python -m pipelines.<stage>`

### `inference_monitoring_dag.py`

```
prepare_windows → run_detection → branch ─┬→ trigger_retrain
                                          └→ no_retrain
```

- Schedule: every 6 hours (`0 */6 * * *`)

**`prepare_windows`** is a `PythonOperator`. If `data/windows/current.parquet`
doesn't exist, it raises `AirflowSkipException` — cold start cascades a
`skipped` state through all downstream tasks instead of a red DAG.

**`run_detection`** is a `PythonOperator` calling
`scripts.run_detection.main`. It's a `PythonOperator` (not `BashOperator`)
because the script pushes `combined_severity` as a named xcom via
`get_current_context()`.

**`branch`** is a `BranchPythonOperator` — reads the xcom, coerces
`Severity` enums to lowercase strings, returns `trigger_retrain` or
`no_retrain`.

**`trigger_retrain`** is a `TriggerDagRunOperator` pointing at `training`.

### Reading DAG state

```bash
make airflow-runs  DAG=training
make airflow-tasks DAG=training
make airflow-task-log DAG=training TASK=train
```

Or use the UI at http://localhost:8080.

---

## 4. Model layer

### Segment structure

Segments are `(population, channel)`; models are `(population, channel,
family)`. The closure engine fits all six families on every (pop, chan)
where data allows.

| Population | Rule |
|---|---|
| `Gen8` | generation == 8 |
| `Gen10` | generation == 10 |
| `Gen11` | generation == 11 |
| `Gen11_B` | generation == 11 AND grade == "Grade B" |
| `AllGen` | fallback for any generation not otherwise matched |

| Channel | Rule |
|---|---|
| `B2B` | customer_type == "B2B" |
| `B2C` | customer_type == "B2C" |
| `Combined` | pooled B2B + B2C |

### Routing table

`data/routing_table.json` has 54 keys of the form
`"<gen>|<grade>|<storage>|<channel>"`, each mapping to a bundle:

```json
"11|Grade A|128|B2B": {
  "population": "AllGen",
  "channel":    "B2B",
  "family":     "rolling_catboost",
  "mae":        33.50
}
```

`n_routes: 54` in `/health` is this count.

### Log-target and smearing

All fitted models train on `log(total_price)`. Predictions invert with
`exp(pred) × smearing`, where `smearing = mean(exp(train_residuals))`.

Rule-based families (`naive_decay`, `recent_median`) return log-space
predictions directly; `bundle_predict` exp's them.

### `src/paths.py`

Every path the pipeline touches is resolved through this module. Adding a
new artifact means adding a function here, not hardcoding a string.

```python
paths.engine()                  # "legacy" | "closure"
paths.is_v2()                   # bool
paths.evidence_dir()            # data/processed[/v2]
paths.evidence_csv()            # backtest_evidence.csv
paths.evidence_by_model_csv()
paths.oos_parquet()             # backtest_oos.parquet
paths.model_store()             # models/store[_v2]
paths.promotion_state()         # data/promotion_state.json
paths.routing_table()           # data/routing_table.json
paths.conformal_q()             # models/conformal_q.json
```

### `src/api/predictor.py`

Given a bundle and a feature row, returns a price. Dispatches on
`bundle["family"]`:

| Family | Path |
|---|---|
| `NaiveDecay` | `exp(log(seg_roll_3m_median) + seg_slope_6m × horizon)` |
| `RecentMedian` | `exp(log(seg_roll_3m_median))` |
| `RollingTrendRegression` | encode numerics + OOF-cats, `model.predict`, `exp` |
| `CatBoost` / `CatBoost_MonotonicAge` | `model.predict(feature_columns)`, `exp` |

The result is multiplied by `bundle["smearing"]`.

---

## 5. Conformal prediction

### What it gives you

A prediction interval `[price - q, price + q]` such that the true price
falls inside with target coverage (default 0.9). No distributional
assumption.

### Weighted split conformal

`src/conformal/weighted.py`:

1. Split training into fit (75%) + calibration (25%)
2. Fit the model on fit; compute `|y - ŷ|` on calibration
3. `q_hat` = the `⌈(n+1)(1-α)⌉/n` empirical quantile
4. Weighted variant: re-weight residuals by a segment-similarity kernel

### Storage

`models/conformal_q.json` — one entry per cell, keyed by
`"<gen>|<grade>|<storage>|<channel>"`.

### Refresh

`pipelines/route.py` recomputes it on every training run. There is no
separate promotion step for the conformal table.

---

## 6. Serving API

`src/api/main.py` builds the app via `create_app()`, plus a module-level
`app = create_app()` for uvicorn and tests.

### Endpoints

**`GET /health`**

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "skytek_pricing",
  "model_version": 1,
  "alias": "production",
  "mae": 28.99,
  "promoted_at": "2026-09-26T15:16:13+00:00",
  "n_models": 90,
  "n_routes": 54,
  "n_q_hat": 54
}
```

**`POST /predict`**

Request:
```json
{"generation": 11, "storage_gb": 128, "grade": "Grade B",
 "customer_type": "B2B", "month": "2026-10-01"}
```

Response:
```json
{
  "price": 353.34, "lo": 310.91, "hi": 395.76, "month": "2026-10-01",
  "model": {"population": "AllGen", "channel": "Combined",
            "family": "rolling_catboost", "mae": 20.18},
  "flagged_for_review": false,
  "recent_actual": 352.92
}
```

**`POST /predict/batch`** — array of requests → array of responses.

**`GET /model-info`** — `{"n_models": 90, "n_routes": 54, "n_q_hat": 54}`.

**`GET /metrics`** — Prometheus exposition of the three gauges:
`skytek_models_loaded`, `skytek_routes`, `skytek_q_hat_segments`.

**`POST /forecast`** — `{"month": "2026-10-01"}` → array of predictions
over the (gen × grade × storage ∈ {128, 256} × channel) grid. Used by the
dashboard's Forecast page.

**`GET /tuning-status`** — reads `data/processed/v2/tuned_params.json`:

```json
{"status": "ready", "combos": 15, "ridges": 15, "catboosts": 15,
 "paths": ["Gen8|B2B", "Gen8|B2C", ...]}
```

**`GET /tuning-leaderboard`** — queries MLflow for the
`skytek_pricing_tuning` experiment, returns one row per parent study with
`best_value` and `best_params`. The dashboard's Tuning page consumes this.

### Latency

Warm `/predict` is ~4 ms. Cold first request is ~10 ms.

### Fault tolerance

If MLflow is unreachable at startup, `Service.load()` catches and logs.
The API still starts; `/predict` uses the naive fallback.

---

## 7. Offer policy engine

`src/offer/recommender.py` — a pure function.

### Inputs

- `offer_eur`: the total offer amount
- `per_grade`: DataFrame with `grade`, `qty`, `model_point_eur`,
  `recent_median_eur`, `status` (`OK` or `Review`)
- `cost_total_eur`: our cost basis for the bundle
- `conformal_lo_eur`, `conformal_hi_eur`: bundle-level CI

### Logic

1. For each grade, use the model point estimate unless flagged for review,
   in which case use the recent median.
2. `fair_value = Σ(price_used × qty)`.
3. Four candidate floors:
   - `cost_basis × 1.10`
   - `recent_median_total × 0.97`
   - `fair_value × 0.95`
4. `floor = max(candidates)`; record which one binds.
5. Verdict:
   - `offer ≥ fair_value` → **ACCEPT**
   - `offer ≥ floor` → **COUNTER**
   - `offer ≥ cost_total × 1.05` → **CONDITIONAL**
   - else → **REJECT**
6. Counter range is `[fair_value × 0.99, fair_value × 1.02]`.

The engine also emits a markdown block with a per-grade table, conditions,
and a rationale string — this is what the Offer page renders.

---

## 8. Monitoring and drift

### Detectors

Four signals in `src/monitoring/drift.py`:

| Signal | Metric | Warn / Critical |
|---|---|---|
| Data | PSI per column | 0.1 / 0.2 |
| Prediction | KS statistic | 0.05 / 0.15 |
| Concept | RMSE ratio (cur/ref) | 1.2 / 2.0 |
| Quality | category novelty rate | per-config |

### Combined severity

Weighted vote. **Any** `critical` → combined `critical`.

### Sampling

`scripts/run_detection.py` samples the reference and current windows
(default `SAMPLE_N=2000`) before computing prediction/concept drift. Data
and quality use the full windows.

### Pushgateway

`src/monitoring/pushgateway.py:push_all` pushes:

| Metric | Labels | Value |
|---|---|---|
| `drift_severity` | `signal`, `severity` | 0 / 1 / 2 |
| `drift_metric` | `signal` | detector value |
| `drift_combined_severity` | — | 0 / 1 / 2 |
| `drift_run_timestamp` | — | unix seconds |

Pushgateway URL from `PUSHGATEWAY_URL` (default
`http://pushgateway:9091`). On the host, override to
`http://localhost:9091`.

### XCom integration

`scripts/run_detection.py` also pushes `combined_severity` as a named xcom
via `get_current_context()`. This requires the calling operator to be a
`PythonOperator`, not a `BashOperator`.

### Alerts

`infrastructure/docker/prometheus/alert_rules.yml` defines three rules
(`ApiDown`, `HighPredictionLatency`, `DriftDetected`). Visible at
http://localhost:9090/alerts.

---

## 9. Dashboard

`src/dashboard/` — Streamlit app, ten pages.

### Structure

```
src/dashboard/
├── app.py                entry point; sidebar radio + page dispatch
├── lib.py                shared helpers (api_get, api_post, load_dataframe)
└── _pages/               (underscore prefix hides them from Streamlit's
    ├── __init__.py        auto-multipage detection)
    ├── slide_deck.py
    ├── overview.py
    ├── data_explorer.py
    ├── features.py
    ├── models.py
    ├── predict.py
    ├── forecast.py
    ├── offer.py
    ├── drift.py
    └── tuning.py
```

### Environment variables

| Var | Default | Purpose |
|---|---|---|
| `API_URL` | `http://api:8000` | Base URL for API calls |
| `DATA_ROOT` | `/app/data` | Where to find parquet files |
| `MODELS_ROOT` | `/app/models` | Artifact browsing |
| `REPORTS_ROOT` | `/app/reports` | Reports directory |
| `CONFIGS_ROOT` | `/app/configs` | Config file reading |

### Page-by-page

| Page | Data source |
|---|---|
| Slide Deck | Static content (six-step framework) |
| Overview | `/health` |
| Data Explorer | `data/` parquet files |
| Features | `data/processed/features.parquet` |
| Models | `/model-info` + `models/store_v2/` |
| Predict | `/predict` |
| Forecast | `/predict/batch` + `features.parquet` |
| Offer | `/predict/batch` + policy engine |
| Drift | `data/windows/current.parquet` vs. `reference.parquet` |
| Tuning | `/tuning-status` + `/tuning-leaderboard` |

### Rebuilding

`src/` is baked into the dashboard image. After editing a page:

```bash
make recreate-dashboard
```

---

## 10. Docker stack

`docker-compose.yml` defines 8 services.

### Services

**`postgres`** — `postgres:16-alpine`. Volume `postgres-data`. Runs
`infrastructure/init/init-db.sql` on first boot to create the `mlflow`
database.

**`mlflow`** — custom image from `infrastructure/docker/mlflow/Dockerfile`.
Pinned: `mlflow==2.16.2`, `sqlalchemy>=2.0.38,<2.1`.

**`airflow`** — inherits `x-airflow-common`. Runs `airflow db migrate`,
creates the admin user, starts scheduler + webserver. Exposes 8080.

Custom Dockerfile additions:
- `curl` (healthcheck)
- `libgomp1` (LightGBM/XGBoost runtime)
- `scikit-learn==1.5.2` (pinned to match the training host)
- `apache-airflow-providers-amazon` uninstalled to silence pyOpenSSL noise

**`api`** — FastAPI. `build: Dockerfile.app`. Exposes 8000.

**`dashboard`** — Streamlit. `build: Dockerfile.streamlit`. Exposes 8501.
Bind-mounts `data/`, `models/`, `reports/`, `configs/` read-only.

**`prometheus`** — `prom/prometheus:v2.54.0`. Exposes 9090.

**`pushgateway`** — `prom/pushgateway:v1.9.0`. Exposes 9091.

**`grafana`** — `grafana/grafana:11.2.0`. Exposes 3000.

### Networks and volumes

One default bridge network. Everything resolves by service name.

Volumes: `postgres-data`, `mlflow-artifacts`, `airflow-logs`,
`prometheus-data`, `grafana-data`.

### Timezone

All services read `TZ` from `.env` (default `Europe/Tallinn`).
`AIRFLOW__WEBSERVER__DEFAULT_UI_TIMEZONE` matches.

### Data volumes

| Host | Container | Purpose |
|---|---|---|
| `./dags` | `/opt/airflow/dags` | Airflow DAG files |
| `./pipelines` | `/opt/airflow/pipelines` | Pipeline modules |
| `./src` | `/opt/airflow/src` | Library code |
| `./configs` | `/opt/airflow/configs` | YAML config |
| `./scripts` | `/opt/airflow/scripts` | CLI helpers |
| `./data` | `/opt/airflow/data`, `/app/data` | Data artifacts |
| `./models` | `/opt/airflow/models`, `/app/models` | Model bundles |
| `./reports` | `/opt/airflow/reports`, `/app/reports` | Generated reports |

---

## 11. Local development

### Environment

```bash
make setup      # once
make sync       # after pulling changes to pyproject.toml / uv.lock
```

### Running the pipeline without Docker

```bash
make pipeline-full      # closure engine (v2), full tuning
make pipeline-fast      # legacy engine (v1), no tuning
make pipeline-resume    # continue from the last failed task
make pipeline-train     # one stage
make verify             # end-to-end offline check
make forecast           # generate a price sheet
```

### Linting and testing

```bash
make lint       # ruff check
make fmt        # ruff check --fix
make test       # pytest
```

### Changing DAGs

DAG files under `dags/` are bind-mounted into the airflow container.
Airflow re-reads them every 30 seconds. Force a reload:

```bash
docker compose exec -T airflow airflow dags reserialize
```

### Changing the API or dashboard code

`src/` is baked into the api and dashboard images. After editing:

```bash
make recreate-api
make recreate-dashboard
```

### Adding a Python dependency

```bash
uv add <package>            # runtime dep
uv add --group local <pkg>  # dev-only
uv lock
make sync
```

Then rebuild any container that needs it:

```bash
make rebuild
```

### Switching engines

```bash
make engine-v1   # legacy
make engine-v2   # closure
make paths       # verify

make recreate-api  # so the API picks up the new store
```

### CI/CD

`.github/workflows/ci.yml` runs three jobs on every push to `main`:

| Job | Runtime | Contents |
|---|---|---|
| `lint-and-test` | ~2 min | `uv sync` → ruff → YAML validation → pytest |
| `pipeline-verify` | ~5 min | `run_pipeline.py --stage all` → `verify_offline.py` → forecast |
| `docker-build` | ~10 min | Build all 4 images (with `free-disk-space` + nccl stub) |

---

## 12. Troubleshooting

### "All containers exited"

```bash
make ps
make logs
```

### "Airflow webserver returns 502"

Airflow is still migrating its database. Wait 3 minutes, or:

```bash
docker compose logs -f airflow | grep -E "Listening|migrate"
```

### "Dashboard shows stale code after I edited a page"

```bash
make recreate-dashboard
```

### "API returns 500 on /predict"

```bash
make logs-api SVC=api
```

Look for:
- `service load failed: ...` — MLflow unreachable at startup
- `KeyError: 'grade'` — request missing a field
- `_RemainderColsList` — sklearn version mismatch between training host and API container

### "`make api-predict` returns `json_invalid`"

The Makefile's `-d` argument for curl has a `\` inside the single-quoted
JSON body. It must be one line of JSON.

### "`PermissionError` in `prepare_windows`"

The Airflow container's UID doesn't match the host files' owner.

```bash
docker compose exec -T airflow id
ls -lan data/
```

Set `AIRFLOW_UID=$(id -u)` in `.env`, then:

```bash
docker compose up -d --force-recreate airflow
```

### "Monitoring DAG always goes `no_retrain`"

The `run_detection` task pushes `combined_severity` as an xcom. If it's a
`BashOperator`, the subprocess has no Airflow context. Verify the DAG uses
a `PythonOperator` for `run_detection`.

### "`RESOURCE_DOES_NOT_EXIST: No Experiment with id=1`"

MLflow's DB was wiped but a stale cached experiment ID lingers. Both
`pipelines/train_v2.py` and `pipelines/tune_v2.py` call
`_ensure_experiments()` at the top of `run()`, which get-or-creates the
three experiments by **name** — a fresh `docker compose down -v` no longer
requires any manual fix.

If it still fires, check `docker compose exec airflow printenv | grep
MLFLOW_EXPERIMENT`.

### "Prometheus target `mlflow` is DOWN"

MLflow doesn't expose `/metrics`. Remove that job from
`infrastructure/docker/prometheus/prometheus.yml`.

### "Airflow logs are drowning in AWS provider warnings"

Add to `infrastructure/docker/airflow/Dockerfile`:

```dockerfile
RUN pip uninstall -y apache-airflow-providers-amazon || true
```

Then `make rebuild`.

### "`make pipeline-full` fails on `evaluate`"

Check the log:

```bash
make airflow-task-log DAG=training TASK=evaluate | tail -40
```

Most common: a hardcoded path that bypasses `src/paths.py`. Any reader or
writer of evidence, OOS parquet, or routing should call `paths.*`.

### "Full reset"

```bash
docker compose down -v --remove-orphans
make data-reset
rm -f data/routing_table.json data/promotion_state.json
rm -f models/routing_table.json models/conformal_q.json models/promotion_state.json
rm -rf mlruns/ logs/

docker compose up -d --build
sleep 3m
make smoke
```

### Getting help

1. `make doctor` — versions of everything
2. `make smoke` — checks all services
3. `make logs-api SVC=<failing-service>`
4. `make airflow-task-log DAG=<dag> TASK=<task>`