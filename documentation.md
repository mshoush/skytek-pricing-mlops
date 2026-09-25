# Skytek Pricing MLOps — Documentation

Deep reference for the stack. Read `README.md` first for the quick start;
`architecture.md` for the component map; `workflow.md` for day-to-day
commands. This document fills in the details.

---

## Table of contents

1. [Configuration files](#1-configuration-files)
2. [Pipeline stages](#2-pipeline-stages)
3. [Airflow DAGs](#3-airflow-dags)
4. [Model layer](#4-model-layer)
5. [Conformal prediction](#5-conformal-prediction)
6. [Serving API](#6-serving-api)
7. [Monitoring and drift](#7-monitoring-and-drift)
8. [Dashboard](#8-dashboard)
9. [Docker stack](#9-docker-stack)
10. [Local development](#10-local-development)
11. [CI/CD](#11-cicd)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Configuration files

All runtime configuration lives in `configs/`. Loader is `src/config.py`.
Everything is YAML; no env vars for business logic.

### `configs/schema.yaml`

Defines the expected column types and validation rules for each dataset.

```yaml
features:
  numerical:
    - generation
    - storage_gb
    - age_at_sale_days
    - months_on_market
    - month_sin
    - month_cos
    - quarter
  rolling:
    - recent_price_30d
    - recent_volume_30d
  categorical:
    - grade
    - customer_type
  target: total_price
```

**Used by:** feature engineering (`pipelines/features.py`), the API's
`_feature_row()` (to know which columns to build), the drift detectors
(which columns to compare).

**Change it when:** adding a feature. New numerical columns must be added
here *and* to the corresponding `_build_recent_stats` / feature-builder
code, or the API will silently drop them.

### `configs/pipeline.yaml`

Runtime paths and thresholds.

```yaml
forecast:
  generations: [8, 10, 11]
  grades: ["Grade A", "Grade B", "Grade C"]

review:
  flag_if_divergence_from_recent_pct: 25.0
```

**Used by:** the `/forecast` endpoint (generation/grade grid), the
`review.flag_if_divergence_from_recent_pct` guardrail in
`Service.predict`.

### `configs/models.yaml`

Per-family hyperparameters.

```yaml
ridge:
  alpha: 1.0
xgboost:
  n_estimators: 400
  max_depth: 6
  learning_rate: 0.05
lightgbm:
  n_estimators: 400
  num_leaves: 31
catboost:
  iterations: 400
  depth: 6
```

**Used by:** `pipelines/train.py`. Each candidate model family is fit with
these params on every segment it's eligible for.

### `configs/routing.yaml`

Rules for which (population, channel, family) combination is eligible for
which segment, plus fallbacks.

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

families:
  small_segments: [ridge]
  medium_segments: [ridge, lightgbm]
  large_segments: [ridge, xgboost, lightgbm, catboost]
  thresholds: { small: 500, medium: 5000 }
```

**Used by:** `pipelines/route.py` to build `models/routing_table.json`, and
by `src/routing/selector.py` at serving time.

### `configs/drift_thresholds.yaml`

Thresholds for each drift detector.

```yaml
data_drift:
  psi_warning: 0.1
  psi_critical: 0.2
prediction_drift:
  ks_warning: 0.05
  ks_critical: 0.15
concept_drift:
  rmse_ratio_warning: 1.2
  rmse_ratio_critical: 2.0
combined:
  weights:
    data: 0.3
    prediction: 0.4
    concept: 0.2
    quality: 0.1
```

**Used by:** `src/monitoring/drift.py` when assigning severity per signal
and when combining.

### `configs/offers/*.yaml`

Per-offer evaluation inputs. Each file describes a batch of segments and
expected prices; `make offer OFFER=<name>` evaluates them.

---

## 2. Pipeline stages

Each stage lives in `pipelines/<name>.py` and exposes `main()`. Host-side
runs go through `scripts/run_pipeline.py --stage <name>`; container-side
runs go through Airflow.

### `load.py` — raw → interim

Reads all `data/raw/*.{parquet,csv}`, validates against
`configs/schema.yaml`, coerces dtypes, deduplicates by `listing_id` (or a
composite key). Output: `data/interim/listings.parquet`.

Idempotent: rerunning just overwrites.

### `preprocess.py` — interim → processed

Cleans outliers (target clips at 1st/99th percentile), normalizes text
categories (`"grade b"` → `"Grade B"`), and drops rows with null target.

Output: `data/processed/features.parquet` (though no features are added yet;
this is the pre-feature-engineering checkpoint).

### `features.py` — feature engineering

Adds the derived columns:

| Feature | Derivation |
|---|---|
| `age_at_sale_days` | `sale_date - release_date[generation]` |
| `months_on_market` | `age_at_sale_days / 30.44` |
| `month_sin`, `month_cos` | cyclical encoding of sale month |
| `quarter` | `sale_date.quarter` |
| `recent_price_30d` | rolling 30-day mean of `total_price` per segment |
| `recent_volume_30d` | rolling 30-day count per segment |

Output: overwrites `data/processed/features.parquet` with all features.

### `train.py` — per-segment model fitting

The core of the system.

1. Loads `data/processed/features.parquet`
2. Splits chronologically: 70% train, 30% eval
3. For each (population, channel) segment in `configs/routing.yaml`:
   - Fits every eligible family (based on segment size thresholds)
   - Evaluates on the eval split: MAE, RMSE, MAPE
   - Logs each fit as an MLflow run
   - Writes the winning family's model to `models/store/<pop>__<chan>__<fam>.joblib`
   - Records the candidate's metrics in the routing table

Also fits a **smearing factor** (Duan's smearing) for each log-target
model, to correct for the bias introduced by `exp(log_pred)`.

Output: `models/store/*.joblib`, MLflow runs.

### `route.py` — routing table generation

Picks, per segment, the best-performing family from the training log.
Writes `models/routing_table.json`:

```json
{
  "Gen11_B|B2B|128": {"population": "Gen11_B", "channel": "B2B",
                      "family": "ridge", "mae": 34.2, "n": 1234}
}
```

Also computes the **conformal calibration quantiles** at this stage (see
§5). Output: `models/routing_table.json`, `models/conformal_q.json`.

### `evaluate.py` — routing backtest

Walks the eval split in time order; for each row, looks up the segment and
its routed model, computes the prediction, and accumulates out-of-sample
metrics. Writes:

- `data/processed/backtest_oos.parquet` — per-row predictions
- `data/processed/backtest_evidence.csv` — per-segment summary
- `data/processed/backtest_evidence_by_model.csv` — per-family summary

This is what proves the routing table actually helps vs. a global model.
The `routing-evidence` make target rebuilds these from the parquet.

### `promote.py` — MLflow alias update

Registers the newly trained models under the name `skytek_pricing` if not
already registered, creates a new version per segment, and updates the
`production` alias.

Output: `models/promotion_state.json` with what was promoted.

---

## 3. Airflow DAGs

Three DAGs, all in `dags/`. All use `BashOperator` or `PythonOperator`
exclusively; no custom operators.

### `ingestion_dag.py`

```
load → preprocess → features
```

- **Schedule:** daily at 06:00 UTC
- **Retries:** 1, 2 min delay
- **All tasks:** `cd /opt/airflow && python -m pipelines.<stage>`

The `cd` prefix is required because `BashOperator` runs in a temp directory;
relative paths (`configs/schema.yaml`) only resolve from `/opt/airflow`.

### `training_dag.py`

```
train → route → evaluate → promote
```

- **Schedule:** weekly (Monday 04:00 UTC)
- **Retries:** 1, 2 min delay
- **Triggered by:** `inference_monitoring`'s `trigger_retrain` task

Same `cd /opt/airflow &&` pattern on all four.

### `inference_monitoring_dag.py`

```
prepare_windows → run_detection → branch ─┬→ trigger_retrain
                                          └→ no_retrain
```

- **Schedule:** every 6 hours (`0 */6 * * *`)
- **Retries:** 1, 2 min delay

**`prepare_windows`** is a `PythonOperator`:

```python
def _prepare_windows() -> None:
    if not WINDOW_PATH.exists():
        raise AirflowSkipException(f"No current window at {WINDOW_PATH}...")
    subprocess.run([sys.executable, "-m", "scripts.prepare_windows"], check=True)
```

The `AirflowSkipException` handles cold start: no window file means nothing
to detect drift against. Skipping cascades to all downstream tasks rather
than failing the whole DAG.

**`run_detection`** is a `PythonOperator` calling `scripts.run_detection.main`.
It's a `PythonOperator` (not `BashOperator`) because the script pushes
`combined_severity` as a named xcom via `get_current_context()`, which
only works in-process.

**`branch`** is a `BranchPythonOperator`:

```python
def _branch(**context) -> str:
    sev = context["ti"].xcom_pull(task_ids="run_detection", key="combined_severity")
    if hasattr(sev, "value"):
        sev = sev.value
    sev = str(sev).lower() if sev is not None else ""
    return "trigger_retrain" if sev == "critical" else "no_retrain"
```

**`trigger_retrain`** is a `TriggerDagRunOperator` pointing at `training`.

**`no_retrain`** is a `BashOperator` with `trigger_rule=ALL_DONE` — it fires
regardless of whether the branch chose it, as a clear "nothing to do" log
line. Harmless.

### Reading DAG state

```bash
make airflow-runs  DAG=training
make airflow-tasks DAG=training
make airflow-task-log DAG=training TASK=train
```

Or use the UI at http://localhost:8080.

### Cold start behaviour

On a fresh checkout, the monitoring DAG skips cleanly because no window
exists yet. To generate one:

```bash
make drift-demo SCENARIO=covariate_shift
```

Then retrigger.

---

## 4. Model layer

### Segment structure

Segments are `(population, channel)`; models are `(population, channel,
family)`. Not every family is fit for every segment — small segments only
get `ridge`.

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
| `Combined` | fallback when B2B or B2C is too small for its own model |

| Family | Eligible when |
|---|---|
| `ridge` | always (last-resort fallback) |
| `lightgbm` | segment has ≥ 500 training rows |
| `xgboost` | segment has ≥ 5000 training rows |
| `catboost` | segment has ≥ 5000 training rows |

### Log-target and smearing

All models are trained on `log(total_price)`, then inverted with
`exp(pred) * smearing`. The smearing factor corrects for the Jensen gap
introduced by exponentiating a mean of logs.

### Artifacts

Each `models/store/<pop>__<chan>__<fam>.joblib` contains:

```python
{
    "model": <fitted sklearn-compatible estimator>,
    "smearing": float,             # Duan's factor
    "features": [...],             # ordered feature names
    "trained_at": ISO datetime,
    "n_train": int,
    "metrics": {"mae": ..., "rmse": ..., "mape": ...}
}
```

### Routing at inference

`src/routing/selector.py:lookup(routing, generation, grade, storage_gb,
customer_type)` returns a dict `{population, channel, family, mae}`.

The lookup is pure dict access — no I/O. The full routing table (36
entries) is loaded once into memory at API startup.

---

## 5. Conformal prediction

### What it gives you

A prediction interval `[price - q, price + q]` such that the true price
falls inside with a target coverage probability (e.g. 90%).

Unlike Bayesian intervals, it makes **no distributional assumption** and
works with any underlying model.

### Weighted split conformal

`src/conformal/weighted.py`:

1. Take the training data and hold out a **calibration set** (25% of the
   training rows).
2. Fit the model on the remaining 75%.
3. Compute residuals `|y - ŷ|` on the calibration set.
4. For a target coverage `1 - α`, `q_hat` is the `⌈(n+1)(1-α)⌉/n` quantile
   of those residuals.
5. **Weighted** version: residuals are re-weighted by a similarity kernel
   between each calibration point and the query point's segment. Points
   from the query's own segment count more.

### Storage

`models/conformal_q.json`:

```json
{
  "Gen11_B|B2B|128": {"q_hat": 42.15, "n_calib": 289},
  "Gen11|B2C|256":   {"q_hat": 58.71, "n_calib": 412}
}
```

Fallback if a segment has no calibration data: the global q_hat.

### Refreshing

`pipelines/route.py` recomputes `conformal_q.json` on every training run.
`promote.py` promotes it alongside the models. There's no separate
conformal promotion step.

---

## 6. Serving API

`src/api/main.py` builds the FastAPI app via `create_app()`. Module-level
`app = create_app()` so both `uvicorn src.api.main:app` and
`from src.api.main import app` work.

### Endpoints

**`GET /health`**

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_name": "skytek_pricing",
  "model_version": "46",
  "alias": "production",
  "n_models": 45,
  "n_routes": 36,
  "n_q_hat": 36
}
```

The `model_version` lookup hits MLflow's registry via
`get_model_version_by_alias("skytek_pricing", "production")`. If MLflow is
unreachable, the field is `null` but the endpoint still returns 200 — the
service itself is healthy.

**`POST /predict`**

Request:
```json
{"generation": 11, "storage_gb": 128, "grade": "Grade B",
 "customer_type": "B2B", "month": "2026-10-01"}
```

Response:
```json
{
  "price": 445.31, "lo": 288.14, "hi": 602.49, "month": "2026-10-01",
  "model": {"population": "Gen11_B", "channel": "B2B",
            "family": "ridge", "mae": 34.2},
  "flagged_for_review": false,
  "recent_actual": 472.29
}
```

`recent_actual` is the rolling 30-day mean from the reference frame;
`flagged_for_review` is true if `|price - recent_actual| / recent_actual`
exceeds `configs/pipeline.yaml`'s threshold.

**`GET /model-info`**

```json
{"n_models": 45, "n_routes": 36, "n_q_hat": 36}
```

**`GET /metrics`** — Prometheus exposition format:

```
# HELP skytek_models_loaded ...
# TYPE skytek_models_loaded gauge
skytek_models_loaded 45
# HELP skytek_routes ...
skytek_routes 36
# HELP skytek_q_hat_segments ...
skytek_q_hat_segments 36
```

**`POST /forecast`**

Request: `{"month": "2026-10-01"}`

Response: an array of `PredictResponse`, one per
(generation, grade, storage in [128, 256], channel in [B2B, B2C]).

### Latency

After the pre-aggregated `recent_stats` cache, `/predict` is ~4 ms warm.
Cold first request is ~10 ms (feature build).

### Fault tolerance

If MLflow is unreachable at startup, `Service.load()` catches the exception
in `get_service()` and logs. The API starts, `/predict` returns the naive
fallback (median price + ±20% interval), and `/health` shows the reduced
model count. This is intentional: a serving container should never fail to
start because a dependency is down.

---

## 7. Monitoring and drift

### Detectors

Four signals, defined in `src/monitoring/drift.py`.

**Data drift** — per-feature PSI between the reference and current windows.

```
PSI = Σ (p_ref - p_cur) * ln(p_ref / p_cur)
```

Interpretation: `< 0.1` stable, `0.1-0.2` warning, `> 0.2` critical.

**Prediction drift** — two-sample KS test on the predicted price
distributions.

**Concept drift** — RMSE ratio `cur_rmse / ref_rmse`. Values > 1.2 warn;
> 2.0 is critical. If the model's residuals on new data have grown, the
relationship it learned has shifted.

**Quality drift** — for categorical columns, the fraction of rows whose
category wasn't seen in the reference window (novelty rate).

### Combined severity

Each detector returns a `DriftResult(signal, severity, metric, detail)`.

`drift.combined(results)` takes a weighted vote:

```python
weights = {"data": 0.3, "prediction": 0.4, "concept": 0.2, "quality": 0.1}
```

If **any** detector says `critical`, combined is `critical`. Otherwise the
weighted score determines `warning` vs `ok`.

### Sampling

The `scripts/run_detection.py` script samples the reference and current
windows before computing prediction/concept drift (default `SAMPLE_N=2000`).

Data and quality drift use the **full** windows — they don't need
predictions, so there's no reason to subsample.

### Pushgateway integration

`src/monitoring/pushgateway.py:push_all(results, combined)` pushes:

| Metric | Labels | Value |
|---|---|---|
| `drift_severity` | `signal`, `severity` | 0 (ok) / 1 (warning) / 2 (critical) |
| `drift_metric` | `signal` | the detector's numeric value |
| `drift_combined_severity` | — | combined value |
| `drift_run_timestamp` | — | unix seconds |

Pushgateway address comes from `PUSHGATEWAY_URL` (default
`http://pushgateway:9091`, set in compose).

### XCom integration

After pushing, `scripts/run_detection.py` also does:

```python
try:
    from airflow.operators.python import get_current_context
    ctx = get_current_context()
    sev_value = str(getattr(combined.severity, "value", combined.severity)).lower()
    ctx["ti"].xcom_push(key="combined_severity", value=sev_value)
except Exception as e:
    print(f"[drift] xcom_push skipped: {type(e).__name__}: {e}")
```

The `try/except` makes it work both standalone and inside Airflow.

### Alerts

`infrastructure/docker/prometheus/alert_rules.yml`:

| Alert | Condition | Severity |
|---|---|---|
| `ApiDown` | `up{job="api"} == 0` for 2m | critical |
| `HighPredictionLatency` | p95 > 1s for 5m | warning |
| `DriftDetected` | `model_drift_score > 0.3` for 10m | warning |

Alerts fire in Prometheus; they're visible at http://localhost:9090/alerts.

---

## 8. Dashboard

`src/dashboard/` — Streamlit app.

### Structure

```
src/dashboard/
├── app.py                entry point; sidebar radio + page dispatch
├── lib.py                shared helpers
└── _pages/               (underscore prefix hides them from Streamlit's
    ├── __init__.py        auto-multipage detection)
    ├── overview.py
    ├── data_explorer.py
    ├── features.py
    ├── models.py
    ├── predict.py
    └── drift.py
```

### Environment variables

| Var | Default | Purpose |
|---|---|---|
| `API_URL` | `http://api:8000` | Base URL for API calls |
| `DATA_ROOT` | `/app/data` | Where to find parquet files |
| `MODELS_ROOT` | `/app/models` | Artifact browsing |
| `REPORTS_ROOT` | `/app/reports` | Reports directory |
| `CONFIGS_ROOT` | `/app/configs` | Config file reading |

### Rebuilding the dashboard after edits

`src/` is baked into the dashboard image. After editing any page:

```bash
make recreate-dashboard
```

---

## 9. Docker stack

`docker-compose.yml` defines 8 services.

### Services

**`postgres`** — `postgres:16-alpine`. Volume `postgres-data`. Runs
`infrastructure/init/init-db.sql` on first boot to create the `mlflow`
database.

**`mlflow`** — custom image from `infrastructure/docker/mlflow/Dockerfile`.
Pinned: `mlflow==2.16.2`, `sqlalchemy>=2.0.38,<2.1`.

**`airflow`** — inherits `x-airflow-common`. Runs `airflow db migrate`,
creates the admin user, starts scheduler + webserver. Exposes port 8080.

Custom Dockerfile additions:
- `curl` (healthcheck)
- `libgomp1` (LightGBM/XGBoost runtime)
- `scikit-learn==1.5.2` (pinned to match the training host)
- `apache-airflow-providers-amazon` uninstalled to silence pyOpenSSL noise

**`api`** — FastAPI. `build: Dockerfile.app`. Exposes port 8000.

**`dashboard`** — Streamlit. `build: Dockerfile.streamlit`. Exposes 8501.
Bind-mounts `data/`, `models/`, `reports/`, `configs/` read-only.

**`prometheus`** — `prom/prometheus:v2.54.0`. Exposes 9090.

**`pushgateway`** — `prom/pushgateway:v1.9.0`. Exposes 9091.

**`grafana`** — `grafana/grafana:11.2.0`. Exposes 3000.

### Networks and volumes

One default bridge network. Everything resolves by service name.

Volumes: `postgres-data`, `mlflow-artifacts`, `airflow-logs`,
`prometheus-data`, `grafana-data`.

---

## 10. Local development

### Environment

```bash
make setup      # once
make sync       # after pulling changes to pyproject.toml / uv.lock
```

### Running the pipeline without Docker

```bash
make pipeline           # full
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
Airflow re-reads them every 30 seconds. To force a reload:

```bash
make airflow-reload
```

### Changing the API or dashboard code

`src/` is baked into the api and dashboard images. After editing:

```bash
make recreate-api
make recreate-dashboard
```

### Adding a Python dependency

```bash
uv add <package>            # adds to [project] dependencies
uv add --group local <pkg>  # adds to the local dev group
uv lock                     # refresh uv.lock
make sync                   # install in .venv
```

Then rebuild any container that needs it:

```bash
make rebuild
```

---

## 11. CI/CD

`.github/workflows/ci.yml` runs three jobs on every push to `main` and
every PR targeting `main`.

### `lint-and-test`

1. `uv sync --frozen`
2. `uv run ruff check src pipelines scripts tests`
3. YAML config validation
4. `uv run pytest -v`

### `pipeline-verify`

1. `uv sync --frozen`
2. `uv run python scripts/run_pipeline.py --stage all`
3. `uv run python scripts/verify_offline.py`
4. `uv run python -m src.api.cli forecast --month 2026-10`

### `docker-build`

1. `docker compose build --parallel api dashboard mlflow airflow`
2. List resulting images

---

## 12. Troubleshooting

### "All containers exited"

```bash
make ps
make logs
```

### "Airflow webserver returns 502"

Airflow is still migrating its database. Wait 2 minutes, or:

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
JSON. It should be one line.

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
`BashOperator`, the subprocess has no Airflow context. Verify the DAG has
a `PythonOperator` for `run_detection`.

### "Prometheus target `mlflow` is DOWN"

MLflow doesn't expose `/metrics`. Remove that job from
`infrastructure/docker/prometheus/prometheus.yml`.

### "Airflow logs are drowning in AWS provider warnings"

```dockerfile
RUN pip uninstall -y apache-airflow-providers-amazon || true
```

Then `make rebuild`.

### "Full reset"

```bash
make nuke          # down + docker volume prune
make up-fresh      # clean rebuild
make pipeline      # regenerate host-side artifacts
make drift-demo    # recreate window files
```

### Getting help

1. `make doctor` — versions of everything
2. `make smoke` — checks all services
3. `make logs-api SVC=<failing-service>`
4. `make airflow-task-log DAG=<dag> TASK=<task>`