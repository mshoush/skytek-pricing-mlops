# =============================================================================
# Skytek Pricing MLOps — one Makefile to bootstrap, install, and run everything.
#
#   make            → help
#   make setup      → install uv (if missing), install Python, sync deps, write .env
#   make smoke      → check all 8 services and their endpoints
#   make up         → bring the stack up (no rebuild)
#   make rebuild    → rebuild all images and bring up
#   make drift-fire → inject drift + fire the monitoring DAG end to end
# =============================================================================

SHELL       := /bin/bash
COMPOSE     := docker compose
UV          := uv
PY          := $(UV) run python
UV_RUN      := $(UV) run
PY_VERSION  := 3.11

# ---- tunables (override on the command line) --------------------------------
OFFER       ?= neptune_2026_10
SCENARIO    ?= covariate_shift
STAGE       ?= all
PIPELINE_TIMEOUT_MINS  ?= 480
PIPELINE_POLL_INTERVAL ?= 30
DAG         ?= inference_monitoring
TASK        ?= run_detection
SVC         ?= api
TAIL        ?= 200

-include makefiles/*.mk

.DEFAULT_GOAL := help

.PHONY: help \
        pipeline-resume \
        engine engine-set engine-v1 engine-v2 paths \
        pipeline-full pipeline-fast pipeline-tune-only pipeline-train-only \
        setup setup-uv setup-python setup-env sync lock upgrade clean-env \
        env-setup env-check \
        up up-fresh rebuild down logs logs-api ps restart recreate-api recreate-dashboard \
        smoke dashboard-health port-check stats \
        pipeline pipeline-load pipeline-preprocess pipeline-features \
        pipeline-train pipeline-route pipeline-evaluate pipeline-promote \
        pipeline-offer \
        forecast offer offer-eval \
        test test-slow lint fmt typecheck \
        verify verify-offline verify-api verify-config verify-smoke routing-evidence \
        airflow-dags airflow-trigger-ingestion airflow-trigger-training \
        airflow-trigger-monitoring airflow-trigger-all \
        airflow-runs airflow-tasks airflow-states airflow-task-log airflow-clear \
        airflow-reload airflow-unpause-all airflow-pause airflow-unpause airflow-logs \
        mlflow-models mlflow-aliases mlflow-promote mlflow-runs mlflow-ui \
        api-health api-predict api-forecast api-info api-metrics \
        dashboard-open \
        prometheus-targets pushgateway-metrics grafana-open \
        drift-demo drift-disable drift-status drift-fire drift-clear \
        data-clean data-reset reports-clean mlruns-clean \
        clean nuke docker-prune doctor \
        db-shell db-tables

# =============================================================================
# HELP
# =============================================================================
# ---- engine control --------------------------------------------------------
ENGINE ?= closure

engine:
	@grep "^  engine:" configs/pipeline.yaml || echo "engine not set"

engine-set:
	@test -n "$(ENGINE)" || (echo "Usage: make engine-set ENGINE=legacy|closure"; exit 1)
	@sed -i 's/^  engine:.*/  engine: $(ENGINE)/' configs/pipeline.yaml
	@grep "^  engine:" configs/pipeline.yaml
	@echo "Note: run 'make recreate-api' to make the API pick up the new store"

engine-v1:
	@$(MAKE) --no-print-directory engine-set ENGINE=legacy

engine-v2:
	@$(MAKE) --no-print-directory engine-set ENGINE=closure

paths:                       ## Show resolved paths for the active engine
	@$(UV_RUN) python -c "\
from src import paths; \
print('engine:       ', paths.engine()); \
print('is_v2:        ', paths.is_v2()); \
print('evidence_csv: ', paths.evidence_csv()); \
print('oos_parquet:  ', paths.oos_parquet()); \
print('model_store:  ', paths.model_store()); \
"

help:
	@echo ""
	@echo "  Skytek Pricing MLOps"
	@echo "  ====================="
	@echo ""
	@echo "  Setup"
	@echo "    make setup              Install uv, Python $(PY_VERSION), deps, .env"
	@echo "    make sync               Re-sync deps from uv.lock"
	@echo "    make lock               Refresh uv.lock"
	@echo "    make upgrade            Upgrade all deps and re-lock"
	@echo "    make env-setup          Create .env from .env.example (+AIRFLOW_UID)"
	@echo "    make env-check          Verify .env contains every required var"
	@echo "    make clean-env          Remove .venv and re-sync"
	@echo ""
	@echo "  Pipeline (Docker, one-shot)"
	@echo "    make pipeline-full      Ingestion -> tuning -> training -> API reload (closure/v2)"
	@echo "    make pipeline-fast      Ingestion -> training -> API reload, no tuning (legacy/v1)"
	@echo "    make engine-v2          Switch to v2 (closure) engine"
	@echo "    make engine-v1          Switch to v1 (legacy) engine"
	@echo "    make paths              Show resolved paths for the active engine"
	@echo ""
	@echo "  Stack (Docker)"
	@echo "    make up                 Bring the stack up (uses cached images)"
	@echo "    make rebuild            Rebuild all images and bring up"
	@echo "    make up-fresh           down + rebuild (clean slate)"
	@echo "    make down               Stop the stack"
	@echo "    make logs               Tail all logs"
	@echo "    make logs-api SVC=api   Tail one service"
	@echo "    make ps                 Service status"
	@echo "    make stats              Live container resource usage"
	@echo "    make smoke              Check all 8 services + endpoints"
	@echo "    make port-check         Confirm published ports are listening"
	@echo "    make recreate-api       Rebuild + restart just the API"
	@echo "    make recreate-dashboard Rebuild + restart just the dashboard"
	@echo ""
	@echo "  Pipeline (host, no Docker)"
	@echo "    make pipeline           Full pipeline: load → train → route → promote"
	@echo "    make pipeline-train     Train only"
	@echo "    make pipeline-offer     Offer evaluation stage"
	@echo "    make forecast           October 2026 price sheet"
	@echo "    make offer              Evaluate an offer (OFFER=neptune_2026_10)"
	@echo "    make verify             End-to-end offline verification"
	@echo "    make verify-config      Validate YAML configs"
	@echo "    make routing-evidence   Rebuild backtest_evidence.csv"
	@echo ""
	@echo "  Airflow"
	@echo "    make airflow-dags                  List DAGs"
	@echo "    make airflow-runs  DAG=training    Recent runs"
	@echo "    make airflow-tasks DAG=training    Task states for latest run"
	@echo "    make airflow-states                Alias: tasks for inference_monitoring"
	@echo "    make airflow-task-log DAG=... TASK=..."
	@echo "    make airflow-clear DAG=...         Clear latest run (retry)"
	@echo "    make airflow-trigger-all           Trigger all 3 DAGs"
	@echo "    make airflow-reload                Reserialize DAGs on disk"
	@echo "    make airflow-unpause-all           Unpause every DAG"
	@echo "    make airflow-logs                  Tail Airflow service logs"
	@echo ""
	@echo "  MLflow"
	@echo "    make mlflow-models      List registered models"
	@echo "    make mlflow-aliases     Show aliases (production etc.)"
	@echo "    make mlflow-runs        Last 15 runs from the tracking server"
	@echo "    make mlflow-promote VERSION=N"
	@echo ""
	@echo "  API + UI"
	@echo "    make api-health"
	@echo "    make api-predict        POST sample Gen11/B/128/B2B"
	@echo "    make api-info           Routing table + q_hat"
	@echo "    make api-metrics        Scrape /metrics"
	@echo "    make dashboard-open     Print Streamlit URL"
	@echo "    make dashboard-health   HTTP 200 check"
	@echo ""
	@echo "  Monitoring"
	@echo "    make prometheus-targets    Prometheus target states"
	@echo "    make pushgateway-metrics   Metrics currently in Pushgateway"
	@echo "    make grafana-open          Print Grafana URL"
	@echo ""
	@echo "  Drift demo"
	@echo "    make drift-demo SCENARIO=concept_drift"
	@echo "    make drift-fire             demo + clear + trigger monitoring"
	@echo "    make drift-clear            Clear latest inference_monitoring run"
	@echo "    make drift-disable"
	@echo "    make drift-status"
	@echo ""
	@echo "  Database"
	@echo "    make db-shell           psql into the mlops database"
	@echo "    make db-tables          List tables"
	@echo ""
	@echo "  Dev"
	@echo "    make test               pytest"
	@echo "    make test-slow          pytest including @slow"
	@echo "    make lint               ruff"
	@echo "    make fmt                ruff --fix"
	@echo ""
	@echo "  Cleanup"
	@echo "    make data-clean         Wipe data/, models/, reports/, mlruns/"
	@echo "    make nuke               docker compose down + volume prune"
	@echo ""
	@echo "  Diagnostics"
	@echo "    make doctor             Print versions of everything"
	@echo ""

# =============================================================================
# SETUP
# =============================================================================

setup: setup-uv setup-python sync env-setup ## Install uv, Python, deps, .env
	@echo ""
	@echo "Setup complete."
	@echo "  Run 'make verify'  to check the pipeline works offline."
	@echo "  Run 'make pipeline' to train models on the demo dataset."
	@echo "  Run 'make up'      to start the 8-service stack."

setup-uv:
	@if ! command -v uv >/dev/null 2>&1; then \
		echo "Installing uv..."; \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
		echo "uv installed to ~/.local/bin/uv — reload your shell if 'uv' is not found."; \
	else \
		echo "uv: $$(uv --version)"; \
	fi

setup-python:
	@$(UV) python install $(PY_VERSION)

sync:
	@$(UV) sync

lock:
	@$(UV) lock

upgrade:
	@$(UV) lock --upgrade
	@$(UV) sync

env-setup:
	@test -f .env || cp .env.example .env
	@if ! grep -q '^AIRFLOW_UID=' .env; then \
	    echo "AIRFLOW_UID=$$(id -u)" >> .env; \
	fi
	@echo "Wrote .env (edit it if you want non-default passwords)"
	@$(MAKE) --no-print-directory env-check

env-check:
	@echo "=== .env check ==="
	@for k in AIRFLOW_UID POSTGRES_USER POSTGRES_PASSWORD POSTGRES_DB \
	          AIRFLOW_ADMIN_USER AIRFLOW_ADMIN_PASSWORD GRAFANA_ADMIN_PASSWORD; do \
	    if grep -q "^$$k=" .env 2>/dev/null; then \
	        printf "  %-28s set\n" "$$k"; \
	    else \
	        printf "  %-28s MISSING\n" "$$k"; \
	    fi; \
	done

clean-env:
	rm -rf .venv uv.lock
	@$(UV) sync

# =============================================================================
# STACK
# =============================================================================

up:
	@$(COMPOSE) up -d
	@echo ""
	@echo "Airflow:    http://localhost:8080  (admin/admin)"
	@echo "MLflow:     http://localhost:5000"
	@echo "FastAPI:    http://localhost:8000/docs"
	@echo "Streamlit:  http://localhost:8501"
	@echo "Grafana:    http://localhost:3000  (admin/admin)"
	@echo "Prometheus: http://localhost:9090"
	@echo "Pushgateway http://localhost:9091"
	@echo ""
	@echo "Airflow takes ~2 minutes to finish DB migration on first boot."

rebuild:
	@$(COMPOSE) up -d --build
	@echo "Rebuilt + up. See URLs printed by 'make up'."

up-fresh:
	@$(COMPOSE) down
	@$(COMPOSE) up -d --build
	@echo "Fresh stack up."

down:
	@$(COMPOSE) down

logs:
	@$(COMPOSE) logs -f --tail=$(TAIL)

logs-api:
	@$(COMPOSE) logs -f --tail=$(TAIL) $(SVC)

ps:
	@$(COMPOSE) ps

stats:
	@docker stats --no-stream $$($(COMPOSE) ps -q)

restart:
	@$(COMPOSE) restart

recreate-api:
	@$(COMPOSE) up -d --build --force-recreate api
	@echo "API rebuilt. Give it 10s to warm up, then 'make api-health'."

recreate-dashboard:
	@$(COMPOSE) up -d --build --force-recreate dashboard

# =============================================================================
# SMOKE / HEALTH
# =============================================================================

smoke:
	@echo "=== containers ==="
	@$(COMPOSE) ps --format "table {{.Name}}\t{{.Status}}"
	@echo ""
	@echo "=== endpoints ==="
	@for row in \
	  "api|http://localhost:8000/health" \
	  "streamlit|http://localhost:8501/" \
	  "airflow|http://localhost:8080/health" \
	  "mlflow|http://localhost:5000/health" \
	  "grafana|http://localhost:3000/api/health" \
	  "prometheus|http://localhost:9090/-/healthy" \
	  "pushgateway|http://localhost:9091/-/healthy" \
	; do \
	  name=$$(echo "$$row" | cut -d'|' -f1); \
	  url=$$(echo "$$row" | cut -d'|' -f2); \
	  code=$$(curl -sS -o /dev/null -w "%{http_code}" "$$url" 2>/dev/null || echo "ERR"); \
	  printf "  %-12s %-45s %s\n" "$$name" "$$url" "$$code"; \
	done

smoke-v2:                            ## Smoke-test the v2 pipeline on one slice
	@$(UV_RUN) python scripts/smoke_test_v2.py

.PHONY: smoke-v2

smoke-service:                       ## Host-side smoke test of the API's Service layer
	@$(UV_RUN) python scripts/smoke_test_service.py

.PHONY: smoke-service

dashboard-health:
	@curl -sS -o /dev/null -w "streamlit HTTP %{http_code}\n" http://localhost:8501/ || \
	 echo "streamlit unreachable"

port-check:
	@echo "=== published ports ==="
	@for p in 8080 5000 8000 8501 3000 9090 9091; do \
	  if ss -tln 2>/dev/null | grep -q "$$p " || netstat -tln 2>/dev/null | grep -q "$$p "; then \
	    printf "  %-6s listening\n" "$$p"; \
	  else \
	    printf "  %-6s NOT listening\n" "$$p"; \
	  fi; \
	done

# =============================================================================
# PIPELINE
# =============================================================================

pipeline:
	@$(PY) scripts/run_pipeline.py --stage all
pipeline-load:
	@$(PY) scripts/run_pipeline.py --stage load
pipeline-preprocess:
	@$(PY) scripts/run_pipeline.py --stage preprocess
pipeline-features:
	@$(PY) scripts/run_pipeline.py --stage features
pipeline-train:
	@$(PY) scripts/run_pipeline.py --stage train
pipeline-route:
	@$(PY) scripts/run_pipeline.py --stage route
pipeline-evaluate:
	@$(PY) scripts/run_pipeline.py --stage evaluate
pipeline-promote:
	@$(PY) scripts/run_pipeline.py --stage promote
pipeline-tune:
	@$(UV_RUN) python -m pipelines.tune_v2

tune: pipeline-tune

pipeline-resume:                     ## Resume each DAG from its last failed task
	@echo "======================================================================"
	@echo "  Resume: continue from the last failed task in each DAG"
	@echo "  Skips already-successful tasks"
	@echo "======================================================================"
	@for dag in ingestion tuning training; do \
	  echo ""; \
	  echo ">>> RESUMING: $$dag"; \
	  $(COMPOSE) exec -T airflow bash /opt/airflow/scripts/resume_dag.sh $$dag $(PIPELINE_TIMEOUT_MINS) $(PIPELINE_POLL_INTERVAL) || exit 1; \
	done
	@$(MAKE) --no-print-directory _reload-api
	@$(MAKE) --no-print-directory _pipeline-report

pipeline-full:                       ## Ingestion -> tuning -> training -> API reload (closure/v2)
	@echo "======================================================================"
	@echo "  Full pipeline (closure engine): ingestion -> tuning -> training -> API reload"
	@echo "  ETA: ~1-1.5 hours"
	@echo "======================================================================"
	@$(MAKE) --no-print-directory engine-set ENGINE=$(or $(ENGINE),closure)
	@$(MAKE) --no-print-directory _pipeline-orchestrate \
		DAGS="ingestion tuning training"
	@$(MAKE) --no-print-directory _reload-api
	@$(MAKE) --no-print-directory _pipeline-report

pipeline-fast:                       ## Ingestion -> training -> API reload, no tuning (legacy/v1)
	@echo "======================================================================"
	@echo "  Fast pipeline (legacy engine): ingestion -> training -> API reload"
	@echo "  Skips the tuning step. ETA: ~15-25 min"
	@echo "======================================================================"
	@$(MAKE) --no-print-directory engine-set ENGINE=$(or $(ENGINE),legacy)
	@$(MAKE) --no-print-directory _pipeline-orchestrate \
		DAGS="ingestion training"
	@$(MAKE) --no-print-directory _reload-api
	@$(MAKE) --no-print-directory _pipeline-report

pipeline-tune-only:                  ## Run tuning only
	@$(MAKE) --no-print-directory _pipeline-orchestrate DAGS="tuning"

pipeline-train-only:                 ## Run training only
	@$(MAKE) --no-print-directory _pipeline-orchestrate DAGS="training"

# ---- internal helpers ------------------------------------------------------
_pipeline-orchestrate:
	@for dag in $(DAGS); do \
	  echo ""; \
	  echo ">>> DAG: $$dag  (unpause -> trigger -> poll)"; \
	  $(COMPOSE) exec -T airflow airflow dags unpause $$dag >/dev/null 2>&1 || true; \
	  $(COMPOSE) exec -T airflow bash /opt/airflow/scripts/wait_for_dag.sh $$dag $(PIPELINE_TIMEOUT_MINS) $(PIPELINE_POLL_INTERVAL) || exit 1; \
	done

_reload-api:
	@echo ""
	@echo ">>> Reloading API to pick up new models"
	@$(COMPOSE) build --no-cache api >/dev/null 2>&1
	@$(COMPOSE) up -d api >/dev/null
	@sleep 20
	@curl -sS http://localhost:8000/health | python3 -m json.tool 2>/dev/null || \
	 echo "WARN: /health not ready yet — try again in a few seconds"

_pipeline-report:
	@echo ""
	@echo "======================================================================"
	@echo "  Pipeline complete"
	@echo "======================================================================"
	@echo ""
	@echo "  UIs:"
	@echo "    Airflow:    http://localhost:8080"
	@echo "    MLflow:     http://localhost:5000"
	@echo "    Streamlit:  http://localhost:8501"
	@echo "    API docs:   http://localhost:8000/docs"
	@echo "    Prometheus: http://localhost:9090"
	@echo ""
	@echo "  Quick checks:"
	@echo "    make airflow-tasks DAG=training"
	@echo "    make api-health"
	@echo "    make api-predict"
	@echo ""

pipeline-offer:
	@$(PY) scripts/run_pipeline.py --stage offer

forecast:
	@$(PY) -m src.api.cli forecast --month 2026-10

offer offer-eval:
	@test -n "$(OFFER)" || (echo "Usage: make offer OFFER=neptune_2026_10"; exit 1)
	@$(PY) -m src.offer.cli --offer configs/offers/$(OFFER).yaml

# =============================================================================
# DEV
# =============================================================================

test:
	@$(UV_RUN) pytest
test-slow:
	@$(UV_RUN) pytest -m slow
lint:
	@$(UV_RUN) ruff check src pipelines scripts tests
fmt:
	@$(UV_RUN) ruff check --fix src pipelines scripts tests
typecheck:
	@$(UV_RUN) python -m mypy src pipelines || echo "mypy not installed"

# =============================================================================
# VERIFICATION
# =============================================================================

verify verify-offline:
	@$(PY) scripts/verify_offline.py

routing-evidence:
	@$(PY) scripts/build_routing_evidence.py

verify-api:
	@$(PY) scripts/verify_api.py

verify-smoke:
	@$(PY) -c "from src import config; \
config.schema(); config.pipeline(); config.models(); config.routing(); config.drift(); \
print('configs valid')"
	@$(PY) -c "import pandas as pd; \
[print(f, pd.read_parquet(f).shape) for f in \
 ['data/interim/listings.parquet', 'data/processed/features.parquet']]"

verify-config:
	@$(PY) -c "from src import config; \
config.schema(); config.pipeline(); config.models(); config.routing(); config.drift(); \
print('all configs valid')"

# =============================================================================
# AIRFLOW
# =============================================================================

airflow-dags:
	@$(COMPOSE) exec -T airflow airflow dags list

airflow-runs:
	@$(COMPOSE) exec -T airflow airflow dags list-runs -d $(DAG) | head -10

airflow-tasks:
	@$(COMPOSE) exec -T airflow bash -c '\
		run_id=$$(airflow dags list-runs -d $(DAG) -o plain 2>/dev/null \
			| tail -n +2 | head -1 | awk "{print \$$2}"); \
		if [ -z "$$run_id" ]; then \
			echo "No runs for $(DAG) yet."; exit 0; \
		fi; \
		echo ">>> $(DAG)  latest run_id: $$run_id"; \
		airflow tasks states-for-dag-run $(DAG) "$$run_id"'

airflow-states:
	@$(MAKE) --no-print-directory airflow-tasks DAG=inference_monitoring

airflow-task-log:
	@$(COMPOSE) exec -T airflow bash -c '\
		f=$$(ls -t /opt/airflow/logs/dag_id=$(DAG)/run_id=*/task_id=$(TASK)/attempt=*.log 2>/dev/null | head -1); \
		if [ -z "$$f" ]; then echo "no log found for $(DAG).$(TASK)"; exit 1; fi; \
		echo ">>> $$f"; tail -50 "$$f"'

airflow-clear:
	@$(COMPOSE) exec -T airflow bash -c '\
		run_id=$$(airflow dags list-runs -d $(DAG) -o plain 2>/dev/null \
			| tail -n +2 | head -1 | awk "{print \$$2}"); \
		if [ -z "$$run_id" ]; then \
			echo "No runs for $(DAG) to clear."; exit 0; \
		fi; \
		echo ">>> clearing $(DAG)  run_id: $$run_id"; \
		airflow tasks clear $(DAG) -y -R'

airflow-trigger-ingestion:
	@$(COMPOSE) exec -T airflow airflow dags trigger ingestion >/dev/null
	@echo "Triggered ingestion"

airflow-trigger-tuning:
	@$(COMPOSE) exec -T airflow airflow dags trigger tuning >/dev/null
	@echo "Triggered tuning"

airflow-trigger-training:
	@$(COMPOSE) exec -T airflow airflow dags trigger training >/dev/null
	@echo "Triggered training"

airflow-trigger-monitoring:
	@$(COMPOSE) exec -T airflow airflow dags trigger inference_monitoring >/dev/null
	@echo "Triggered inference_monitoring"

airflow-trigger-all: airflow-trigger-ingestion airflow-trigger-training airflow-trigger-monitoring
	@echo ""
	@echo "All three DAGs triggered. Check with: make airflow-runs DAG=<name>"

airflow-reload:
	@$(COMPOSE) exec -T airflow airflow dags reserialize
	@echo "DAGs reserialized."

airflow-pause:
	@$(COMPOSE) exec -T airflow airflow dags pause $(DAG)
	@echo "Paused $(DAG)."

airflow-unpause:
	@$(COMPOSE) exec -T airflow airflow dags unpause $(DAG)
	@echo "Unpaused $(DAG)."

airflow-unpause-all:
	@for dag in ingestion training inference_monitoring; do \
	  $(COMPOSE) exec -T airflow airflow dags unpause $$dag >/dev/null; \
	  echo "  unpaused $$dag"; \
	done

airflow-logs:
	@$(COMPOSE) logs -f --tail=$(TAIL) airflow

# =============================================================================
# MLFLOW
# =============================================================================

mlflow-models:
	@$(PY) -c "import mlflow; c=mlflow.tracking.MlflowClient(); \
[print(m.name, [v.version for v in m.latest_versions]) for m in c.search_registered_models()]"

mlflow-aliases:
	@$(PY) -c "import mlflow; c=mlflow.tracking.MlflowClient(); \
[print(m.name, {a: v.version for a, v in [(al, c.get_model_version_by_alias(m.name, al)) \
for al in ['production'] if c.get_model_version_by_alias(m.name, al)]}) \
for m in c.search_registered_models()]"

mlflow-runs:
	@$(PY) -c "import mlflow; \
c = mlflow.tracking.MlflowClient(); \
exps = c.search_experiments(); \
rows = []; \
[rows.extend(c.search_runs([e.experiment_id], order_by=['attributes.start_time DESC'], max_results=15)) for e in exps]; \
[print(f'{r.info.run_id[:8]}  {r.info.status:8s}  {r.data.tags.get(\"mlflow.runName\",\"-\"):32s}  {r.info.start_time}') for r in rows[:15]]"

mlflow-promote:
	@test -n "$(VERSION)" || (echo "Usage: make mlflow-promote VERSION=N"; exit 1)
	@$(PY) -c "import mlflow; \
c = mlflow.tracking.MlflowClient(); \
c.set_registered_model_alias('skytek_pricing', 'production', '$(VERSION)'); \
print('promoted v$(VERSION) to production')"

mlflow-ui:
	@echo "http://localhost:5000"

# =============================================================================
# API
# =============================================================================

api-health:
	@curl -sS http://localhost:8000/health | python3 -m json.tool || \
	 echo "API not reachable. Is the stack up? Try 'make up'."

api-predict:
	@curl -sS -X POST http://localhost:8000/predict \
		-H 'Content-Type: application/json' \
		-d '{"generation":11,"storage_gb":128,"grade":"Grade B","customer_type":"B2B","month":"2026-10-01"}' \
	| python3 -m json.tool

api-forecast:
	@curl -sS -X POST http://localhost:8000/forecast \
		-H 'Content-Type: application/json' \
		-d '{"month":"2026-10-01"}' | python3 -m json.tool || \
	 echo "The /forecast endpoint is not implemented in this build; use 'make forecast'."

api-info:
	@curl -sS http://localhost:8000/model-info | python3 -m json.tool

api-metrics:
	@curl -sS http://localhost:8000/metrics | head -40

dashboard-open:
	@echo "http://localhost:8501"

# =============================================================================
# MONITORING UIs
# =============================================================================

prometheus-targets:
	@curl -sS http://localhost:9090/api/v1/targets \
	| python3 -c "import sys,json; d=json.load(sys.stdin); \
[print(f\"{t['labels'].get('job','?'):12s}  {t['health']:6s}  {t['scrapeUrl']}\") for t in d['data']['activeTargets']]"

pushgateway-metrics:
	@curl -sS http://localhost:9091/metrics | grep -v "^#" | head -40

grafana-open:
	@echo "http://localhost:3000  (admin/admin)"

# =============================================================================
# DRIFT
# =============================================================================

drift-demo:
	INJECT_DRIFT=true DRIFT_SCENARIO=$(SCENARIO) PUSHGATEWAY_URL=http://localhost:9091 $(PY) scripts/drift_demo.py

drift-disable:
	INJECT_DRIFT=false $(PY) scripts/drift_demo.py --disable

drift-status:
	@test -f data/windows/current.parquet && \
		$(PY) -c "import pandas as pd; \
df = pd.read_parquet('data/windows/current.parquet'); \
print(f'current window: {len(df)} rows'); \
print(df.describe(include=\"all\").T.head(10))" || \
		echo "No current window. Run 'make drift-demo' first."

drift-clear:
	@$(MAKE) --no-print-directory airflow-clear DAG=inference_monitoring

drift-fire:
	@echo ">>> injecting drift"
	@$(MAKE) --no-print-directory drift-demo SCENARIO=$(SCENARIO)
	@echo ">>> clearing previous monitoring run"
	@$(MAKE) --no-print-directory drift-clear || true
	@sleep 5
	@echo ">>> triggering inference_monitoring"
	@$(MAKE) --no-print-directory airflow-trigger-monitoring
	@echo ""
	@echo "Wait ~60s then:  make airflow-states"

# =============================================================================
# DATABASE
# =============================================================================

db-shell:
	@$(COMPOSE) exec postgres psql -U $${POSTGRES_USER:-mlops} -d $${POSTGRES_DB:-mlops}

db-tables:
	@$(COMPOSE) exec -T postgres psql -U $${POSTGRES_USER:-mlops} -d $${POSTGRES_DB:-mlops} -c '\dt' | head -40

# =============================================================================
# CLEANUP
# =============================================================================

data-clean clean:
	rm -rf data/raw/* data/interim/* data/processed/* data/processed/v2/* data/windows/*
	rm -rf models/store/* models/store_v2/* reports/* mlruns 2>/dev/null || true
	rm -f data/routing_table.json data/promotion_state.json
	rm -f models/routing_table.json models/conformal_q.json models/promotion_state.json
	@echo "cleaned (v1 + v2 artifacts)"


data-reset:
	rm -rf data models mlruns
	mkdir -p data/{raw,interim,processed,processed/v2,windows} models/{store,store_v2} reports
	touch data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep \
	      data/processed/v2/.gitkeep data/windows/.gitkeep \
	      models/.gitkeep models/store/.gitkeep models/store_v2/.gitkeep \
	      reports/.gitkeep
	@echo "reset directory structure (v1 + v2)"


reports-clean:
	rm -rf reports/*

mlruns-clean:
	rm -rf mlruns

nuke: down
	@docker volume prune -f

docker-prune:
	@docker system prune -f

# =============================================================================
# DOCTOR
# =============================================================================

doctor:
	@echo "=== host ==="
	@echo "os:        $$(uname -srm)"
	@echo "shell:     $$SHELL"
	@echo "uv:        $$(command -v uv >/dev/null && uv --version || echo 'NOT INSTALLED')"
	@echo "docker:    $$(command -v docker >/dev/null && docker --version || echo 'NOT INSTALLED')"
	@echo "compose:   $$(docker compose version 2>/dev/null || echo 'NOT AVAILABLE')"
	@echo ""
	@echo "=== project ==="
	@echo "pyproject: $$(test -f pyproject.toml && echo present || echo MISSING)"
	@echo "uv.lock:   $$(test -f uv.lock && echo present || echo 'MISSING — run make lock')"
	@echo ".env:      $$(test -f .env && echo present || echo 'MISSING — run make env-setup')"
	@echo ".venv:     $$(test -d .venv && echo present || echo 'MISSING — run make sync')"
	@echo ""
	@echo "=== python (via uv) ==="
	@$(UV) run python --version 2>/dev/null || echo "No project venv — run make sync"
	@$(UV) run python -c "import pandas, sklearn; print('pandas', pandas.__version__, '| sklearn', sklearn.__version__)" 2>/dev/null || true
	@$(UV) run python -c "import mlflow; print('mlflow', mlflow.__version__)" 2>/dev/null || true
	@$(UV) run python -c "import xgboost; print('xgboost', xgboost.__version__)" 2>/dev/null || echo "xgboost: not installed"
	@$(UV) run python -c "import lightgbm; print('lightgbm', lightgbm.__version__)" 2>/dev/null || echo "lightgbm: not installed"
	@$(UV) run python -c "import catboost; print('catboost', catboost.__version__)" 2>/dev/null || echo "catboost: not installed"
	@$(UV) run python -c "import streamlit; print('streamlit', streamlit.__version__)" 2>/dev/null || echo "streamlit: not installed"
	@$(UV) run python -c "import evidently; print('evidently', evidently.__version__)" 2>/dev/null || echo "evidently: not installed"