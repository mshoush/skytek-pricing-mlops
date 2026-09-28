"""FastAPI application for the Skytek Edge pricing service.

    GET  /health               liveness + loaded model + promotion state
    POST /predict              point estimate + conformal interval for one row
    POST /predict/batch        batch variant of /predict
    GET  /model-info           routing-table size, model count, q_hat coverage
    GET  /metrics              Prometheus exposition
    POST /forecast             full price sheet (Task 1)
    POST /offer                four-way valuation + recommendation (Task 2)
    GET  /tuning-status        checkpoint progress of the tuning sweep
    GET  /tuning-leaderboard   MLflow leaderboard of tuning studies
"""
from __future__ import annotations

import os
from datetime import date

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from src.api.schemas import ModelInfo, PredictRequest, PredictResponse
from src.api.service import get_service
from src.forecast.forecast_table import build as build_forecast
from src.forecast.forecast_table import summary as forecast_summary


# ---------------------------------------------------------------------------
# Request models (safe to define at module level)
# ---------------------------------------------------------------------------
class ForecastRequest(BaseModel):
    month: date


class OfferGrade(BaseModel):
    grade: str
    qty: int


class OfferRequest(BaseModel):
    generation:      int
    storage_gb:      int
    customer_type:   str
    month:           date
    grades:          list[OfferGrade]
    offer_total_eur: float
    cost_total_eur:  float
    monthly_decay:   float = 0.012


# ---------------------------------------------------------------------------
# Service → response translation
# ---------------------------------------------------------------------------
def _to_response(req: PredictRequest) -> PredictResponse:
    svc = get_service()
    p = svc.predict(
        generation=req.generation,
        storage_gb=req.storage_gb,
        grade=req.grade,
        customer_type=req.customer_type,
        month=req.month,
    )
    return PredictResponse(
        price=p.price,
        lo=p.lo,
        hi=p.hi,
        month=req.month,
        model=ModelInfo(
            population=p.model_population,
            channel=p.model_channel,
            family=p.model_family,
            mae=p.mae,
        ),
        flagged_for_review=p.flagged,
        recent_actual=p.recent_actual,
    )


def _plain(v):
    """Recursively convert numpy / pandas scalars to plain Python for JSON."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    app = FastAPI(title="Skytek Pricing API", version="1.0")

    # ---- health ----------------------------------------------------------
    @app.get("/health")
    def health():
        import json

        svc = get_service()
        models = getattr(svc, "models", {}) or {}

        version = None
        alias = None
        mae = None
        promoted_at = None
        try:
            from src import paths
            state_path = paths.promotion_state()
            if state_path.exists():
                state = json.loads(state_path.read_text())
                version = state.get("version")
                alias = state.get("alias", "production")
                mae = state.get("mae")
                promoted_at = state.get("promoted_at")
        except Exception:
            pass

        return {
            "status": "ok",
            "model_loaded": len(models) > 0,
            "model_name": "skytek_pricing",
            "model_version": version,
            "alias": alias,
            "mae": mae,
            "promoted_at": promoted_at,
            "n_models": len(models),
            "n_routes": len(svc.routing),
            "n_q_hat": len(svc.q_hat),
            "n_legacy_bundles": len(getattr(svc, "legacy_bundles", [])),
        }

    # ---- predict ---------------------------------------------------------
    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        return _to_response(req)

    @app.post("/predict/batch", response_model=list[PredictResponse])
    def predict_batch(reqs: list[PredictRequest]) -> list[PredictResponse]:
        """Batch variant of /predict — one HTTP round-trip for many rows."""
        return [_to_response(r) for r in reqs]

    # ---- model info ------------------------------------------------------
    @app.get("/model-info")
    def model_info() -> dict:
        return get_service().model_info()

    # ---- metrics ---------------------------------------------------------
    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        info = get_service().model_info()
        lines = [
            "# HELP skytek_models_loaded Number of models loaded.",
            "# TYPE skytek_models_loaded gauge",
            f"skytek_models_loaded {info['n_models']}",
            "# HELP skytek_routes Number of routing-table entries.",
            "# TYPE skytek_routes gauge",
            f"skytek_routes {info['n_routes']}",
            "# HELP skytek_q_hat_segments Number of conformal q_hat segments.",
            "# TYPE skytek_q_hat_segments gauge",
            f"skytek_q_hat_segments {info['n_q_hat']}",
        ]
        return "\n".join(lines) + "\n"

    # ---- forecast (Task 1) ----------------------------------------------
    @app.post("/forecast")
    def forecast(req: ForecastRequest) -> dict:
        """Full October price sheet: point + conformal interval +
        recent cross-check + status. Wraps src.forecast.forecast_table."""
        df = build_forecast(req.month)
        records = [_plain(r) for r in df.to_dict(orient="records")]
        return {
            "month":   str(req.month),
            "summary": forecast_summary(df),
            "rows":    records,
        }

    # ---- offer (Task 2) --------------------------------------------------
    @app.post("/offer")
    def offer(req: OfferRequest) -> dict:
        """Four-way valuation + recommendation engine for a bulk offer."""
        from src.offer.recommender import generate_recommendation

        svc = get_service()
        if svc.reference_frame is None:
            raise RuntimeError("Service has no reference frame")

        per_grade_rows = []
        for g in req.grades:
            p = svc.predict(
                generation=req.generation,
                storage_gb=req.storage_gb,
                grade=g.grade,
                customer_type=req.customer_type,
                month=req.month,
            )
            per_grade_rows.append({
                "grade":             g.grade,
                "qty":               int(g.qty),
                "model_point_eur":   float(p.price),
                "recent_median_eur": float(p.recent_actual) if p.recent_actual else None,
                "status":            "Review — diverges from recent actuals" if p.flagged else "OK",
                "lower_eur":         float(p.lo),
                "upper_eur":         float(p.hi),
            })
        per_grade = pd.DataFrame(per_grade_rows)

        conformal_lo = float((per_grade["lower_eur"] * per_grade["qty"]).sum())
        conformal_hi = float((per_grade["upper_eur"] * per_grade["qty"]).sum())

        rec = generate_recommendation(
            offer_eur=req.offer_total_eur,
            per_grade=per_grade,
            cost_total_eur=req.cost_total_eur,
            conformal_lo_eur=conformal_lo,
            conformal_hi_eur=conformal_hi,
        )
        return _plain(rec)

    # ---- tuning status ---------------------------------------------------
    @app.get("/tuning-status")
    def tuning_status() -> dict:
        """Read the tune_v2 checkpoint file and summarise coverage."""
        import json
        from pathlib import Path
        fp = Path("data/processed/v2/tuned_params.json")
        if not fp.exists():
            return {"status": "not_run", "combos": 0, "ridges": 0, "catboosts": 0}
        try:
            state = json.loads(fp.read_text())
        except Exception as e:
            return {"status": "unreadable", "error": str(e)}
        return {
            "status":    "ready",
            "combos":    len(state),
            "ridges":    sum(1 for v in state.values() if v.get("ridge")),
            "catboosts": sum(1 for v in state.values() if v.get("catboost")),
            "paths":     list(state.keys()),
        }

    # ---- tuning leaderboard ---------------------------------------------
    @app.get("/tuning-leaderboard")
    def tuning_leaderboard() -> dict:
        """Query MLflow for the tuning experiment and return a sorted leaderboard."""
        import json
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
        except Exception as e:
            return {"status": "mlflow_missing", "error": str(e), "rows": []}

        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        try:
            mlflow.set_tracking_uri(tracking_uri)
            client = MlflowClient()
        except Exception as e:
            return {"status": "mlflow_unreachable", "error": str(e), "rows": []}

        eid = None
        try:
            for e in client.search_experiments():
                if e.name == "skytek_pricing_tuning":
                    eid = e.experiment_id
                    break
        except Exception as e:
            return {"status": "search_failed", "error": str(e), "rows": []}

        if eid is None:
            return {"status": "no_experiment", "rows": []}

        try:
            all_runs = client.search_runs([eid])
        except Exception as e:
            return {"status": "search_failed", "error": str(e), "rows": []}

                # to reflect the *current* state of the tuning sweep.
        parents_all = [
            r for r in all_runs
            if not r.data.tags.get("mlflow.parentRunId")
        ]
        parents_all.sort(key=lambda r: r.info.start_time or 0, reverse=True)

        seen_names: set[str] = set()
        parents: list = []
        for r in parents_all:
            name = r.data.tags.get("mlflow.runName", "?")
            if name in seen_names:
                continue
            seen_names.add(name)
            parents.append(r)

        rows = []
        for r in parents:
            name = r.data.tags.get("mlflow.runName", "?")
            best_value = r.data.metrics.get("best_value")
            params = {}
            try:
                local = client.download_artifacts(r.info.run_id, "best_params.json")
                with open(local) as f:
                    params = json.load(f)
            except Exception:
                pass
            body = name[5:] if name.startswith("tune_") else name
            body, _, family = body.rpartition("_")
            channel, population = "?", body
            for ch in ("Combined", "B2B", "B2C"):
                suffix = f"_{ch}"
                if body.endswith(suffix):
                    population = body[: -len(suffix)]
                    channel = ch
                    break
            rows.append({
                "run_name":    name,
                "population":  population,
                "channel":     channel,
                "family":      family,
                "best_value":  best_value,
                "best_params": params,
                "run_id":      r.info.run_id,
                "start_time":  r.info.start_time,
            })
        rows.sort(key=lambda x: x["best_value"] if x["best_value"] is not None else float("inf"))
        return {"status": "ok", "rows": rows, "n_runs": len(rows)}

    return app


# Module-level instance — uvicorn and tests import `src.api.main:app`.
app = create_app()