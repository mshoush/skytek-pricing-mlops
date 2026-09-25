"""FastAPI application for the Skytek Edge pricing service.

Endpoints (all under the app's root, as consumed by `tests/test_api.py`
and the Makefile targets `api-health`, `api-predict`, `api-info`,
`api-metrics`, `api-forecast`):

    GET  /health      liveness + loaded model / route / q_hat counts
    POST /predict     point estimate + conformal interval for one segment
    GET  /model-info  routing-table size, model count, q_hat coverage
    GET  /metrics     Prometheus exposition (text format)
    POST /forecast    price sheet across generations/grades for one month

Both `uvicorn src.api.main:app` and `from src.api.main import app` work
because the module-level `app` is created via `create_app()`.
"""
from __future__ import annotations

from datetime import date

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from src import config
from src.api.schemas import ModelInfo, PredictRequest, PredictResponse
from src.api.service import get_service

# ---------------------------------------------------------------------------
# Request models local to this module
# ---------------------------------------------------------------------------

class ForecastRequest(BaseModel):
    month: date


# ---------------------------------------------------------------------------
# Shared translate: Service.Prediction → PredictResponse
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


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(title="Skytek Pricing API", version="1.0")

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
            from src import storage
            state_path = storage.path("promotion_state.json")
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
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        return _to_response(req)

    @app.get("/model-info")
    def model_info() -> dict:
        return get_service().model_info()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        info = get_service().model_info()
        lines = [
            "# HELP skytek_models_loaded Number of (population, channel, family) models loaded.",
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

    @app.post("/predict/batch", response_model=list[PredictResponse])
    def predict_batch(reqs: list[PredictRequest]) -> list[PredictResponse]:
        """Batch variant of /predict — one HTTP round-trip for many rows."""
        return [_to_response(r) for r in reqs]

    @app.post("/forecast", response_model=list[PredictResponse])
    def forecast(req: ForecastRequest) -> list[PredictResponse]:
        fc = config.pipeline()["forecast"]
        generations = fc["generations"]
        grades = fc["grades"]
        out: list[PredictResponse] = []
        for gen in generations:
            for grade in grades:
                for storage in (128, 256):
                    for channel in ("B2B", "B2C"):
                        out.append(_to_response(PredictRequest(
                            generation=gen,
                            storage_gb=storage,
                            grade=grade,
                            customer_type=channel,
                            month=req.month,
                        )))
        return out

    return app


# Module-level instance — the test suite and the compose service both
# expect `src.api.main:app` to exist as an attribute.
app = create_app()