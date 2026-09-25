from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    generation: int = Field(..., ge=1, le=99)
    storage_gb: int
    grade: str
    customer_type: str
    month: date


class ModelInfo(BaseModel):
    population: str
    channel: str
    family: str
    mae: float | None = None


class PredictResponse(BaseModel):
    price: float
    lo: float
    hi: float
    currency: str = "EUR"
    month: date
    model: ModelInfo
    flagged_for_review: bool
    recent_actual: float | None = None


class OfferLine(BaseModel):
    grade: str
    qty: int


class OfferRequest(BaseModel):
    customer: str
    generation: int
    storage_gb: int
    customer_type: str
    delivery_month: date
    offered_total_eur: float
    lines: list[OfferLine]


class OfferLineResult(BaseModel):
    grade: str
    qty: int
    pred_price: float
    pred_lo: float
    pred_hi: float
    recent_actual: float | None
    flagged: bool
    fair_value_eur: float
    reference_value_eur: float


class OfferResponse(BaseModel):
    offer_eur: float
    point_estimate_eur: float
    review_adjusted_eur: float
    delta_eur: float
    verdict: str
    counter_low: int
    counter_high: int
    walk_away_below: int
    lines: list[OfferLineResult]
    flagged_lines: list[str]