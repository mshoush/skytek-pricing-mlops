"""Weighted split-conformal prediction intervals with recency weighting.

For a target coverage 1 - alpha, we take the calibration residuals on the
last `calibration_months` of data and compute a weighted quantile of the
absolute residuals with exponential recency weights (half-life
`half_life_months`).  The resulting q_hat is stored per segment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import storage


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / np.sum(w)
    idx = np.searchsorted(cw, q)
    idx = min(idx, len(v) - 1)
    return float(v[idx])


def compute_q_hat(
    residuals: pd.DataFrame,
    coverage: float,
    half_life_months: float,
) -> dict[str, float]:
    """
    residuals: DataFrame with columns
        [sale_date, generation, grade, storage_gb, customer_type, abs_resid]
    Returns: dict mapping segment_key -> q_hat
    """
    alpha = 1.0 - coverage
    target_q = 1.0 - alpha
    q_by_seg: dict[str, float] = {}

    group_cols = ["generation", "grade", "storage_gb", "customer_type"]
    for key_vals, group in residuals.groupby(group_cols, dropna=False):
        g, gr, s, c = key_vals
        age_days = (group["sale_date"].max() - group["sale_date"]).dt.days.clip(lower=0).to_numpy()
        half_life_days = half_life_months * 30.44
        w = 0.5 ** (age_days / half_life_days)
        v = group["abs_resid"].to_numpy()
        if len(v) < 3:
            continue
        q = _weighted_quantile(v, w, target_q)
        q_by_seg[f"{int(g)}|{gr}|{int(s)}|{c}"] = q
    return q_by_seg


def save(q_by_seg: dict[str, float]) -> Path:
    p = storage.path("conformal_q.json")
    with open(p, "w") as f:
        json.dump(q_by_seg, f, indent=2)
    return p


def load() -> dict[str, float]:
    p = storage.path("conformal_q.json")
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def lookup(q_by_seg: dict[str, float], generation: int, grade: str, storage_gb: int, customer_type: str) -> float:
    key = f"{int(generation)}|{grade}|{int(storage_gb)}|{customer_type}"
    if key in q_by_seg:
        return q_by_seg[key]
    # pooled fallback
    matching = [v for k, v in q_by_seg.items() if k.endswith(customer_type)]
    if matching:
        return float(np.median(matching))
    all_q = list(q_by_seg.values())
    return float(np.median(all_q)) if all_q else 0.15