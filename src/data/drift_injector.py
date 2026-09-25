"""Inject synthetic drift into a current window."""
from __future__ import annotations
import numpy as np
import pandas as pd


def inject(df: pd.DataFrame, scenario: str, rng: np.random.Generator | None = None) -> pd.DataFrame:
    rng = rng or np.random.default_rng(0)
    out = df.copy()
    if scenario == "covariate_shift":
        # Competitor prices rise: total_price drifts up ~25% on the current window
        out["total_price"] = out["total_price"] * 1.25
    elif scenario == "concept_drift":
        # Feature-target relationship changes: age effect reverses
        out["total_price"] = out["total_price"] * (1.0 + 0.15 * np.tanh(out.get("age_at_sale_days", 0) / 365.0))
    elif scenario == "quality_degradation":
        # Null rates spike on condition columns
        for col in ("grade", "storage_gb"):
            if col in out.columns:
                mask = rng.random(len(out)) < 0.30
                out.loc[mask, col] = np.nan
    else:
        raise ValueError(f"unknown scenario: {scenario}")
    return out