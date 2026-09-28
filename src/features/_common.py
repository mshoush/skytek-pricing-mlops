"""Shared helpers for the feature modules."""
from __future__ import annotations

import pandas as pd


def is_missing(v) -> bool:
    """Return True for None, np.nan, pd.NA, and NaT."""
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False