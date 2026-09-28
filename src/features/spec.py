"""Canonical v2 feature spec — single source of truth.

Mirrors `skytek_pricing.py` section 8 exactly. Every layer (training,
tuning, serving) imports from here; nothing redefines these lists.

The 19 features are split three ways:

    STATIC_FEATURES      (5) — per-row device + time identity
    CATEGORICAL_FEATURES (9) — raw + interaction categoricals
    SEGMENT_FEATURES     (5) — point-in-time segment dynamics

`NUMERICAL_FEATURES` is the union of STATIC + SEGMENT (the columns a
linear model consumes as raw floats). `FULL_FEATURES` is what CatBoost
sees — numerics + categoricals together.
"""
from __future__ import annotations

# --- the 19 features, grouped as in the notebook -------------------------

STATIC_FEATURES = [
    "age_months",
    "log_launch_price",
    "grade_ord",
    "storage_gb",
    "ym_idx",
]

CATEGORICAL_FEATURES = [
    "generation",
    "customer_type",
    "gen_grade",
    "channel_grade",
    "gen_storage",
    "gen_customer",
    "storage_appearance",
    "sale_country",
    "color",
]

SEGMENT_FEATURES = [
    "seg_prev_month_median",
    "seg_roll_3m_median",
    "seg_roll_6m_median",
    "seg_momentum_3m",
    "seg_slope_6m",
]

# --- derived lists -------------------------------------------------------

NUMERICAL_FEATURES = STATIC_FEATURES + SEGMENT_FEATURES
FULL_FEATURES      = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
FULL_CATS          = list(CATEGORICAL_FEATURES)

# --- helpers -------------------------------------------------------------

GRADE_ORDER = {"Grade A": 0, "Grade B": 1, "Grade C": 2}

# v1 columns that must never appear in a v2 feature set.
V1_FORBIDDEN = {
    "months_on_market",
    "age_at_sale_days",
    "month_sin", "month_cos", "quarter",
    "recent_price_30d", "recent_volume_30d",
}


def assert_v2(features: list[str]) -> None:
    """Raise if any v1-era column leaked into a v2 feature list."""
    stray = V1_FORBIDDEN & set(features)
    if stray:
        raise ValueError(
            f"v1 features present in v2 feature list: {sorted(stray)}. "
            f"Import from src.features.spec instead of config.schema()."
        )


def expected_columns() -> list[str]:
    """Full feature list in canonical order (numerics then categoricals)."""
    return list(FULL_FEATURES)

# --- segment join keys ----------------------------------------------------
# The four columns that uniquely identify a segment for the `seg_*`
# aggregation in `add_segment_dynamics` and `latest_segment_stats`.
SEG_KEYS = [
    "generation",
    "storage_gb",
    "grade_ord",
    "customer_type",
]
