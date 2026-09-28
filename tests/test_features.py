"""Feature engineering — no-leakage and shape checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build import build


def _sample_df() -> pd.DataFrame:
    """Small v2-shaped frame covering a full month of sales for one segment."""
    n = 60
    sale_dates = pd.date_range("2026-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "product_name":  ["Skytek Edge Gen11 128GB"] * n,
        "sale_date":     sale_dates,
        "sale_month":    sale_dates.to_period("M").to_timestamp(),
        "release_date":  pd.Timestamp("2023-09-02"),
        "launch_price":  [1200.0] * n,
        "generation":    [11] * n,
        "appearance":    ["Grade B"] * n,
        "grade_ord":     [1] * n,
        "storage_gb":    [128] * n,
        "customer_type": ["B2B"] * n,
        "sale_country":  ["FRA"] * n,
        "color":         ["Black"] * n,
        "total_price":   [400.0 + i for i in range(n)],
    })


def test_build_produces_v2_features():
    """build() emits every v2 feature and no NaN in the seg_* level columns."""
    from src.features.spec import FULL_FEATURES, SEGMENT_FEATURES

    out = build(_sample_df(), horizon_months=2)

    # Every v2 feature is present
    missing = [c for c in FULL_FEATURES if c not in out.columns]
    assert not missing, f"missing v2 features: {missing}"

    # log_price is log1p, not log
    expected = np.log1p(out["total_price"].iloc[0])
    assert np.isclose(out["log_price"].iloc[0], expected), (
        "log_price is not log1p — the log/log1p pipeline is misaligned"
    )

    # No NaN in the level features (fill_level_features must have run)
    na = out[["seg_prev_month_median",
              "seg_roll_3m_median",
              "seg_roll_6m_median"]].isna().sum()
    assert na.sum() == 0, f"NaN remains in seg_* after build:\n{na}"

    # All 5 segment features present
    seg_missing = [c for c in SEGMENT_FEATURES if c not in out.columns]
    assert not seg_missing, f"missing segment features: {seg_missing}"


def test_build_no_leakage():
    """A row dated M must not see data later than M − horizon.

    We can verify this by constructing two frames: one as-is, and one where
    the *later* rows' total_price is perturbed by a huge amount. Because
    horizon=2, the earliest rows' seg_* values should be identical between
    the two frames — the perturbation sits in data the early rows must not see.
    """
    df = _sample_df()

    # Only useful if there is more than one month of data
    df["sale_month"] = df["sale_date"].dt.to_period("M").dt.to_timestamp()
    if df["sale_month"].nunique() < 3:
        # Make 3 months of data
        n = 180
        sale_dates = pd.date_range("2026-01-01", periods=n, freq="D")
        df = pd.DataFrame({
            "product_name":  ["Skytek Edge Gen11 128GB"] * n,
            "sale_date":     sale_dates,
            "sale_month":    sale_dates.to_period("M").to_timestamp(),
            "release_date":  pd.Timestamp("2023-09-02"),
            "launch_price":  [1200.0] * n,
            "generation":    [11] * n,
            "appearance":    ["Grade B"] * n,
            "grade_ord":     [1] * n,
            "storage_gb":    [128] * n,
            "customer_type": ["B2B"] * n,
            "sale_country":  ["FRA"] * n,
            "color":         ["Black"] * n,
            "total_price":   [400.0 + i * 0.5 for i in range(n)],
        })

    out_a = build(df.copy(), horizon_months=2)

    # Perturb the *last* month's prices
    df_b = df.copy()
    last_month = df_b["sale_month"].max()
    df_b.loc[df_b["sale_month"] == last_month, "total_price"] *= 100
    out_b = build(df_b, horizon_months=2)

    # Rows from the first month should see identical seg_* values in both runs
    first_month = df["sale_month"].min()
    a = out_a[out_a["sale_month"] == first_month]["seg_prev_month_median"]
    b = out_b[out_b["sale_month"] == first_month]["seg_prev_month_median"]
    pd.testing.assert_series_equal(a.reset_index(drop=True),
                                   b.reset_index(drop=True),
                                   check_names=False)
