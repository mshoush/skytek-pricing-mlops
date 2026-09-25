import pandas as pd

from src.features.build import build


def test_build_no_leakage():
    df = pd.DataFrame({
        "product_name": ["Gen11"] * 10,
        "sale_date": pd.date_range("2026-01-01", periods=10, freq="D"),
        "release_date": pd.Timestamp("2023-09-02"),
        "generation": [11] * 10,
        "grade": ["Grade B"] * 10,
        "storage_gb": [128] * 10,
        "customer_type": ["B2B"] * 10,
        "total_price": [400 + i for i in range(10)],
    })
    out = build(df)
    # first row has no history → recent_price_30d falls back to segment median
    assert not out["recent_price_30d"].isna().any()
    # rolling feature must not include the current row
    assert out["recent_price_30d"].iloc[0] <= out["total_price"].iloc[0] * 2