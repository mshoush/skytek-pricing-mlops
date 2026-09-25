import numpy as np
import pandas as pd

from src.conformal.weighted import compute_q_hat


def test_q_hat_positive_and_reasonable():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "sale_date": pd.date_range("2026-01-01", periods=n, freq="D"),
        "generation": [11] * n,
        "grade": ["Grade B"] * n,
        "storage_gb": [128] * n,
        "customer_type": ["B2B"] * n,
        "abs_resid": np.abs(rng.normal(0, 20, n)),
    })
    q = compute_q_hat(df, coverage=0.80, half_life_months=2.0)
    assert len(q) == 1
    val = list(q.values())[0]
    assert 10 < val < 80, val