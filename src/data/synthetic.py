"""Synthetic Skytek Edge dataset generator.

Mirrors the schema of the real `dataset2026.parquet`: one row per sale with
product_name, sale_date, release_date, grade, storage_gb, customer_type,
launch_price, sale_country, color, total_price. Prices are generated in
log-space with generation-, grade-, storage-, age-, and channel-dependent
effects plus mild seasonality.
"""
from __future__ import annotations
from datetime import date
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

GENERATIONS = {
    8:  {"release": date(2020, 9, 6),  "base": 320.0, "decay": 0.010},
    10: {"release": date(2022, 9, 10), "base": 480.0, "decay": 0.012},
    11: {"release": date(2023, 9, 2),  "base": 620.0, "decay": 0.014},
}
GRADES = {"Grade A": 1.10, "Grade B": 1.00, "Grade C": 0.82}
STORAGE = {128: 1.00, 256: 1.20, 512: 1.55}
CHANNEL = {"B2B": 0.96, "B2C": 1.04}
VOLUME_PER_GEN = {8: 1400, 10: 1600, 11: 800}

# Categorical attributes — mirrors the real dataset's schema so downstream
# consumers (build_forecast_rows, feature contract) find what they expect.
COUNTRIES = ["DE", "FR", "NL", "PL", "ES"]
COLORS    = ["Silver", "Black", "White", "Blue"]


def generate(n_months: int = 32, start: str = "2024-01-01", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start)
    months = pd.date_range(start, periods=n_months, freq="MS")
    rows = []
    for gen, spec in GENERATIONS.items():
        n = VOLUME_PER_GEN[gen]
        # Sample a month for each sale with mild growth in later months
        weights = np.linspace(0.7, 1.3, len(months))
        weights /= weights.sum()
        sale_months = rng.choice(months, size=n, p=weights)
        for sm_np in sale_months:
            sm = pd.Timestamp(sm_np)
            grade = rng.choice(list(GRADES), p=[0.25, 0.5, 0.25])
            storage = rng.choice(list(STORAGE), p=[0.5, 0.35, 0.15])
            channel = rng.choice(list(CHANNEL), p=[0.6, 0.4])
            release = pd.Timestamp(spec["release"])
            age_days = max((sm - release).days, 30)
            base = spec["base"] * GRADES[grade] * STORAGE[storage] * CHANNEL[channel]
            # depreciation, some noise, month-of-year seasonality
            price = base * np.exp(-spec["decay"] * age_days / 30.0)
            season = 1.0 + 0.05 * np.sin(2 * np.pi * sm.month / 12.0)
            noise = np.exp(rng.normal(0, 0.08))
            price = max(price * season * noise, 20.0)
            rows.append({
                "product_name": f"Skytek Edge Gen{gen} {int(storage)}GB",
                "sale_date": sm + pd.Timedelta(days=int(rng.integers(0, 28))),
                "release_date": release,
                "generation": gen,
                "grade": grade,
                "storage_gb": int(storage),
                "customer_type": channel,
                "launch_price": float(spec["base"]),
                "sale_country": str(rng.choice(COUNTRIES)),
                "color":        str(rng.choice(COLORS)),
                "total_price": float(round(price, 2)),
            })
    df = pd.DataFrame(rows).sort_values("sale_date").reset_index(drop=True)
    return df


def write_baseline(path: str = "data/raw/dataset2026.parquet", **kwargs) -> str:
    df = generate(**kwargs)
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False)
    return path


if __name__ == "__main__":
    p = write_baseline()
    print(f"Wrote {p}")