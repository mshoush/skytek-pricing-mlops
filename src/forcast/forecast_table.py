"""Task 1 orchestration — route → predict → conformal → cross-check → status.

Mirrors the notebook's §11 pipeline exactly:

    forecast_rows = build_forecast_rows(features, target_month)
    for each (gen, grade, customer) cell:
        model  = routing_table[cell]
        price  = model.predict(row)         # via Service
        lo,hi  = conformal_interval(cell, price)
        recent = median over trailing 30d in the reference frame
        delta  = (price - recent) / recent * 100
        status = "OK" | "Thin recent data" | "Review — diverges..."
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, storage
from src.api.service import get_service
from src.forecast.build_rows import build_forecast_rows

RECENT_MIN_N         = 20
REVIEW_ABS_DELTA_PCT = 15.0
RECENT_WINDOW_DAYS   = 30


def _recent_stats(reference_frame: pd.DataFrame) -> pd.DataFrame:
    """Trailing 30d median + n per (generation, appearance, storage_gb, customer_type)."""
    cutoff = pd.Timestamp(reference_frame["sale_date"].max()) - pd.Timedelta(days=RECENT_WINDOW_DAYS)
    recent = reference_frame[reference_frame["sale_date"] >= cutoff]
    grade_col = "appearance" if "appearance" in recent.columns else "grade"
    grp = (recent
           .groupby(["generation", grade_col, "storage_gb", "customer_type"],
                    observed=True)
           ["total_price"]
           .agg(["median", "size"])
           .reset_index()
           .rename(columns={"median": "recent_median_eur", "size": "recent_n"}))
    grp = grp.rename(columns={grade_col: "appearance"})
    return grp


def _status(row) -> str:
    if row["recent_is_thin"]:
        return "Thin recent data"
    if pd.notna(row["delta_pct"]) and abs(row["delta_pct"]) > REVIEW_ABS_DELTA_PCT:
        return "Review — diverges from recent actuals"
    return "OK"


def build(month: str | pd.Timestamp) -> pd.DataFrame:
    """Return the priced, interval-decorated, cross-checked October table."""
    target_month = pd.Timestamp(month)

    # --- 1. load features + service --------------------------------------
    features = storage.read_parquet("processed", "features.parquet")
    svc = get_service()
    if svc.reference_frame is None:
        raise RuntimeError("Service has no reference frame; check `Service.load()`")

    # --- 2. build the forecast grid --------------------------------------
    fc_cfg = config.pipeline()["forecast"]
    rows = build_forecast_rows(
        features,
        target_date=target_month,
        target_gens=fc_cfg["generations"],
        last_data_month=svc.reference_last_date,
    )

    # --- 3. route + predict per row --------------------------------------
    priced = []
    for _, r in rows.iterrows():
        try:
            p = svc.predict(
                generation=int(r["generation"]),
                storage_gb=int(r["storage_gb"]),
                grade=str(r["appearance"]),
                customer_type=str(r["customer_type"]),
                month=target_month,
            )
        except Exception as e:
            print(f"[forecast] predict failed for "
                  f"Gen {r['generation']}/{r['appearance']}/"
                  f"{r['storage_gb']}/{r['customer_type']}: {e}")
            continue
        priced.append({
            "generation":    int(r["generation"]),
            "storage_gb":    int(r["storage_gb"]),
            "appearance":    str(r["appearance"]),
            "customer_type": str(r["customer_type"]),
            "routed_model":  f"{p.model_population}__{p.model_channel}__{p.model_family}",
            "family":        p.model_family,
            "population":    p.model_population,
            "point_eur":     float(p.price),
            "lower_eur":     float(p.lo),
            "upper_eur":     float(p.hi),
            "flagged_model": bool(p.flagged),
        })
    df = pd.DataFrame(priced)
    if df.empty:
        raise RuntimeError("no rows priced")

    # --- 4. recent-actuals cross-check -----------------------------------
    recent = _recent_stats(svc.reference_frame)
    df = df.merge(
        recent,
        on=["generation", "appearance", "storage_gb", "customer_type"],
        how="left",
    )
    df["recent_is_thin"] = df["recent_n"].fillna(0) < RECENT_MIN_N
    df.loc[df["recent_is_thin"], "recent_median_eur"] = np.nan
    df["delta_pct"] = np.where(
        df["recent_is_thin"], np.nan,
        (df["point_eur"] - df["recent_median_eur"])
        / df["recent_median_eur"] * 100,
    ).round(1)
    df["status"] = df.apply(_status, axis=1)

    return df.sort_values(
        ["customer_type", "generation", "storage_gb", "appearance"]
    ).reset_index(drop=True)


def summary(df: pd.DataFrame) -> dict:
    n_review = int(df["status"].str.startswith("Review").sum())
    n_thin   = int((df["status"] == "Thin recent data").sum())
    return {
        "n_cells":  int(len(df)),
        "n_review": n_review,
        "n_thin":   n_thin,
        "n_ok":     int(len(df) - n_review - n_thin),
    }