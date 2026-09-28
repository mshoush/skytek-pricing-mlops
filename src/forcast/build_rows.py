"""Synthetic forecast-row builder — mirrors skytek_pricing.py §11.

`build_forecast_rows(base_df, target_date, ...)` builds one synthetic row
per (generation, storage_gb, grade, customer_type) for the requested month,
using the last observed month as the information cutoff.

Missing segment statistics get the same hierarchical fallback as the
notebook: exact segment → gen+grade+customer → gen+grade → gen → global.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.spec import GRADE_ORDER, SEG_KEYS, SEGMENT_FEATURES
from src.forecast.segment_stats import latest_segment_stats


def build_forecast_rows(
    base_df: pd.DataFrame,
    target_date: pd.Timestamp,
    target_gens: list[int] | None = None,
    last_data_month: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build the October grid.

    Parameters
    ----------
    base_df : features.parquet loaded as a DataFrame. Must contain
        `sale_month`, `total_price`, `sale_date`, `release_date`,
        `launch_price`, `sale_country`, `color`, and the SEG_KEYS.
    target_date : month to forecast (e.g. 2026-10-01).
    target_gens : generation filter (defaults to all in the data).
    last_data_month : end-of-history cutoff. Defaults to max(sale_date).
    """
    target_date = pd.Timestamp(target_date).to_period("M").to_timestamp()
    last_data_month = pd.Timestamp(last_data_month or base_df["sale_date"].max()) \
                        .to_period("M").to_timestamp()

    # --- 1. scope to history and target gens -----------------------------
    if "sale_month" not in base_df.columns:
        base_df = base_df.copy()
        base_df["sale_month"] = (
            pd.to_datetime(base_df["sale_date"]).dt.to_period("M").dt.to_timestamp()
        )
    scope = base_df[base_df["sale_month"] <= last_data_month].copy()
    if target_gens is not None:
        scope = scope[scope["generation"].astype(int).isin(target_gens)]
    if scope.empty:
        raise ValueError(
            f"No historical data through {last_data_month.date()} for "
            f"generations {target_gens}"
        )

    min_date = pd.Timestamp(scope["sale_date"].min())

    # --- 2. latest segment stats and hierarchical fallbacks ---------------
    latest_seg = latest_segment_stats(scope, as_of_month=last_data_month)

    def _median(keys: list[str]) -> dict:
        return scope.groupby(keys, observed=True)["total_price"].median().to_dict()

    exact_lookup              = _median(SEG_KEYS)
    gen_grade_customer_lookup = _median(["generation", "grade_ord", "customer_type"])
    gen_grade_lookup          = _median(["generation", "grade_ord"])
    generation_lookup         = _median(["generation"])
    global_median             = float(scope["total_price"].median())

    # --- 3. generation-level constants -----------------------------------
    release_map = scope.groupby("generation")["release_date"].min().to_dict()
    launch_map  = scope.groupby("generation")["launch_price"].median().to_dict()

    def _safe_mode(series, default):
        m = series.dropna().mode()
        return str(m.iloc[0]) if not m.empty else default

    country_mode = scope.groupby("generation")["sale_country"] \
                        .agg(lambda s: _safe_mode(s, "FRA")).to_dict()
    color_mode   = scope.groupby("generation")["color"] \
                        .agg(lambda s: _safe_mode(s, "Black")).to_dict()

    # --- 4. build the grid ------------------------------------------------
    combos = (scope[["generation", "storage_gb"]]
              .drop_duplicates()
              .sort_values(["generation", "storage_gb"]))

    rows = []
    for _, c in combos.iterrows():
        gen = int(c["generation"])
        storage = int(c["storage_gb"])
        if gen not in release_map:
            continue

        release = pd.Timestamp(release_map[gen])
        launch_price = float(launch_map.get(gen, 300.0))
        age_months = (target_date - release).days / 30.44
        ym_idx = (target_date.year - min_date.year) * 12 + \
                 (target_date.month - min_date.month)

        for grade_label, grade_ord in GRADE_ORDER.items():
            for customer_type in ("B2B", "B2C"):
                seg_key = (gen, storage, grade_ord, customer_type)
                seg_match = latest_seg
                for k, v in zip(SEG_KEYS, seg_key, strict=False):
                    seg_match = seg_match[seg_match[k] == v]

                if not seg_match.empty:
                    seg = seg_match.iloc[0]
                    seg_vals = {f: float(seg[f]) for f in SEGMENT_FEATURES}
                else:
                    fallback = exact_lookup.get(seg_key)
                    if fallback is None or pd.isna(fallback):
                        fallback = gen_grade_customer_lookup.get(
                            (gen, grade_ord, customer_type))
                    if fallback is None or pd.isna(fallback):
                        fallback = gen_grade_lookup.get((gen, grade_ord))
                    if fallback is None or pd.isna(fallback):
                        fallback = generation_lookup.get(gen)
                    if fallback is None or pd.isna(fallback):
                        fallback = global_median
                    seg_vals = {
                        "seg_prev_month_median": float(fallback),
                        "seg_roll_3m_median":    float(fallback),
                        "seg_roll_6m_median":    float(fallback),
                        "seg_momentum_3m":       0.0,
                        "seg_slope_6m":          0.0,
                    }

                rows.append({
                    "generation":         gen,
                    "storage_gb":         storage,
                    "grade_ord":          grade_ord,
                    "appearance":         grade_label,
                    "customer_type":      customer_type,
                    "age_months":         float(age_months),
                    "log_launch_price":   float(np.log1p(launch_price)),
                    "ym_idx":             int(ym_idx),
                    "gen_grade":          f"{gen}_{grade_label}",
                    "channel_grade":      f"{customer_type}_{grade_label}",
                    "gen_storage":        f"{gen}_{storage}",
                    "gen_customer":       f"{gen}_{customer_type}",
                    "storage_appearance": f"{storage}_{grade_label}",
                    "sale_country":       country_mode.get(gen, "FRA"),
                    "color":              color_mode.get(gen, "Black"),
                    **seg_vals,
                })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("build_forecast_rows produced no rows")

    # --- 5. sanity --------------------------------------------------------
    bad = df[SEGMENT_FEATURES].isna().sum()
    bad = bad[bad > 0]
    if not bad.empty:
        raise AssertionError(
            f"forecast rows still contain NaN in segment features:\n{bad}"
        )
    return df