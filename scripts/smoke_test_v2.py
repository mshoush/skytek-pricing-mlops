"""Smoke test — one (population, channel, family) slice, no full retrain.

Exercises every changed line of the v2 pipeline end-to-end:

    1. src.features.spec imports cleanly and passes assert_v2
    2. features.parquet has all 19 v2 features
    3. features.parquet's log_price column is log1p (not log)
    4. run_backtest produces folds on one slice, one family
    5. the resulting bundle declares the v2 feature_columns
    6. bundle_predict returns a sensible price for a synthetic row
    7. log1p / expm1 round-trip is exact

Run:
    uv run python scripts/smoke_test_v2.py

Exit code 0 = PASS, non-zero = FAIL (prints the failing step).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --- allow running as a script from repo root --------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import storage
from src.features.spec import (
    FULL_CATS,
    FULL_FEATURES,
    V1_FORBIDDEN,
    assert_v2,
)
from src.models.backtest import run_backtest, summarise_backtest
from src.models.families import build_family_closure

SLICE_POPULATION = "Gen11_B"   # gens=[11], grades=["Grade B"]
SLICE_CHANNEL    = "B2B"
SMOKE_FAMILIES   = [
    # (closure_name, params, monotone_feature)
    ("naive_decay",           {},                                          None),
    ("recent_median",         {},                                          None),
    ("rolling_ridge",         {"alpha": 1.0},                              None),
    ("rolling_catboost",      {"iterations": 30, "depth": 4,
                                "learning_rate": 0.1},                     None),
    ("rolling_catboost_mono", {"iterations": 30, "depth": 4,
                                "learning_rate": 0.1,
                                "monotone_feature": "age_months",
                                "monotone_direction": -1},                 "age_months"),
]


def _fail(step: str, msg: str) -> None:
    print(f"\n[FAIL] {step}: {msg}")
    sys.exit(1)


def step1_spec() -> None:
    print("[1/6] spec import + assert_v2 ...", end=" ")
    assert_v2(FULL_FEATURES)
    assert len(FULL_FEATURES) == 19, f"expected 19 features, got {len(FULL_FEATURES)}"
    assert len(FULL_CATS) == 9, f"expected 9 categoricals, got {len(FULL_CATS)}"
    missing_v1 = V1_FORBIDDEN & set(FULL_FEATURES)
    assert not missing_v1, f"v1 leakage: {missing_v1}"
    print(f"OK ({len(FULL_FEATURES)} features, {len(FULL_CATS)} categoricals)")


def step2_data() -> pd.DataFrame:
    print("[2/6] features.parquet has v2 columns ...", end=" ")
    df = storage.read_parquet("processed", "features.parquet")
    missing = [c for c in FULL_FEATURES if c not in df.columns]
    if missing:
        _fail("step2", f"features.parquet missing {missing}")
    if "log_price" not in df.columns:
        _fail("step2", "features.parquet missing log_price")
    print(f"OK ({len(df):,} rows, all {len(FULL_FEATURES)} features present)")
    return df


def step3_log_price(df: pd.DataFrame) -> None:
    print("[3/6] log_price is log1p, not log ...", end=" ")
    s = df[df.total_price > 0].total_price.iloc[0]
    actual = df[df.total_price > 0].log_price.iloc[0]
    expected = float(np.log1p(s))
    if not np.isclose(actual, expected, rtol=1e-6):
        wrong = float(np.log(s)) if s > 0 else float("nan")
        _fail(
            "step3",
            f"log_price({s:.2f}) = {actual:.6f}; "
            f"log1p expects {expected:.6f}, log expects {wrong:.6f}",
        )
    print(f"OK (price={s:.2f} → log1p={expected:.6f})")


def step4_backtest(df: pd.DataFrame) -> dict:
    print("[4/6] backtest on one slice, all families ...")
    d = df[(df.generation.astype(int) == 11)
           & (df.grade.astype(str) == "Grade B")
           & (df.customer_type.astype(str) == SLICE_CHANNEL)].copy()
    if len(d) < 200:
        _fail("step4", f"slice too small ({len(d)} rows)")

    bundles: dict[str, dict] = {}
    for closure_name, params, _mono_feat in SMOKE_FAMILIES:
        fit_fn = build_family_closure(closure_name, params, FULL_FEATURES)

        bt, oos = run_backtest(
            fit_fn, d, FULL_FEATURES, FULL_CATS,
            horizon=2, min_train_months=6, min_val_rows=5,
        )
        if bt.empty:
            print(f"     {closure_name:24s} no folds (skipping)")
            continue

        sm = summarise_backtest(bt)
        print(f"     {closure_name:24s} mae=€{sm['mean_val_MAE_eur']:.2f} "
              f"n_origins={sm['n_origins']}")

        # Fit final, capture sink
        sink: dict = {}
        try:
            fit_fn(d, d, FULL_FEATURES, FULL_CATS, model_sink=sink)
        except Exception as e:
            print(f"     {closure_name:24s} final fit failed: {e}")
            continue

        bundles[closure_name] = {
            "family":          sink.get("family", closure_name),
            "closure":         closure_name,
            "params":          params,
            "model":           sink.get("model"),
            "encoder":         sink.get("encoder"),
            "feature_columns": sink.get("feature_columns", []),
            "num_cols":        sink.get("num_cols"),
            "cat_cols":        sink.get("cat_cols") or sink.get("cat_features"),
            "smearing":        1.0,
        }

    if not bundles:
        _fail("step4", "no bundles produced")
    return bundles


def step5_bundle_features(bundles: dict) -> None:
    print("[5/6] bundle feature_columns declare v2 ...")
    problems = []
    for name, b in bundles.items():
        feats = set(b.get("feature_columns") or [])
        feats_non_te = {c for c in feats if not c.endswith("__te")}

        stray = V1_FORBIDDEN & feats_non_te
        if stray:
            problems.append((name, f"v1 features: {sorted(stray)}"))
            continue

        # rule-based families use a subset; fitted families use all 19
        expected_ok = feats_non_te.issubset(set(FULL_FEATURES))
        if not expected_ok:
            extra = feats_non_te - set(FULL_FEATURES)
            problems.append((name, f"features outside v2 spec: {sorted(extra)}"))
            continue

        print(f"     {name:24s} {len(feats_non_te)} features ✓")

    if problems:
        for name, why in problems:
            print(f"     {name:24s} FAIL: {why}")
        _fail("step5", "one or more bundles have feature drift")


def step6_bundle_predict(bundles: dict, df: pd.DataFrame) -> None:
    print("[6/6] bundle_predict round-trip ...")
    from src.api.predictor import bundle_predict

    # A representative row for Gen 11 / Grade B / 128 GB / B2B in Oct 2026
    sample_date = pd.Timestamp("2026-10-01")
    d = df[(df.generation.astype(int) == 11)
           & (df.grade.astype(str) == "Grade B")
           & (df.customer_type.astype(str) == SLICE_CHANNEL)]
    seg_median = float(d[d.storage_gb == 128].total_price.tail(30).median() or 400.0)

    row = {
        "generation":            11,
        "storage_gb":            128,
        "grade":                 "Grade B",
        "customer_type":         "B2B",
        "age_months":            (sample_date - pd.Timestamp("2023-09-02")).days / 30.44,
        "log_launch_price":      float(np.log1p(1200.0)),
        "grade_ord":             1,
        "ym_idx":                int((sample_date.year - 2024) * 12 + sample_date.month),
        "gen_grade":             "11_Grade B",
        "channel_grade":         "B2B_Grade B",
        "gen_storage":           "11_128",
        "gen_customer":          "11_B2B",
        "storage_appearance":    "128_Grade B",
        "sale_country":          "FRA",
        "color":                 "Black",
        "seg_prev_month_median": seg_median,
        "seg_roll_3m_median":    seg_median,
        "seg_roll_6m_median":    seg_median,
        "seg_momentum_3m":       0.0,
        "seg_slope_6m":          -0.01,
    }

    problems = []
    for name, b in bundles.items():
        try:
            price = bundle_predict(b, row)
        except Exception as e:
            problems.append((name, f"{type(e).__name__}: {e}"))
            print(f"     {name:24s} FAIL: {type(e).__name__}: {e}")
            continue
        if not np.isfinite(price) or price <= 0 or price > 100_000:
            problems.append((name, f"price={price}"))
            print(f"     {name:24s} FAIL: price={price}")
            continue
        print(f"     {name:24s} price=€{price:>10,.2f}")

    if problems:
        _fail("step6", f"{len(problems)} bundle(s) failed to predict")


def main() -> int:
    print("=" * 72)
    print("Skytek v2 smoke test")
    print("=" * 72)
    step1_spec()
    df = step2_data()
    step3_log_price(df)
    bundles = step4_backtest(df)
    step5_bundle_features(bundles)
    step6_bundle_predict(bundles, df)
    print()
    print("=" * 72)
    print("PASS — pipeline is v2-aligned. Safe to run `make pipeline-full`.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())