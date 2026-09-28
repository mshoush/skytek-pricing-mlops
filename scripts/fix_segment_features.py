"""One-off: repair NaN in `features.parquet` `seg_*` level columns.

Runs the hierarchical backward-looking fallback from
`src.features.segment_dynamics` on the existing parquet, verifies the
result, and overwrites in place (keeping a `.bak` on the first run).

Run once, then retrain:
    uv run python scripts/fix_segment_features.py
    make smoke-v2
    make pipeline-full
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

# --- allow running as a script from repo root --------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.segment_dynamics import (
    LEVEL_COLS,
    TREND_COLS,
    assert_no_nan,
    fill_level_features,
)

FEATURES = Path("data/processed/features.parquet")
BACKUP   = Path("data/processed/features.parquet.bak_before_fallback")


def main() -> int:
    if not FEATURES.exists():
        print(f"[fix] no features file at {FEATURES}")
        return 1

    df = pd.read_parquet(FEATURES)
    print(f"[fix] loaded {len(df):,} rows from {FEATURES}")

    before = df[LEVEL_COLS + TREND_COLS].isna().sum()
    print("\n[fix] NaN before fill:")
    print(before.to_string())

    if before.sum() == 0:
        print("\n[fix] nothing to do.")
        return 0

    if not BACKUP.exists():
        shutil.copy(FEATURES, BACKUP)
        print(f"\n[fix] backup written to {BACKUP}")
    else:
        print(f"\n[fix] backup already present at {BACKUP} — not overwriting")

    df = fill_level_features(df, horizon=2)
    assert_no_nan(df)

    after = df[LEVEL_COLS + TREND_COLS].isna().sum()
    print("\n[fix] NaN after fill:")
    print(after.to_string())

    df.to_parquet(FEATURES, index=False)
    print(f"\n[fix] wrote {len(df):,} rows back to {FEATURES}")
    print("[fix] next: `make smoke-v2`, then `make pipeline-full`")
    return 0


if __name__ == "__main__":
    sys.exit(main())