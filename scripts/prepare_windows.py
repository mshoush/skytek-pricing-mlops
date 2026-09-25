"""Build the reference and current windows for drift detection."""
from __future__ import annotations

import os

import pandas as pd

from src import storage
from src.data.drift_injector import inject


def main() -> None:
    df = pd.read_parquet(storage.path("processed", "features.parquet"))
    df = df.sort_values("sale_date")

    # 70/30 chronological split
    cut = int(len(df) * 0.7)
    ref = df.iloc[:cut]
    cur = df.iloc[cut:]

    if os.environ.get("INJECT_DRIFT", "false").lower() == "true":
        scenario = os.environ.get("DRIFT_SCENARIO", "covariate_shift")
        cur = inject(cur, scenario=scenario)
        print(f"[prepare_windows] injected {scenario}")

    storage.write_parquet(ref, "windows", "reference.parquet")
    storage.write_parquet(cur, "windows", "current.parquet")
    print(f"[prepare_windows] ref={len(ref)} cur={len(cur)}")


if __name__ == "__main__":
    main()