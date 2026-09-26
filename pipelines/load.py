from __future__ import annotations

import os

from src import config, storage
from src.data.synthetic import write_baseline


def run() -> None:
    """Ensure a raw parquet exists at data/raw/dataset2026.parquet.

    If the real dataset is present, we leave it alone. Otherwise we generate
    a synthetic stand-in with the same schema.
    """
    target = config.schema()["dataset"]["source"]
    if not os.path.exists(target):
        write_baseline(target)
        print(f"[load] generated synthetic dataset at {target}")
    else:
        print(f"[load] using existing dataset at {target}")

    df = storage.read_parquet("raw", "dataset2026.parquet")
    storage.write_csv(df, "raw", "listings_raw.csv")
    print(f"[load] OK wrote data/raw/listings_raw.csv ({len(df)} rows)")

if __name__ == "__main__":
    run()
