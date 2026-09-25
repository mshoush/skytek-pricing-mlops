"""Time each stage of run_detection to find the bottleneck."""
from __future__ import annotations

import time

import pandas as pd

from src import config, storage
from src.api.service import get_service
from src.monitoring import drift


def t(label, fn):
    s = time.time()
    r = fn()
    print(f"  {label:28s} {time.time() - s:7.2f}s")
    return r


def main() -> None:
    print("=== model ===")
    svc = t("get_service", get_service)
    t("svc.load", svc.load)

    sample_row = pd.Timestamp("2026-10-01")
    t("one predict", lambda: svc.predict(11, 128, "Grade B", "B2B", sample_row))

    def hundred_predicts():
        for _ in range(100):
            svc.predict(11, 128, "Grade B", "B2B", sample_row)
    t("100 predicts", hundred_predicts)

    print("=== data ===")
    ref = t("read reference", lambda: pd.read_parquet(storage.path("windows", "reference.parquet")))
    cur = t("read current",   lambda: pd.read_parquet(storage.path("windows", "current.parquet")))
    print(f"  ref={len(ref):,} cur={len(cur):,}")

    num = config.schema()["features"]["numerical"] + ["recent_price_30d"]
    cat = config.schema()["features"]["categorical"] + ["storage_gb"]

    print("=== drift ops (full frames) ===")
    t("data_drift",    lambda: drift.data_drift(ref, cur, num))
    t("quality_drift", lambda: drift.quality_drift(ref, cur, cat))

    print("=== drift ops (5000-row sample) ===")
    ref_s = ref.sample(min(5000, len(ref)), random_state=0)
    cur_s = cur.sample(min(5000, len(cur)), random_state=0)
    t("data_drift(sample)",    lambda: drift.data_drift(ref_s, cur_s, num))
    t("quality_drift(sample)", lambda: drift.quality_drift(ref_s, cur_s, cat))

    print("=== done ===")


if __name__ == "__main__":
    main()
