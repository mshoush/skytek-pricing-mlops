"""Run the four drift detectors and push results to Pushgateway.

Predictions are computed on a bounded sample (DRIFT_SAMPLE_N, default 5 000)
rather than every row — drift statistics are stable at that size and 400 k
single-row predictions would take hours.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src import config, storage
from src.api.service import get_service
from src.monitoring import drift
from src.monitoring.pushgateway import push_all

SAMPLE_N = int(os.environ.get("DRIFT_SAMPLE_N", "2000"))
RNG_SEED = int(os.environ.get("DRIFT_SAMPLE_SEED", "0"))


def _sample(df: pd.DataFrame, n: int = SAMPLE_N) -> pd.DataFrame:
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=RNG_SEED).sort_values("sale_date")


def _residuals(svc, df: pd.DataFrame) -> np.ndarray:
    preds = []
    for _, row in df.iterrows():
        p = svc.predict(
            int(row["generation"]), int(row["storage_gb"]),
            str(row["grade"]), str(row["customer_type"]),
            row["sale_date"],
        )
        preds.append(p.price)
    return df["total_price"].to_numpy() - np.array(preds)


def main() -> None:
    svc = get_service()
    svc.load()

    ref_full = pd.read_parquet(storage.path("windows", "reference.parquet"))
    cur_full = pd.read_parquet(storage.path("windows", "current.parquet"))

    print(f"[drift] ref={len(ref_full):,} cur={len(cur_full):,} "
          f"(sampling to {SAMPLE_N:,} for prediction)")

    # Data and quality drift use the full frames — cheap, no predictions needed.
    numerical = config.schema()["features"]["numerical"]
    categorical = config.schema()["features"]["categorical"]

    data_res = drift.data_drift(ref_full, cur_full, numerical + ["recent_price_30d"])
    quality_res = drift.quality_drift(ref_full, cur_full, categorical + ["storage_gb"])

    # Prediction and concept drift need residuals → sample first, compute once each.
    ref = _sample(ref_full)
    cur = _sample(cur_full)

    ref_res = _residuals(svc, ref)
    cur_res = _residuals(svc, cur)

    pred_res = drift.prediction_drift(
        ref_res + ref["total_price"].to_numpy(),
        cur_res + cur["total_price"].to_numpy(),
    )
    concept_res = drift.concept_drift(ref_res, cur_res)

    res = [data_res, pred_res, concept_res, quality_res]
    combined = drift.combined(res)

    for r in res:
        print(f"[drift] {r.signal:10s} {r.severity:8s} {r.metric:.4f} {r.detail}")
    print(f"[drift] overall   {combined.severity}")

    push_all(res, combined)

    # Expose via XCom when run inside Airflow. When run standalone
    # (no Airflow context), AirflowContextNotEstablished is raised and
    # caught below — the message makes that visible rather than silent.
    try:
        from airflow.operators.python import get_current_context
        ctx = get_current_context()
        sev_value = str(getattr(combined.severity, "value", combined.severity)).lower()
        ctx["ti"].xcom_push(key="combined_severity", value=sev_value)
        print(f"[drift] xcom pushed combined_severity={sev_value!r}", flush=True)
    except Exception as e:
        print(f"[drift] xcom_push skipped: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
