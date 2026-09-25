"""Select the winner per segment and fit the final conformal q_hat."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, storage
from src.conformal import weighted as conformal
from src.routing import selector


def run() -> None:
    evidence = storage.read_csv("processed", "backtest_evidence.csv")
    if evidence.empty:
        raise RuntimeError("no backtest evidence; run `make pipeline-train` first")

    table = selector.build_routing_table(evidence)
    selector.save_routing_table(table)
    print(f"[route] routed {len(table)} segments")

    # conformal q_hat from out-of-sample residuals
    oos_path = storage.path("processed", "backtest_oos.parquet")
    if oos_path.exists():
        oos = pd.read_parquet(oos_path)
        oos["abs_resid"] = np.abs(oos["y_true"] - oos["y_pred"])
        oos = oos.rename(columns={})
        oos["sale_date"] = pd.to_datetime(oos["sale_date"])
        cfg_c = config.pipeline()["conformal"]
        q = conformal.compute_q_hat(
            oos.rename(columns={"y_true": "y_true"}),
            coverage=cfg_c["target_coverage"],
            half_life_months=cfg_c["half_life_months"],
        )
        conformal.save(q)
        print(f"[route] conformal q_hat for {len(q)} segments")


if __name__ == "__main__":
    run()