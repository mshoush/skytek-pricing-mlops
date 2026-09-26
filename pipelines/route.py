"""Select the winner per segment and fit the final conformal q_hat."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config, paths
from src.conformal import weighted as conformal
from src.routing import selector


def run() -> None:
    ev_path = paths.evidence_csv()
    if not ev_path.exists():
        raise RuntimeError(
            f"no backtest evidence at {ev_path}; "
            f"run training (engine={paths.engine()}) first"
        )
    evidence = pd.read_csv(ev_path)

    table = selector.build_routing_table(evidence)
    selector.save_routing_table(table)
    print(f"[route] routed {len(table)} segments from {ev_path}")

    oos_path = paths.oos_parquet()
    if not oos_path.exists():
        print(f"[route] no OOS parquet at {oos_path}; skipping conformal")
        return

    oos = pd.read_parquet(oos_path)
    oos["abs_resid"] = np.abs(oos["y_true"] - oos["y_pred"])
    oos["sale_date"] = pd.to_datetime(oos["sale_date"])
    cfg_c = config.pipeline()["conformal"]
    q = conformal.compute_q_hat(
        oos,
        coverage=cfg_c["target_coverage"],
        half_life_months=cfg_c["half_life_months"],
    )
    conformal.save(q)
    print(f"[route] conformal q_hat for {len(q)} segments")


if __name__ == "__main__":
    run()
