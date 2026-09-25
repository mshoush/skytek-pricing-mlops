"""Promotion gate: compare current production MAE to the new one."""
from __future__ import annotations

import json

from src import config, storage


def run() -> None:
    ev = storage.read_csv("processed", "backtest_evidence.csv")
    current_mae = float(ev["mae"].median())

    state_path = storage.path("promotion_state.json")
    prev_mae = None
    if state_path.exists():
        prev = json.loads(state_path.read_text())
        prev_mae = prev.get("mae")

    threshold = config.pipeline()["retraining"]["min_improvement_pct"]
    promote = True
    if prev_mae is not None:
        improvement_pct = (prev_mae - current_mae) / prev_mae * 100
        promote = improvement_pct >= threshold
        print(f"[promote] current={current_mae:.2f} prev={prev_mae:.2f} "
              f"improvement={improvement_pct:.2f}% threshold={threshold}%")

    if promote:
        state_path.write_text(json.dumps({"mae": current_mae}))
        print("[promote] promoted new routing table to production alias")
    else:
        print("[promote] not better, keeping previous production model")


if __name__ == "__main__":
    run()