"""Promotion gate: compare the new routing table's MAE to the current one.

Writes `promotion_state.json` (in the storage data dir) on successful
promotion, with the fields the API's `/health` endpoint and the dashboard
need:

    version          monotonically increasing integer, bumped each promotion
    mae              median MAE of the routing table that was just promoted
    previous_mae     the MAE of the previous production model (or null on first)
    improvement_pct  percent improvement vs previous (null on first promotion)
    promoted_at      UTC ISO timestamp
    model_name       "skytek_pricing"
    alias            "production"
"""
from __future__ import annotations

import json
from datetime import UTC, datetime

import pandas as pd

from src import config, paths


def run() -> None:
    ev = pd.read_csv(paths.evidence_csv())
    current_mae = float(ev["mae"].median())

    state_path = paths.promotion_state()
    state_path.parent.mkdir(parents=True, exist_ok=True)

    prev_version = 0
    prev_mae = None

    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text())
            prev_mae = prev.get("mae")
            prev_version = int(prev.get("version", 0))
        except Exception as e:  # noqa: BLE001
            print(f"[promote] could not read previous state ({e}); treating as fresh")

    threshold = config.pipeline()["retraining"]["min_improvement_pct"]
    promote = True
    improvement_pct = None

    if prev_mae is not None:
        improvement_pct = (prev_mae - current_mae) / prev_mae * 100
        promote = improvement_pct >= threshold
        print(f"[promote] current={current_mae:.2f} prev={prev_mae:.2f} "
              f"improvement={improvement_pct:.2f}% threshold={threshold}%")
    else:
        print(f"[promote] first promotion; current mae={current_mae:.2f}")

    if promote:
        new_state = {
            "version":          prev_version + 1,
            "mae":              current_mae,
            "previous_mae":     prev_mae,
            "improvement_pct":  improvement_pct,
            "promoted_at":      datetime.now(UTC).isoformat(),
            "model_name":       "skytek_pricing",
            "alias":            "production",
        }
        state_path.write_text(json.dumps(new_state, indent=2))
        print(f"[promote] promoted v{new_state['version']} "
              f"(mae={current_mae:.2f}) to production alias")
    else:
        print("[promote] not better, keeping previous production model")


if __name__ == "__main__":
    run()
