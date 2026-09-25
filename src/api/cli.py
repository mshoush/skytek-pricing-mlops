"""Small CLI so `make forecast` works without the stack."""
from __future__ import annotations

import argparse

import pandas as pd

from src.api.service import get_service


def cmd_forecast(month: str) -> None:
    svc = get_service()
    svc.load()
    month_ts = pd.Timestamp(month).date()
    rows = []
    for gen in (8, 10, 11):
        for grade in ("Grade A", "Grade B", "Grade C"):
            for storage in (128, 256, 512):
                for channel in ("B2B", "B2C"):
                    p = svc.predict(gen, storage, grade, channel, month_ts)
                    rows.append({
                        "gen": gen, "grade": grade, "storage": storage,
                        "channel": channel,
                        "price": round(p.price, 2),
                        "lo": round(p.lo, 2), "hi": round(p.hi, 2),
                        "model": f"{p.model_population}/{p.model_channel}/{p.model_family}",
                        "recent": round(p.recent_actual or 0, 2),
                        "flag": "!" if p.flagged else "",
                    })
    df = pd.DataFrame(rows).sort_values(["gen", "grade", "storage", "channel"])
    print(df.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["forecast"])
    ap.add_argument("--month", required=True)
    args = ap.parse_args()
    if args.cmd == "forecast":
        cmd_forecast(args.month)


if __name__ == "__main__":
    main()