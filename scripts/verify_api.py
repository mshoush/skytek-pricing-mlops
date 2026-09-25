"""Smoke-test a running API."""
from __future__ import annotations

import sys

import requests

URL = "http://localhost:8000"


def main() -> int:
    h = requests.get(f"{URL}/health", timeout=5)
    h.raise_for_status()
    print("health:", h.json())

    r = requests.post(f"{URL}/predict", json={
        "generation": 11, "storage_gb": 128, "grade": "Grade B",
        "customer_type": "B2B", "month": "2026-10-01",
    }, timeout=15)
    r.raise_for_status()
    print("predict:", r.json())

    o = requests.post(f"{URL}/evaluate-offer", json={
        "customer": "Neptune", "generation": 11, "storage_gb": 128,
        "customer_type": "B2B", "delivery_month": "2026-10-01",
        "offered_total_eur": 370000,
        "lines": [
            {"grade": "Grade A", "qty": 100},
            {"grade": "Grade B", "qty": 300},
            {"grade": "Grade C", "qty": 600},
        ],
    }, timeout=30)
    o.raise_for_status()
    res = o.json()
    print("offer:", res["verdict"], res["review_adjusted_eur"])
    return 0


if __name__ == "__main__":
    sys.exit(main())