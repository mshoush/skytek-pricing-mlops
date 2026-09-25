"""End-to-end offline verification: runs the whole pipeline on synthetic data
and asserts the routing table, conformal q_hat, and offer verdict are sane."""
from __future__ import annotations

import sys

from pipelines import features, load, preprocess, route, train
from src import storage
from src.conformal import weighted as conformal
from src.routing import selector


def main() -> int:
    print("=== offline verification ===")

    # 1. Data pipeline
    load.run()
    preprocess.run()
    features.run()

    df = storage.read_parquet("processed", "features.parquet")
    assert len(df) > 500, f"too few rows after features: {len(df)}"
    assert "recent_price_30d" in df.columns
    assert "age_at_sale_days" in df.columns
    assert df["total_price"].min() > 0

    # 2. Train + route
    train.run()
    route.run()

    table = selector.load_routing_table()
    assert len(table) > 0, "empty routing table"
    print(f"routing table: {len(table)} segments")

    q = conformal.load()
    assert len(q) > 0, "empty conformal q_hat"
    assert all(v > 0 for v in q.values()), "q_hat should be positive"

    # 3. Serving sanity — construct service directly, skip API
    from src.api.service import Service
    svc = Service()
    svc.load()
    p = svc.predict(11, 128, "Grade B", "B2B", "2026-10-01")
    assert p.price > 0
    assert p.lo <= p.price <= p.hi
    print(f"predict Gen11/B/128/B2B October: €{p.price:.2f} "
          f"[{p.lo:.2f}, {p.hi:.2f}] flagged={p.flagged}")

    # 4. Offer evaluation
    from src.offer.evaluate import evaluate
    offer = {
        "customer": "Neptune", "generation": 11, "storage_gb": 128,
        "customer_type": "B2B", "delivery_month": "2026-10-01",
        "offered_total_eur": 370000,
        "lines": [
            {"grade": "Grade A", "qty": 100},
            {"grade": "Grade B", "qty": 300},
            {"grade": "Grade C", "qty": 600},
        ],
    }
    res = evaluate(svc, **{k: offer[k] for k in [
        "customer", "generation", "storage_gb", "customer_type",
        "delivery_month", "offered_total_eur", "lines"]})
    assert res["verdict"] in ("accept", "counter", "reject")
    assert res["counter_low"] > 0
    print(f"offer verdict: {res['verdict']}, "
          f"fair €{res['review_adjusted_eur']:,.0f}, "
          f"counter €{res['counter_low']:,}-€{res['counter_high']:,}")

    print("=== all checks passed ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())