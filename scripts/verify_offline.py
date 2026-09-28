"""End-to-end offline verification: runs the whole pipeline on synthetic data
and asserts the routing table, conformal q_hat, and offer verdict are sane.

Engine-aware: dispatches to the closure (v2) pipeline when configured,
which bundles train → route → evaluate → promote inside `train.run()`.
"""
from __future__ import annotations

import sys

from pipelines import features, load, preprocess
from src import config, storage
from src.conformal import weighted as conformal
from src.features.spec import FULL_FEATURES
from src.routing import selector


def main() -> int:
    print("=== offline verification ===")

    cfg = config.pipeline()
    engine = cfg.get("training", {}).get("engine", "legacy")
    print(f"[verify] engine = {engine}")

    # 1. Data pipeline (shared by both engines)
    load.run()
    preprocess.run()
    features.run()

    df = storage.read_parquet("processed", "features.parquet")
    assert len(df) > 500, f"too few rows after features: {len(df)}"
    assert df["total_price"].min() > 0

    # v2 contract check — mirrors src/features/spec.py exactly, so this
    # assertion follows the contract automatically if the spec changes.
    missing = [c for c in FULL_FEATURES if c not in df.columns]
    assert not missing, f"features.parquet missing v2 contract columns: {missing}"
    print(f"[verify] v2 contract OK — {len(FULL_FEATURES)} features present")

    # 2. Train (which for v2 = train → route → evaluate → promote)
    if engine == "closure":
        from pipelines.train_v2 import run as train_run
    else:
        from pipelines.train import run as train_run

    train_run()

    # Legacy engine writes the routing table via a separate stage; v2's
    # train.run() already does it internally. Only call route.run() for
    # the legacy path, to avoid overwriting the v2 table with a v1 one.
    if engine != "closure":
        from pipelines import route
        route.run()

    table = selector.load_routing_table()
    assert len(table) > 0, "empty routing table"
    print(f"[verify] routing table: {len(table)} segments")

    q = conformal.load()
    assert len(q) > 0, "empty conformal q_hat"
    assert all(v > 0 for v in q.values()), "q_hat should be positive"
    print(f"[verify] conformal q_hat: {len(q)} cells")

    # 3. Serving sanity
    from src.api.service import Service
    svc = Service()
    svc.load()
    p = svc.predict(11, 128, "Grade B", "B2B", "2026-10-01")
    assert p.price > 0
    assert p.lo <= p.price <= p.hi
    print(f"[verify] predict Gen11/B/128/B2B October: €{p.price:.2f} "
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
    assert res["verdict"] in ("accept", "counter", "reject", "conditional")
    assert res["counter_low"] > 0
    print(f"[verify] offer verdict: {res['verdict']}, "
          f"fair €{res['review_adjusted_eur']:,.0f}, "
          f"counter €{res['counter_low']:,}-€{res['counter_high']:,}")

    print("=== all checks passed ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())