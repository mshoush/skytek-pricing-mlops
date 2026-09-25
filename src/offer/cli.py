from __future__ import annotations

import argparse

from src.api.service import get_service
from src.offer.evaluate import evaluate, load_offer, render


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offer", required=True, help="Path to offer YAML")
    args = ap.parse_args()

    offer = load_offer(args.offer)
    svc = get_service()
    svc.load()

    result = evaluate(
        svc,
        customer=offer["customer"],
        generation=offer["generation"],
        storage_gb=offer["storage_gb"],
        customer_type=offer["customer_type"],
        delivery_month=offer["delivery_month"],
        offered_total_eur=offer["offered_total_eur"],
        lines=offer["lines"],
        rules=offer.get("decision_rules"),
    )
    print(render(result))


if __name__ == "__main__":
    main()