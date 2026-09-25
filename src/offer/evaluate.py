"""Task 2 — evaluate a B2B bulk offer against fair value from the model.

Pure logic: no I/O except reading the YAML offer config and calling the
injected service for predictions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_RULES = {
    "accept_if_delta_pct_above": 5.0,
    "counter_if_delta_pct_above": -5.0,
    "reject_if_delta_pct_below": -5.0,
    "counter_low_pct": 0.99,
    "counter_high_pct": 1.00,
    "walk_away_below_pct": 0.965,
}


def _verdict(offer: float, fair: float, rules: dict) -> str:
    if fair <= 0:
        return "reject"
    delta_pct = (offer - fair) / fair * 100.0
    if delta_pct >= rules["accept_if_delta_pct_above"]:
        return "accept"
    if delta_pct >= rules["counter_if_delta_pct_above"]:
        return "counter"
    return "reject"


def evaluate(
    svc,
    customer: str,
    generation: int,
    storage_gb: int,
    customer_type: str,
    delivery_month: str,
    offered_total_eur: float,
    lines: list[dict[str, Any]],
    rules: dict | None = None,
) -> dict:
    rules = {**DEFAULT_RULES, **(rules or {})}

    line_results = []
    point_total = 0.0
    review_total = 0.0
    flagged_lines = []

    for line in lines:
        grade = line["grade"]
        qty = int(line["qty"])
        pred = svc.predict(generation, storage_gb, grade, customer_type, delivery_month)
        fair_line = pred.price * qty
        ref_line = (pred.recent_actual or pred.price) * qty if pred.flagged else fair_line

        point_total += fair_line
        review_total += ref_line
        if pred.flagged:
            flagged_lines.append(f"Gen{generation} {grade} {customer_type}")

        line_results.append({
            "grade": grade,
            "qty": qty,
            "pred_price": round(pred.price, 2),
            "pred_lo": round(pred.lo, 2),
            "pred_hi": round(pred.hi, 2),
            "recent_actual": round(pred.recent_actual or 0, 2),
            "flagged": pred.flagged,
            "fair_value_eur": round(fair_line, 2),
            "reference_value_eur": round(ref_line, 2),
        })

    delta = offered_total_eur - review_total
    verdict = _verdict(offered_total_eur, review_total, rules)

    counter_low = int(review_total * rules["counter_low_pct"] // 1000 * 1000)
    counter_high = int(review_total * rules["counter_high_pct"] // 1000 * 1000)
    walk_away = int(review_total * rules["walk_away_below_pct"] // 1000 * 1000)

    return {
        "offer_eur": float(offered_total_eur),
        "point_estimate_eur": round(point_total, 2),
        "review_adjusted_eur": round(review_total, 2),
        "delta_eur": round(delta, 2),
        "verdict": verdict,
        "counter_low": counter_low,
        "counter_high": counter_high,
        "walk_away_below": walk_away,
        "lines": line_results,
        "flagged_lines": flagged_lines,
    }


def load_offer(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)["offer"]


def render(result: dict) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append("Offer evaluation")
    lines.append("=" * 60)
    lines.append(f"Offer:                 €{result['offer_eur']:,.0f}")
    lines.append(f"Point estimate:        €{result['point_estimate_eur']:,.0f}")
    lines.append(f"Review-adjusted:       €{result['review_adjusted_eur']:,.0f}")
    lines.append(f"Delta (offer - fair):  €{result['delta_eur']:,.0f}")
    lines.append(f"Verdict:               {result['verdict'].upper()}")
    lines.append(f"Recommended counter:   €{result['counter_low']:,}–€{result['counter_high']:,}")
    lines.append(f"Walk-away below:       €{result['walk_away_below']:,}")
    if result["flagged_lines"]:
        lines.append("Flagged lines:")
        for fl in result["flagged_lines"]:
            lines.append(f"  - {fl}")
    lines.append("-" * 60)
    for line in result["lines"]:
        marker = " *" if line["flagged"] else ""
        lines.append(
            f"  {line['grade']:<8} qty={line['qty']:>4} "
            f"pred=€{line['pred_price']:>7.2f} "
            f"[{line['pred_lo']:.2f}, {line['pred_hi']:.2f}] "
            f"recent=€{line['recent_actual']:>7.2f} "
            f"fair=€{line['fair_value_eur']:>10,.0f}{marker}"
        )
    lines.append("=" * 60)
    return "\n".join(lines)