"""Recommendation engine for bulk offers.

Ported from the notebook's §12 engine. Given an offer amount, per-grade
reference prices, a cost basis, and conformal interval bounds, produces a
verdict (ACCEPT / COUNTER / CONDITIONAL / REJECT) with a counter range, a
floor, and a rationale.

The engine is a policy object plus a pure function — no I/O, no globals.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 0. Quantum rounding — round to nearest €N, not to N decimal places
# ---------------------------------------------------------------------------
def _q(x, quantum=1_000):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x):
        return None
    return float(round(x / quantum) * quantum)


# ---------------------------------------------------------------------------
# 1. Policy
# ---------------------------------------------------------------------------
@dataclass
class RecommendationConfig:
    use_model_for_ok_cells: bool = True
    respect_review_flags:   bool = True
    counter_low_mult:       float = 0.99
    counter_high_mult:      float = 1.02
    floor_cost_mult:        float = 1.10
    floor_recent_mult:      float = 0.97
    floor_anchor_mult:      float = 0.95
    accept_mult:            float = 1.00
    cost_safety_mult:       float = 1.05
    quantum_eur:            int = 1_000


# ---------------------------------------------------------------------------
# 2. Engine
# ---------------------------------------------------------------------------
def generate_recommendation(
    *,
    offer_eur: float,
    per_grade: pd.DataFrame,
    cost_total_eur: float,
    conformal_lo_eur: float | None = None,
    conformal_hi_eur: float | None = None,
    cfg: RecommendationConfig | None = None,
) -> dict:
    """Return a recommendation dict for a bulk offer.

    `per_grade` must have columns: grade, qty, model_point_eur,
    recent_median_eur, status.
    """
    cfg = cfg or RecommendationConfig()
    q = cfg.quantum_eur

    assert pd.notna(offer_eur), "offer_eur is NaN"
    assert pd.notna(cost_total_eur), "cost_total_eur is NaN"
    assert {"grade", "qty", "model_point_eur", "recent_median_eur", "status"} \
        .issubset(per_grade.columns), "per_grade missing required columns"
    assert (per_grade["qty"] > 0).all(), "per_grade has non-positive qty"

    # --- per-grade reference price -------------------------------------
    rows = []
    for _, r in per_grade.iterrows():
        flagged = str(r["status"]).lower().startswith("review")
        if cfg.respect_review_flags and flagged:
            price = r["recent_median_eur"]
            src = "recent actual (flagged -> fallback)"
        elif cfg.use_model_for_ok_cells:
            price = r["model_point_eur"]
            src = "routed model (OK)"
        else:
            price = r["recent_median_eur"]
            src = "recent actual"
        rows.append({
            "grade":          r["grade"],
            "qty":            int(r["qty"]),
            "status":         r["status"],
            "price_used_eur": float(price),
            "source":         src,
            "subtotal_eur":   float(price) * int(r["qty"]),
        })
    per_grade_out = pd.DataFrame(rows)

    fair_value   = float(per_grade_out.subtotal_eur.sum())
    recent_total = float((per_grade.recent_median_eur * per_grade.qty).sum())
    model_total  = float((per_grade.model_point_eur  * per_grade.qty).sum())

    counter_low  = fair_value * cfg.counter_low_mult
    counter_high = fair_value * cfg.counter_high_mult

    floor_candidates = {
        "cost_basis":    cost_total_eur * cfg.floor_cost_mult,
        "recent_median": recent_total   * cfg.floor_recent_mult,
        "fair_value":    fair_value     * cfg.floor_anchor_mult,
    }
    floor_eur     = float(max(floor_candidates.values()))
    floor_binding = max(floor_candidates, key=floor_candidates.get)

    if offer_eur >= fair_value * cfg.accept_mult:
        decision = "ACCEPT"
    elif offer_eur >= floor_eur:
        decision = "COUNTER"
    elif offer_eur >= cost_total_eur * cfg.cost_safety_mult:
        decision = "CONDITIONAL"
    else:
        decision = "REJECT"

    gap_eur = fair_value - offer_eur
    gap_pct = (offer_eur / fair_value - 1) * 100

    flagged_grades = per_grade_out.loc[
        per_grade_out.status.str.lower().str.startswith("review"), "grade"
    ].tolist()

    rationale = (
        f"Offer EUR {offer_eur:,.0f} vs fair value EUR {fair_value:,.0f} "
        f"({gap_pct:+.1f}%, EUR {gap_eur:,.0f} on the table). "
        f"Floor EUR {floor_eur:,.0f} (binding: {floor_binding})."
    )
    if flagged_grades:
        rationale += (
            f" Grades {', '.join(flagged_grades)} flagged -> priced off "
            f"recent actuals."
        )

    conditions = []
    if decision in ("CONDITIONAL", "REJECT"):
        conditions = [
            "Neptune commits to a repeat-volume pipeline (Q4+).",
            "There is a documented inventory / cash reason to clear before year-end.",
            "We explicitly want to transfer Gen 11 price-decline risk.",
        ]

    if decision == "ACCEPT":
        action = f"Accept. Offer clears fair value by EUR {offer_eur - fair_value:,.0f}."
    elif decision == "COUNTER":
        action = (
            f"Counter at EUR {_q(counter_low, q):,.0f}-EUR {_q(counter_high, q):,.0f}. "
            f"Accept no lower than EUR {_q(floor_eur, q):,.0f}."
        )
    elif decision == "CONDITIONAL":
        action = (
            f"Reject unless a strategic condition holds. "
            f"Minimum defensible price: EUR {_q(floor_eur, q):,.0f}. "
            f"Counter at EUR {_q(counter_low, q):,.0f}-EUR {_q(counter_high, q):,.0f}."
        )
    else:
        action = (
            f"Reject. Offer is below the cost-safety line "
            f"(EUR {_q(cost_total_eur * cfg.cost_safety_mult, q):,.0f})."
        )

    return {
        "offer_eur":        _q(offer_eur, q),
        "cost_total_eur":   _q(cost_total_eur, q),
        "model_total_eur":  _q(model_total, q),
        "recent_total_eur": _q(recent_total, q),
        "conformal_lo_eur": None if conformal_lo_eur is None else _q(conformal_lo_eur, q),
        "conformal_hi_eur": None if conformal_hi_eur is None else _q(conformal_hi_eur, q),
        "fair_value_eur":   _q(fair_value, q),
        "counter_low_eur":  _q(counter_low, q),
        "counter_high_eur": _q(counter_high, q),
        "floor_eur":        _q(floor_eur, q),
        "floor_binding":    floor_binding,
        "floor_candidates": {k: _q(v, q) for k, v in floor_candidates.items()},
        "decision":         decision,
        "gap_eur":          _q(gap_eur, q),
        "gap_pct":          round(gap_pct, 1),
        "flagged_grades":   flagged_grades,
        "rationale":        rationale,
        "conditions":       conditions,
        "action":           action,
        "per_grade":        per_grade_out.to_dict(orient="records"),
        "config":           asdict(cfg),
    }


# ---------------------------------------------------------------------------
# 3. Renderer (markdown)
# ---------------------------------------------------------------------------
def render_recommendation(rec: dict) -> str:
    lines = [
        f"### Recommendation — **{rec['decision']}**\n",
        f"**{rec['action']}**\n",
        f"- Fair value (review-adjusted): **EUR {rec['fair_value_eur']:,.0f}**",
        f"- Counter range: **EUR {rec['counter_low_eur']:,.0f} - "
        f"EUR {rec['counter_high_eur']:,.0f}**",
        f"- Floor: **EUR {rec['floor_eur']:,.0f}** "
        f"(binding: {rec['floor_binding']})",
        f"- Offer vs fair value: **{rec['gap_pct']:+.1f}%** "
        f"(EUR {rec['gap_eur']:,.0f} on the table)",
    ]
    if rec.get("conformal_lo_eur"):
        lines.append(
            f"- Conformal interval: "
            f"EUR {rec['conformal_lo_eur']:,.0f} - "
            f"EUR {rec['conformal_hi_eur']:,.0f}"
        )
    if rec["flagged_grades"]:
        lines.append(f"- Flagged grades: **{', '.join(rec['flagged_grades'])}**")
    lines.append("")
    lines.append("| Grade | Qty | Price used (EUR) | Source | Subtotal (EUR) |")
    lines.append("|---|---:|---:|---|---:|")
    for r in rec["per_grade"]:
        lines.append(
            f"| {r['grade']} | {r['qty']} | {r['price_used_eur']:.2f} "
            f"| {r['source']} | {r['subtotal_eur']:,.0f} |"
        )
    if rec["conditions"]:
        lines.append("\n**Accept below floor only if one of:**\n")
        for c in rec["conditions"]:
            lines.append(f"- {c}")
    lines.append(f"\n*{rec['rationale']}*")
    return "\n".join(lines)
