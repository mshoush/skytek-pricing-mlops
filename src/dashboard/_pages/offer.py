"""Offer evaluation page (Task 2) — reference-based negotiation analysis.

Computes five reference prices for the offered bundle:

    recent_30d_mean       — trailing 30-day mean, weighted by offered quantity
    recent_90d_median     — trailing 90-day median, the "publicly defensible" number
    naive_decay           — recent median projected forward at monthly decay
    routed_model          — batch prediction total (with conformal CI)
    review_adjusted_fair  — routed model, but flagged grades priced at the
                            recent median instead

The recommendation engine (src.offer.recommender) is the single source of
truth for the verdict — every other display on this page is context for
that verdict, not an alternative decision.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from lib import API_URL, DATA_ROOT, TIMEOUT, load_dataframe

# =============================================================================
# Scenario defaults
# =============================================================================
NEPTUNE = {
    "customer": "Neptune",
    "generation": 11,
    "storage_gb": 128,
    "channel": "B2B",
    "month": "2026-10-01",
    "offer_total_eur": 370_000,
    "grades": [
        {"grade": "Grade A", "qty": 100},
        {"grade": "Grade B", "qty": 300},
        {"grade": "Grade C", "qty": 600},
    ],
}


# =============================================================================
# Live defaults — every "fact about the market" the form needs is computed
# from features.parquet. Falls back to the frozen constant if the file is
# missing (cold start, fresh checkout).
# =============================================================================
_FROZEN_DEFAULTS = {
    "cost_basis":       312_092.0,
    "monthly_decay":    0.0126,
    "delivery_month":   "2026-10-01",
    "storage_gb":       [64, 128, 256, 512, 1024],
    "channel":          ["B2B", "B2C"],
    "grade":            ["Grade A", "Grade B", "Grade C"],
    "generation":       (1, 30),
}


@st.cache_data(ttl=300, show_spinner=False)
def _derive_offer_defaults(gen: int, storage: int, channel: str,
                            horizon_months: int = 2,
                            decay_window_months: int | None = 6) -> dict:
    """Compute live defaults for the offer form.

    Reads features.parquet once per (gen, storage, channel) tuple; cached
    for 5 minutes so the form is fast on repeat interactions.
    """
    p = DATA_ROOT / "processed" / "features.parquet"
    if not p.exists():
        return dict(_FROZEN_DEFAULTS)

    df = load_dataframe(str(p))
    if df is None or df.empty:
        return dict(_FROZEN_DEFAULTS)

    df = df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    grade_col = "appearance" if "appearance" in df.columns else "grade"

    # --- market universe --------------------------------------------------
    last_date  = pd.Timestamp(df["sale_date"].max())
    cutoff_90d = last_date - pd.Timedelta(days=90)

    delivery_month = (last_date.to_period("M") + horizon_months).to_timestamp()
    delivery_month = delivery_month.strftime("%Y-%m-%d")

    storage_opts = sorted(df["storage_gb"].dropna().unique().tolist())
    channel_opts = sorted(df["customer_type"].dropna().astype(str).unique().tolist())
    grade_opts   = sorted(df[grade_col].dropna().astype(str).unique().tolist())
    gen_min      = int(df["generation"].min())
    gen_max      = int(df["generation"].max())

    # --- SKU-specific -----------------------------------------------------
    sku = df[
        (df["generation"] == gen)
        & (df["storage_gb"] == storage)
        & (df["customer_type"] == channel)
    ].copy()
    w90 = sku[sku["sale_date"] >= cutoff_90d]

    default_qty = {"Grade A": 100, "Grade B": 300, "Grade C": 600}

    # Cost basis — 90-day mean `total_cost` per grade, weighted by default mix
    cost_per_grade = {"Grade A": 0.0, "Grade B": 0.0, "Grade C": 0.0}
    if len(w90) and "total_cost" in w90.columns:
        means = w90.groupby(grade_col)["total_cost"].mean()
        cost_per_grade = {g: float(means.get(g, 0.0)) for g in default_qty}
        cost_basis = sum(default_qty[g] * cost_per_grade[g] for g in default_qty)
        cost_basis = float(cost_basis) if cost_basis > 0 else _FROZEN_DEFAULTS["cost_basis"]
    else:
        cost_basis = _FROZEN_DEFAULTS["cost_basis"]

    # Monthly decay — per-grade OLS over the last `decay_window_months`
    sku_last_month = sku["sale_date"].max().to_period("M")
    if decay_window_months is not None:
        window_start = (sku_last_month - (decay_window_months - 1)).to_timestamp()
    else:
        window_start = None

    decay_by_grade = {}
    for g in default_qty:
        sub = sku[sku[grade_col].astype(str) == g]
        if window_start is not None:
            sub = sub[sub["sale_date"] >= window_start]
        if sub.empty:
            decay_by_grade[g] = _FROZEN_DEFAULTS["monthly_decay"]
            continue

        monthly = (
            sub.groupby(sub["sale_date"].dt.to_period("M"))
               ["total_price"].median().sort_index()
        )
        if len(monthly) >= 4:
            x = np.arange(len(monthly), dtype=float)
            y = np.log(monthly.values)
            slope = float(np.polyfit(x, y, 1)[0])
            decay_by_grade[g] = 1.0 - float(np.exp(slope))
        else:
            decay_by_grade[g] = _FROZEN_DEFAULTS["monthly_decay"]

    weighted = sum(
        default_qty[g] * decay_by_grade[g] for g in default_qty
    ) / sum(default_qty.values())
    monthly_decay = float(weighted)

    return {
        "cost_basis":       cost_basis,
        "cost_per_grade":   cost_per_grade,
        "monthly_decay":    monthly_decay,
        "delivery_month":   delivery_month,
        "storage_gb":       storage_opts or _FROZEN_DEFAULTS["storage_gb"],
        "channel":          channel_opts or _FROZEN_DEFAULTS["channel"],
        "grade":            grade_opts   or _FROZEN_DEFAULTS["grade"],
        "generation":       (gen_min, gen_max),
        "decay_window":     decay_window_months,
    }


# =============================================================================
# Data helpers
# =============================================================================
def _predict_batch(payloads: list[dict]) -> list[dict]:
    r = requests.post(
        f"{API_URL}/predict/batch",
        json=payloads,
        timeout=max(TIMEOUT, 30),
    )
    r.raise_for_status()
    return r.json()


def _per_grade_history() -> pd.DataFrame | None:
    """Trailing 30d and 90d stats per (generation, grade, storage, channel)."""
    p = DATA_ROOT / "processed" / "features.parquet"
    if not p.exists():
        return None
    df = load_dataframe(str(p))
    if df is None or df.empty:
        return None

    df = df.copy()
    df["generation"] = df["generation"].astype(int)
    df["grade"] = df["grade"].astype(str)
    df["customer_type"] = df["customer_type"].astype(str)
    df["storage_gb"] = df["storage_gb"].astype(int)

    last = pd.Timestamp(df["sale_date"].max())
    cutoff_30 = last - pd.Timedelta(days=30)
    cutoff_90 = last - pd.Timedelta(days=90)

    def _agg(cutoff, name):
        sub = df.loc[df["sale_date"] >= cutoff]
        g = (
            sub.groupby(["generation", "grade", "storage_gb", "customer_type"])
               ["total_price"]
               .agg(["mean", "median", "size"])
               .reset_index()
        )
        return g.rename(columns={
            "mean":   f"recent_{name}_mean",
            "median": f"recent_{name}_median",
            "size":   f"recent_{name}_n",
        })

    g30 = _agg(cutoff_30, "30d")
    g90 = _agg(cutoff_90, "90d")
    merged = g30.merge(
        g90,
        on=["generation", "grade", "storage_gb", "customer_type"],
        how="outer",
    )
    merged.attrs["reference_last_sale_date"] = str(last.date())
    return merged


def _lookup_history(hist: pd.DataFrame | None, gen: int, grade: str,
                    storage: int, channel: str) -> dict:
    nan = {
        "recent_30d_mean":   float("nan"),
        "recent_30d_median": float("nan"),
        "recent_30d_n":      0,
        "recent_90d_mean":   float("nan"),
        "recent_90d_median": float("nan"),
        "recent_90d_n":      0,
    }
    if hist is None or hist.empty:
        return nan
    sel = (
        (hist["generation"] == gen)
        & (hist["grade"] == grade)
        & (hist["storage_gb"] == storage)
        & (hist["customer_type"] == channel)
    )
    rows = hist.loc[sel]
    if rows.empty:
        return nan
    r = rows.iloc[0]
    return {k: (float(r[k]) if k in r and pd.notna(r[k]) else nan[k])
            for k in nan}


# =============================================================================
# Core analysis
# =============================================================================
def analyse(gen: int, storage: int, channel: str, month: str,
            grades: list[dict], offer_total: float,
            monthly_decay: float = 0.012,
            cost_total: float = 0.0) -> dict:
    """Compute references, thresholds, grade-mix counteroffer, and verdict inputs."""
    payloads = [{
        "generation":    gen,
        "storage_gb":    storage,
        "grade":         g["grade"],
        "customer_type": channel,
        "month":         month,
    } for g in grades]

    responses = _predict_batch(payloads)
    hist = _per_grade_history()

    last_sale = pd.Timestamp(hist.attrs["reference_last_sale_date"]) if (
        hist is not None and hist.attrs.get("reference_last_sale_date")
    ) else pd.Timestamp.today().normalize()
    offer_ts = pd.Timestamp(month)
    months_forward = max(
        (offer_ts.year - last_sale.year) * 12
        + (offer_ts.month - last_sale.month),
        0,
    )

    rows = []
    for g, res in zip(grades, responses, strict=False):
        h = _lookup_history(hist, gen, g["grade"], storage, channel)

        model_unit     = res["price"]
        model_lo_unit  = res["lo"]
        model_hi_unit  = res["hi"]
        flagged        = bool(res.get("flagged_for_review", False))
        recent_actual  = res.get("recent_actual") or h["recent_30d_mean"]
        recent_90d_med = h["recent_90d_median"]

        if pd.notna(recent_90d_med):
            naive_unit = recent_90d_med * (1 - monthly_decay) ** months_forward
        else:
            naive_unit = float("nan")

        if flagged and pd.notna(recent_90d_med):
            review_unit  = recent_90d_med
            review_basis = "recent median (flagged)"
        else:
            review_unit  = model_unit
            review_basis = "routed model"

        rows.append({
            "grade":         g["grade"],
            "qty":           g["qty"],
            "family":        res["model"]["family"],
            "population":    res["model"]["population"],
            "channel_used":  res["model"].get("channel", "—"),
            "mae":           res["model"].get("mae"),
            "flagged":       flagged,
            "model_unit":    model_unit,
            "model_lo_unit": model_lo_unit,
            "model_hi_unit": model_hi_unit,
            "recent_unit":   recent_actual,
            "recent_90d_median_unit": recent_90d_med,
            "naive_unit":    naive_unit,
            "review_unit":   review_unit,
            "review_basis":  review_basis,
        })

    df = pd.DataFrame(rows)

    totals = {
        "qty":                     int(df["qty"].sum()),
        "recent_30d_total":        float((df["recent_unit"] * df["qty"]).sum()),
        "recent_90d_median_total": float((df["recent_90d_median_unit"] * df["qty"]).sum()),
        "naive_total":             float((df["naive_unit"] * df["qty"]).sum()),
        "model_total":             float((df["model_unit"] * df["qty"]).sum()),
        "model_lo_total":          float((df["model_lo_unit"] * df["qty"]).sum()),
        "model_hi_total":          float((df["model_hi_unit"] * df["qty"]).sum()),
        "review_adjusted_total":   float((df["review_unit"] * df["qty"]).sum()),
        "offer_total":             float(offer_total),
        "offer_per_unit":          float(offer_total / df["qty"].sum()),
        "months_forward":          months_forward,
        "monthly_decay":           monthly_decay,
        "cost_basis_eur":          float(cost_total),
    }

    fair = totals["review_adjusted_total"]
    totals["fair_value"] = fair

    if hist is not None:
        totals["reference_last_sale_date"] = hist.attrs.get("reference_last_sale_date", "n/a")
    else:
        totals["reference_last_sale_date"] = "n/a"

    # Grade-mix counteroffer
    df["grade_mix_unit"] = df.apply(
        lambda r: r["recent_90d_median_unit"]
        if pd.notna(r["recent_90d_median_unit"]) and r["grade"] != "Grade C"
        else r["review_unit"],
        axis=1,
    )
    df["grade_mix_subtotal"] = df["grade_mix_unit"] * df["qty"]
    totals["grade_mix_total"] = float(df["grade_mix_subtotal"].sum())

    return {"df": df, "totals": totals, "hist_available": hist is not None}


# =============================================================================
# Formatting helpers
# =============================================================================
def _fmt_eur(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"€{x:,.0f}"


def _fmt_eur2(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"€{x:,.2f}"


# =============================================================================
# Input: SKU selector + form
# =============================================================================
def _sku_selector() -> tuple[int, int, str, date, dict, int | None]:
    """SKU selector outside the form. Changes trigger reruns so derived
    defaults stay in sync with the selected SKU."""
    universe = _derive_offer_defaults(
        gen=NEPTUNE["generation"],
        storage=NEPTUNE["storage_gb"],
        channel=NEPTUNE["channel"],
    )

    c1, c2, c3, c4 = st.columns(4)

    gen_min, gen_max = universe["generation"]
    gen = c1.number_input(
        "Generation",
        min_value=int(gen_min), max_value=int(gen_max),
        value=int(NEPTUNE["generation"]),
        key="offer_gen",
    )
    storage = c2.selectbox(
        "Storage (GB)",
        options=universe["storage_gb"],
        index=(universe["storage_gb"].index(NEPTUNE["storage_gb"])
               if NEPTUNE["storage_gb"] in universe["storage_gb"] else 0),
        key="offer_storage",
    )
    channel = c3.selectbox(
        "Channel",
        options=universe["channel"],
        index=(universe["channel"].index(NEPTUNE["channel"])
               if NEPTUNE["channel"] in universe["channel"] else 0),
        key="offer_channel",
    )
    month = c4.date_input(
        "Delivery month",
        value=date.fromisoformat(universe["delivery_month"]),
        key="offer_month",
    )

    DECAY_WINDOWS = {
        "3 months":  3,
        "6 months":  6,
        "9 months":  9,
        "12 months": 12,
        "All":       None,
    }
    _wcol, _ = st.columns([1, 3])
    decay_window_label = _wcol.selectbox(
        "Decay window",
        options=list(DECAY_WINDOWS.keys()),
        index=list(DECAY_WINDOWS.keys()).index("6 months"),
        key="offer_decay_window",
        help=(
            "How many months of history to fit the naive-decay slope over. "
            "Shorter windows catch recent regime changes; longer windows "
            "smooth monthly noise. The dashboard default of 6 months matches "
            "the model's own `seg_slope_6m` time window."
        ),
    )
    decay_window_months = DECAY_WINDOWS[decay_window_label]

    base = _derive_offer_defaults(
        gen=int(gen), storage=int(storage), channel=channel,
        decay_window_months=decay_window_months,
    )

    sku_key = f"{gen}|{storage}|{channel}|{decay_window_label}"
    if st.session_state.get("_offer_sku") != sku_key:
        st.session_state["_offer_sku"] = sku_key
        st.session_state.pop("offer_cost_input",  None)
        st.session_state.pop("offer_decay_input", None)

    return int(gen), int(storage), channel, month, base, decay_window_months


def _inputs_form(gen: int, storage: int, channel: str,
                 month: date, base: dict) -> dict | None:
    """Submission form. SKU is selected outside; this handles everything
    else — quantities, offer price, cost basis, monthly decay."""
    with st.form("offer_inputs", clear_on_submit=False):
        st.markdown("**Quantity by grade:**")
        gA, gB, gC = st.columns(3)
        qA = gA.number_input("Grade A qty", 0, 100_000, 100, step=50)
        qB = gB.number_input("Grade B qty", 0, 100_000, 300, step=50)
        qC = gC.number_input("Grade C qty", 0, 100_000, 600, step=50)

        st.markdown("**Offer:**")
        c5, c6, c7 = st.columns(3)

        offer_total = c5.number_input(
            "Offer price (EUR total)",
            0.0, 100_000_000.0, 370_000.0, step=1000.0,
            help="Neptune's quoted total price for the bundle.",
        )

        cost_total = c6.number_input(
            "Cost basis (EUR total)",
            0.0, 100_000_000.0,
            value=float(base["cost_basis"]),
            step=1000.0,
            key="offer_cost_input",
            help=(
                f"Auto-computed: 90-day mean `total_cost` per grade for "
                f"Gen {gen} / {storage} GB / {channel}, weighted by the "
                f"offered quantity mix. Source: `data/processed/features.parquet`. "
                f"Override if the specific batch differs."
            ),
        )

        cost_per_grade = base.get("cost_per_grade", {})
        if cost_per_grade:
            c_a = cost_per_grade.get("Grade A", 0.0)
            c_b = cost_per_grade.get("Grade B", 0.0)
            c_c = cost_per_grade.get("Grade C", 0.0)
            st.caption(
                f"Per-grade means — Grade A €{c_a:.2f}/unit · "
                f"Grade B €{c_b:.2f}/unit · Grade C €{c_c:.2f}/unit "
                f"(auto-derived total €{base['cost_basis']:,.0f}, "
                f"currently set to €{cost_total:,.0f})"
            )

        monthly_decay = c7.number_input(
            "Assumed monthly decay (for the naive baseline)",
            min_value=0.0, max_value=0.05,
            value=float(base["monthly_decay"]),
            step=0.0001,
            format="%.4f",
            key="offer_decay_input",
            help=(
                f"Auto-computed: per-grade OLS on log monthly medians over "
                f"the last {base['decay_window'] or 'all'} months, "
                f"quantity-weighted. Currently ≈ "
                f"{base['monthly_decay']*100:.2f}%/mo for this SKU."
            ),
        )

        submitted = st.form_submit_button("Analyze offer", type="primary")

    if not submitted:
        return None

    grades = [g for g in [
        {"grade": "Grade A", "qty": int(qA)},
        {"grade": "Grade B", "qty": int(qB)},
        {"grade": "Grade C", "qty": int(qC)},
    ] if g["qty"] > 0]
    if not grades:
        st.warning("Total quantity is 0 — nothing to evaluate.")
        return None

    return {
        "gen": gen, "storage": int(storage), "channel": channel,
        "month": month.isoformat(), "grades": grades,
        "offer_total": float(offer_total),
        "cost_total": float(cost_total),
        "monthly_decay": float(monthly_decay),
    }


# =============================================================================
# Reference table
# =============================================================================
def _render_reference_table(totals: dict) -> None:
    ref_date = totals.get("reference_last_sale_date", "n/a")
    rows = [
        ("Recent 30d mean (weighted)", totals["recent_30d_total"],
         f"Trailing 30-day mean × offered qty, as of {ref_date}"),
        ("Recent 90d median (weighted)", totals["recent_90d_median_total"],
         f"Publicly defensible market number, as of {ref_date}"),
        ("Naive age-decay continuation", totals["naive_total"],
         f"Recent 90d median projected forward at "
         f"{totals['monthly_decay']*100:.1f}%/month over "
         f"{totals['months_forward']} month(s)"),
        ("Routed model total", totals["model_total"],
         f"Sum of October predictions × qty; conformal CI "
         f"{_fmt_eur(totals['model_lo_total'])}–{_fmt_eur(totals['model_hi_total'])}"),
        ("Review-adjusted fair value", totals["fair_value"],
         "Routed October model, but flagged grades priced at recent median"),
    ]
    df = pd.DataFrame(rows, columns=["Reference", "Total", "Basis"])
    df["Total"] = df["Total"].map(_fmt_eur)
    st.dataframe(df, use_container_width=True, hide_index=True)


# =============================================================================
# Recommendation (single source of truth)
# =============================================================================
def _render_engine_recommendation(df: pd.DataFrame, totals: dict,
                                  cost_total_eur: float) -> dict:
    """Render the policy-engine recommendation. Returns the `rec` dict so
    downstream sections (deal memo) can read the authoritative decision."""
    from src.offer.recommender import (
        generate_recommendation,
        render_recommendation,
    )

    per_grade = pd.DataFrame({
        "grade":             df["grade"],
        "qty":               df["qty"].astype(int),
        "model_point_eur":   df["model_unit"].astype(float),
        "recent_median_eur": df["recent_90d_median_unit"].astype(float),
        "status":            df["flagged"].map({True: "Review", False: "OK"}),
    })

    conformal_lo = float((df["model_lo_unit"] * df["qty"]).sum())
    conformal_hi = float((df["model_hi_unit"] * df["qty"]).sum())

    rec = generate_recommendation(
        offer_eur=totals["offer_total"],
        per_grade=per_grade,
        cost_total_eur=cost_total_eur,
        conformal_lo_eur=conformal_lo,
        conformal_hi_eur=conformal_hi,
    )

    st.markdown(render_recommendation(rec))

    with st.expander("Engine inputs (debug)", expanded=False):
        st.json({
            "offer_eur":        rec["offer_eur"],
            "cost_total_eur":   rec["cost_total_eur"],
            "fair_value_eur":   rec["fair_value_eur"],
            "floor_candidates": rec["floor_candidates"],
            "decision":         rec["decision"],
        })

    return rec


# =============================================================================
# Comparison chart
# =============================================================================
def _render_comparison_chart(totals: dict) -> None:
    """Portfolio valuation — references, decision boundaries, offer."""
    # Normalise cost basis under one key.
    if totals.get("cost_basis_eur") is None and totals.get("cost_total_eur") is not None:
        totals["cost_basis_eur"] = totals["cost_total_eur"]

    offer       = totals["offer_total"]
    fair        = totals["fair_value"]
    cost        = totals.get("cost_basis_eur") or 0.0
    naive       = totals["naive_total"]

    cost_safety = cost * 1.05
    floor_eur   = max(
        cost * 1.10,
        totals["recent_90d_median_total"] * 0.97,
        fair * 0.95,
    )
    accept_at   = fair * 1.00
    target_high = fair * 1.020

    chart_df = pd.DataFrame({
        "label": [
            "<b>Recent 30d<br>mean</b>",
            "<b>Recent 90d<br>median</b>",
            "<b>Naive<br>age-decay</b>",
            "<b>Routed<br>model</b>",
            "<b>Review-adjusted<br>fair</b>",
            "<b>Cost<br>basis</b>",
            "<b>Neptune's<br>offer</b>",
        ],
        "value": [
            totals["recent_30d_total"],
            totals["recent_90d_median_total"],
            naive,
            totals["model_total"],
            fair,
            cost,
            offer,
        ],
        "colour": [
            "#636EFA", "#EF553B", "#00CC96",
            "#AB63FA", "#FFA15A", "#19D3F3", "#FF6692",
        ],
    })

    y_min     = 0
    y_max     = chart_df["value"].max() * 1.10
    tick_step = 100_000
    tick_vals = list(range(0, int(y_max) + tick_step, tick_step))
    tick_text = [f"<b>€{v // 1000}K</b>" if v else "<b>€0</b>" for v in tick_vals]

    BOLD_FONT = "Arial Black, Helvetica, sans-serif"

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=chart_df["label"],
        y=chart_df["value"],
        marker=dict(color=chart_df["colour"], line=dict(color="white", width=1.5)),
        text=[f"<b>€{v:,.0f}</b>" for v in chart_df["value"]],
        textposition="inside",
        insidetextanchor="middle",
        textfont=dict(size=12, color="white", family=BOLD_FONT),
        cliponaxis=False,
        hovertemplate="<b>%x</b><br><b>€%{y:,.0f}</b><extra></extra>",
        showlegend=False,
    ))

    for value, colour in [
        (cost_safety, "#ea580c"),
        (floor_eur,   "#f59e0b"),
        (accept_at,   "#16a34a"),
        (target_high, "#0891b2"),
    ]:
        fig.add_hline(y=value, line=dict(color=colour, dash="dash", width=1.5))

    fig.add_hline(
        y=offer,
        line=dict(color="#0f172a", dash="dash", width=2.5),
        annotation_text=f"<b>OFFER  €{offer:,.0f}</b>",
        annotation_position="top right",
        annotation_font=dict(color="#0f172a", size=11.5, family=BOLD_FONT),
        annotation_bgcolor="rgba(255,255,255,0.96)",
        annotation_bordercolor="#0f172a",
        annotation_borderwidth=1.5,
        annotation_borderpad=4,
    )

    def _zone_range(name: str, lo: float, hi) -> str:
        if name == "Reject":
            return f"< €{hi:,.0f}"
        if name == "Above target":
            return f"> €{lo:,.0f}"
        return f"€{lo:,.0f} – €{hi:,.0f}"

    zones = [
        ("Reject",       "#dc2626", y_min,       cost_safety),
        ("Conditional",  "#ea580c", cost_safety, floor_eur),
        ("Counter",      "#f59e0b", floor_eur,   accept_at),
        ("Accept",       "#16a34a", accept_at,   target_high),
        ("Above target", "#0891b2", target_high, None),
    ]
    legend_html = "&nbsp;&nbsp;&nbsp;".join(
        f"<span style='color:{c};font-size:15px'>■</span>&nbsp;"
        f"<b style='color:#1f2937;font-size:11px'>{n}</b>&nbsp;"
        f"<b style='color:#64748b;font-size:10px'>{_zone_range(n, lo, hi)}</b>"
        for n, c, lo, hi in zones
    )
    fig.add_annotation(
        xref="paper", yref="paper",
        x=0.5, y=-0.16,
        text=legend_html,
        showarrow=False,
        xanchor="center", yanchor="top", align="center",
        font=dict(size=10.5, family=BOLD_FONT),
    )

    fig.update_layout(
        height=680,
        title=dict(
            text="<b>Neptune portfolio valuation — references and decision boundaries</b>",
            x=0.02, xanchor="left",
            font=dict(size=15, family=BOLD_FONT, color="#1f2937"),
        ),
        xaxis=dict(
            title="", tickangle=0,
            tickfont=dict(size=11, family=BOLD_FONT, color="#1f2937"),
            showgrid=False,
        ),
        yaxis=dict(
            title=dict(text="<b>Portfolio total (EUR)</b>",
                       font=dict(size=12, family=BOLD_FONT, color="#1f2937")),
            range=[y_min, y_max],
            tickvals=tick_vals, ticktext=tick_text,
            tickfont=dict(size=11, family=BOLD_FONT, color="#1f2937"),
            gridcolor="#e5e7eb", gridwidth=1, griddash="dot",
            zeroline=False,
        ),
        margin=dict(l=80, r=60, t=80, b=130),
        bargap=0.35,
        plot_bgcolor="white",
        showlegend=False,
        font=dict(family=BOLD_FONT),
    )

    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# Grade breakdown — table + chart + metadata
# =============================================================================
def _render_grade_breakdown_table(df: pd.DataFrame, totals: dict) -> None:
    """Primary grade comparison — the essential columns only."""
    view = df[["grade", "qty", "model_unit",
               "recent_90d_median_unit", "review_unit"]].copy()
    view["offer_unit"] = totals["offer_per_unit"]
    view["delta_vs_review"] = view["offer_unit"] - view["review_unit"]
    view["position"] = view["delta_vs_review"].apply(
        lambda d: "🟢 Above fair" if d >= 0 else "🔴 Below fair"
    )

    view = view.rename(columns={
        "grade":                  "Grade",
        "qty":                    "Qty",
        "model_unit":             "Model unit",
        "recent_90d_median_unit": "Recent 90d median",
        "review_unit":            "Review-adj unit",
        "offer_unit":             "Offer unit",
        "delta_vs_review":        "Δ vs fair",
        "position":               "Position",
    })

    st.dataframe(
        view.style.format({
            "Model unit":         "€{:.2f}",
            "Recent 90d median":  "€{:.2f}",
            "Review-adj unit":    "€{:.2f}",
            "Offer unit":         "€{:.2f}",
            "Δ vs fair":          "{:+.2f}",
        }, na_rep="—"),
        use_container_width=True,
        hide_index=True,
    )


def _render_grade_breakdown_chart(df: pd.DataFrame, totals: dict) -> None:
    """Three bars per grade + offer reference line + delta chips."""
    BOLD_FONT = "Arial Black, Helvetica, sans-serif"

    view = df[["grade", "review_unit",
               "recent_90d_median_unit", "model_unit"]].copy()
    view["offer_unit"] = totals["offer_per_unit"]
    view = view.sort_values("grade")

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Review-adjusted",
        x=view["grade"], y=view["review_unit"],
        marker_color="#2f7db8",
        text=[f"<b>€{v:,.0f}</b>" for v in view["review_unit"]],
        textposition="outside",
        textfont=dict(color="#2f7db8", size=11, family=BOLD_FONT),
        cliponaxis=False,
    ))
    fig.add_trace(go.Bar(
        name="Recent 90d median",
        x=view["grade"], y=view["recent_90d_median_unit"],
        marker_color="#94a3b8",
        text=[f"<b>€{v:,.0f}</b>" for v in view["recent_90d_median_unit"]],
        textposition="outside",
        textfont=dict(color="#64748b", size=11, family=BOLD_FONT),
        cliponaxis=False,
    ))
    fig.add_trace(go.Bar(
        name="Offer (flat)",
        x=view["grade"], y=view["offer_unit"],
        marker_color="#d68a36",
        text=[f"<b>€{v:,.0f}</b>" for v in view["offer_unit"]],
        textposition="outside",
        textfont=dict(color="#d68a36", size=11, family=BOLD_FONT),
        cliponaxis=False,
    ))

    # Delta chips
    for _, r in view.iterrows():
        delta  = r["offer_unit"] - r["review_unit"]
        colour = "#16a34a" if delta >= 0 else "#dc2626"
        sign   = "+" if delta >= 0 else "−"
        fig.add_annotation(
            x=r["grade"],
            y=max(r["review_unit"], r["recent_90d_median_unit"],
                  r["offer_unit"]) * 1.08,
            text=f"<b>{sign}€{abs(delta):,.0f}</b>",
            showarrow=False,
            xanchor="center", yanchor="bottom",
            font=dict(color=colour, size=11, family=BOLD_FONT),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor=colour, borderwidth=1, borderpad=2,
        )

    y_max = view[["review_unit", "recent_90d_median_unit",
                  "offer_unit"]].max().max() * 1.25

    fig.update_layout(
        height=420,
        barmode="group",
        bargap=0.20,
        bargroupgap=0.08,
        yaxis=dict(
            title=dict(text="<b>Unit price (EUR)</b>",
                       font=dict(size=12, family=BOLD_FONT, color="#1f2937")),
            range=[0, y_max],
            tickfont=dict(size=10, family=BOLD_FONT, color="#1f2937"),
            gridcolor="#e5e7eb", griddash="dot", zeroline=False,
        ),
        xaxis=dict(
            title="",
            tickfont=dict(size=12, family=BOLD_FONT, color="#1f2937"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=-0.22,
            xanchor="center", x=0.5,
            font=dict(size=11, family=BOLD_FONT),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#e5e7eb", borderwidth=1,
        ),
        margin=dict(l=70, r=40, t=40, b=90),
        plot_bgcolor="white",
        font=dict(family=BOLD_FONT),
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_grade_metadata(df: pd.DataFrame) -> None:
    """Technical metadata — which model served which grade."""
    with st.expander("Which model served each grade?", expanded=False):
        view = df[["grade", "family", "population",
                   "channel_used", "mae", "flagged"]].copy()
        view = view.rename(columns={
            "grade":        "Grade",
            "family":       "Family",
            "population":   "Population",
            "channel_used": "Channel",
            "mae":          "Model MAE",
            "flagged":      "Flagged for review",
        })
        st.dataframe(
            view.style.format({"Model MAE": "€{:.2f}"}, na_rep="—"),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "The routed model for each grade comes from the routing table. "
            "`Model MAE` is the mean absolute error on that model's own "
            "held-out backtest rows — lower is better. `Flagged for review` "
            "means the model's prediction diverged from recent actuals by "
            "more than 15%. Model files live at "
            "`models/store_v2/<population>__<channel>__<family>.joblib`."
        )


def _render_grade_breakdown(df: pd.DataFrame, totals: dict) -> None:
    """Grade-by-grade breakdown: table, chart, and metadata."""
    st.caption(
        "How each grade contributes to the bundle, valued three ways: "
        "**model** (the routed forecast), **market** (recent 90-day median), "
        "and **the flat offer**. The Δ column shows whether the offer "
        "underpays or overpays each grade."
    )
    _render_grade_breakdown_table(df, totals)
    _render_grade_breakdown_chart(df, totals)
    _render_grade_metadata(df)


# =============================================================================
# Grade-mix counteroffer
# =============================================================================
def _render_grade_mix(df: pd.DataFrame, totals: dict) -> None:
    st.markdown(
        f"**Grade-mix counteroffer:** "
        f"{_fmt_eur(totals['grade_mix_total'])} "
        f"({_fmt_eur(totals['grade_mix_total']/totals['qty'])}/unit)"
    )
    st.caption(
        "Accepts Grade A and Grade B at their recent 90-day median, and "
        "Grade C at the review-adjusted price. Same unit count as the "
        "original offer — only the price basis changes."
    )
    mix = df[["grade", "qty", "recent_90d_median_unit",
              "review_unit", "grade_mix_unit", "grade_mix_subtotal"]].copy()
    mix = mix.rename(columns={
        "grade":                     "Grade",
        "qty":                       "Qty",
        "recent_90d_median_unit":    "Recent 90d median",
        "review_unit":               "Review-adj",
        "grade_mix_unit":            "Mix unit",
        "grade_mix_subtotal":        "Mix subtotal",
    })
    st.dataframe(
        mix.style.format({
            "Recent 90d median": "€{:.2f}",
            "Review-adj":        "€{:.2f}",
            "Mix unit":          "€{:.2f}",
            "Mix subtotal":      "€{:,.2f}",
        }, na_rep="—"),
        use_container_width=True,
    )


# =============================================================================
# Deal memo — driven by the engine's decision
# =============================================================================
def _render_deal_memo(totals: dict, df: pd.DataFrame, rec: dict) -> None:
    offer      = totals["offer_total"]
    fair       = totals["fair_value"]
    gap        = offer - fair
    gap_pct    = (offer / fair - 1) * 100 if fair else 0.0
    flagged    = df.loc[df["flagged"], "grade"].tolist()
    decision   = rec["decision"]
    floor_eur  = rec["floor_eur"]
    counter_lo = rec["counter_low_eur"]
    counter_hi = rec["counter_high_eur"]

    memo = f"""Deal memo — Neptune bulk offer

Bundle:            {totals['qty']:,} units
Grades:            {', '.join(f"{r['qty']} {r['grade']}" for _, r in df.iterrows())}
Offer total:       {_fmt_eur(offer)}
Offer per unit:    {_fmt_eur2(totals['offer_per_unit'])}

Reference prices
  Recent 30d mean (weighted):          {_fmt_eur(totals['recent_30d_total'])}
  Recent 90d median (weighted):        {_fmt_eur(totals['recent_90d_median_total'])}
  Naive age-decay continuation:        {_fmt_eur(totals['naive_total'])}
  Routed model total:                  {_fmt_eur(totals['model_total'])}
    Conformal interval:                {_fmt_eur(totals['model_lo_total'])} – {_fmt_eur(totals['model_hi_total'])}
  Review-adjusted fair value:          {_fmt_eur(fair)}

Gap to fair value: {_fmt_eur(gap)} ({gap_pct:+.1f}%)

Decision:          {decision}
  Floor:           {_fmt_eur(floor_eur)}  (binding: {rec['floor_binding']})
  Counter range:   {_fmt_eur(counter_lo)} – {_fmt_eur(counter_hi)}

Flagged grades: {', '.join(flagged) if flagged else 'none'}
"""

    if decision == "COUNTER":
        memo += f"""
Recommended action:
  1. Counter at {_fmt_eur(counter_lo)} – {_fmt_eur(counter_hi)}.
     Anchor on the recent 90d median ({_fmt_eur(totals['recent_90d_median_total'])})
     as a factual statement of market price.
  2. Accept no lower than {_fmt_eur(floor_eur)}.
"""
    elif decision == "CONDITIONAL":
        memo += f"""
Recommended action:
  1. Reject unless a strategic condition applies (repeat volume, cash
     pressure, or explicit transfer of Gen 11 price-decline risk).
  2. Minimum defensible price: {_fmt_eur(floor_eur)}.
  3. Counter at {_fmt_eur(counter_lo)} – {_fmt_eur(counter_hi)}.
"""
    elif decision == "REJECT":
        memo += f"""
Recommended action:
  1. Reject {_fmt_eur(offer)} — below the cost-safety line.
  2. Counter at {_fmt_eur(counter_lo)} – {_fmt_eur(counter_hi)}.
  3. Do not accept below {_fmt_eur(floor_eur)} under any circumstances.
"""
    else:  # ACCEPT
        memo += f"""
Recommended action:
  Accept. Offer clears fair value by {_fmt_eur(offer - fair)}.
"""

    st.text_area("Deal memo (copy into your email)", memo, height=420)


# =============================================================================
# Main render
# =============================================================================
def render() -> None:
    st.header("Offer Evaluation")
    st.caption(
        "Task 2 — evaluate whether to accept a bulk offer. References and "
        "thresholds are computed live from the production model and the "
        "recent actuals in `features.parquet`."
    )

    with st.expander("How to read this page", expanded=False):
        st.markdown(
            "The page evaluates a **bulk offer** against five independent "
            "reference prices and derives a recommendation from the "
            "`src.offer.recommender` policy engine.\n\n"
            "**References** (from cheapest to most expensive way of "
            "valuing the bundle):\n"
            "- *Recent 30d mean* — trailing 30-day average × offered qty\n"
            "- *Recent 90d median* — trailing 90-day median × offered qty\n"
            "- *Naive age-decay* — 90d median projected forward at the "
            "segment's own decay rate\n"
            "- *Routed model* — sum of the model's October predictions "
            "per grade\n"
            "- *Review-adjusted fair* — routed model, but flagged grades "
            "priced at the recent median instead\n\n"
            "**Decision boundaries** (drawn as dashed lines on the "
            "comparison chart):\n"
            "- *Cost safety* — below this, accepting destroys value\n"
            "- *Floor* — the max of three constraints (cost × 1.10, recent "
            "× 0.97, fair × 0.95); the binding one is reported\n"
            "- *Accept at* — fair value; at or above this, the offer clears\n"
            "- *Target high* — above this, the offer is strongly favourable\n\n"
            "**Verdict** — ACCEPT / COUNTER / CONDITIONAL / REJECT, "
            "determined by the recommendation engine and shown in the "
            "*Recommendation* section below."
        )

    # ---------------------------------------------------------------------
    # Inputs
    # ---------------------------------------------------------------------
    with st.expander("Offer details", expanded=True):
        st.markdown("**SKU**")
        gen, storage, channel, month, base, decay_window_months = _sku_selector()

        st.caption(
            f"Derived defaults for this SKU "
            f"(decay window: {decay_window_months or 'all'} months) — "
            f"cost basis {_fmt_eur(base['cost_basis'])}, monthly decay "
            f"{base['monthly_decay']*100:.2f}%/mo."
        )
        st.markdown("---")
        params = _inputs_form(gen, storage, channel, month, base)

    if params is None:
        st.info("Fill in the form and click **Analyze offer** to see the analysis.")
        return

    # ---------------------------------------------------------------------
    # Run analysis
    # ---------------------------------------------------------------------
    try:
        result = analyse(
            gen=params["gen"],
            storage=params["storage"],
            channel=params["channel"],
            month=params["month"],
            grades=params["grades"],
            offer_total=params["offer_total"],
            monthly_decay=params["monthly_decay"],
            cost_total=params["cost_total"],
        )
    except Exception as e:
        st.error(f"Analysis failed: {e}")
        return

    df, totals = result["df"], result["totals"]

    if not result["hist_available"]:
        st.warning(
            "Historical data (`data/processed/features.parquet`) not available. "
            "Reference prices that depend on history will be `—`. "
            "Run `make pipeline` on the host to generate it."
        )

    # Cost basis flows through for the chart
    totals["cost_basis_eur"] = float(params["cost_total"])

    # ---------------------------------------------------------------------
    # Reference table
    # ---------------------------------------------------------------------
    st.subheader("Reference prices")
    _render_reference_table(totals)

    # ---------------------------------------------------------------------
    # Comparison chart
    # ---------------------------------------------------------------------
    st.subheader("Comparison")
    _render_comparison_chart(totals)

    # ---------------------------------------------------------------------
    # Recommendation — single source of truth for the verdict
    # ---------------------------------------------------------------------
    st.subheader("Recommendation")
    rec = _render_engine_recommendation(df, totals, params["cost_total"])

    # ---------------------------------------------------------------------
    # Headline metrics
    # ---------------------------------------------------------------------
    st.subheader("Headline")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Fair value",
        _fmt_eur(totals["fair_value"]),
        help=(
            "**Review-adjusted fair value.** The routed model's October "
            "predictions for each grade, with flagged grades priced at the "
            "recent 90-day median instead. This is the number we negotiate "
            "against."
        ),
    )
    c2.metric(
        "Offer",
        _fmt_eur(totals["offer_total"]),
        help="The total price on the offer.",
    )
    c3.metric(
        "Gap to fair",
        _fmt_eur(totals["offer_total"] - totals["fair_value"]),
        delta=f"{(totals['offer_total'] / totals['fair_value'] - 1) * 100:+.1f}%",
        delta_color="inverse",
        help="Offer minus fair value. Negative = offer is below fair value.",
    )

    weighted_fair_per_unit = totals["fair_value"] / totals["qty"]
    per_unit_delta = totals["offer_per_unit"] - weighted_fair_per_unit

    c4, c5 = st.columns(2)
    c4.metric(
        "Offer per unit (flat)",
        _fmt_eur2(totals["offer_per_unit"]),
        help="The customer's single flat rate, applied to every grade.",
    )
    c5.metric(
        "Fair value per unit (weighted)",
        _fmt_eur2(weighted_fair_per_unit),
        delta=_fmt_eur2(per_unit_delta),
        delta_color="inverse",
        help="Grade-specific valuation, weighted by the offer's quantity mix.",
    )

    # ---------------------------------------------------------------------
    # Grade breakdown
    # ---------------------------------------------------------------------
    st.subheader("Grade breakdown")
    _render_grade_breakdown(df, totals)

    # ---------------------------------------------------------------------
    # Grade-mix counteroffer
    # ---------------------------------------------------------------------
    st.subheader("Grade-mix counteroffer")
    _render_grade_mix(df, totals)

    # ---------------------------------------------------------------------
    # Deal memo
    # ---------------------------------------------------------------------
    st.subheader("Deal memo")
    _render_deal_memo(totals, df, rec)

    st.caption(
        "All reference prices are computed on-the-fly from the current "
        "production model and the local `features.parquet`. The "
        "recommendation engine is the single source of truth for the "
        "verdict; every other section is context."
    )
