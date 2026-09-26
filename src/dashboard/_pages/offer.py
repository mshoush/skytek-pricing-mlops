# """Offer evaluation page (Task 2) — dynamic reference-based negotiation analysis.

# Computes five reference prices for the offered bundle:

#     recent_30d_mean       — trailing 30-day mean, weighted by offered quantity
#     recent_90d_median     — trailing 90-day median, the "publicly defensible" number
#     naive_decay           — recent median projected forward at monthly decay
#     routed_model          — batch prediction total (with conformal CI)
#     review_adjusted_fair  — routed model, but grades flagged for review are priced
#                             at the recent median instead

# From these it derives:
#     target_low, target_high   — recommended counter range
#     accept_floor              — lowest acceptable without strategic justification
#     walk_away                 — below this, reject

# Plus a grade-mix counteroffer, a strategic-justification checklist, and a
# copy-ready deal memo. Every threshold is computed from the model's
# predictions plus the historical data — no hardcoded numbers.
# """
# from __future__ import annotations

# from datetime import date

# import pandas as pd
# import plotly.graph_objects as go
# import requests
# import streamlit as st
# from lib import API_URL, DATA_ROOT, TIMEOUT, load_dataframe

# # ---- scenario defaults -----------------------------------------------------
# NEPTUNE = {
#     "customer": "Neptune",
#     "generation": 11,
#     "storage_gb": 128,
#     "channel": "B2B",
#     "month": "2026-10-01",
#     "offer_total_eur": 370_000,
#     "grades": [
#         {"grade": "Grade A", "qty": 100},
#         {"grade": "Grade B", "qty": 300},
#         {"grade": "Grade C", "qty": 600},
#     ],
# }

# # Fraction of fair value for each dynamic threshold. These mirror the
# # reasoning in the recommendation doc: target slightly below fair value,
# # accept-down-to ~5% below, walk-away anchored on the naive number.
# THRESHOLDS = {
#     "target_low_pct":  0.988,
#     "target_high_pct": 1.020,
#     "accept_floor_pct": 0.950,
#     "grade_mix_floor_pct": 0.930,
# }


# # ---- data helpers ---------------------------------------------------------
# def _predict_batch(payloads: list[dict]) -> list[dict]:
#     r = requests.post(
#         f"{API_URL}/predict/batch",
#         json=payloads,
#         timeout=max(TIMEOUT, 30),
#     )
#     r.raise_for_status()
#     return r.json()


# def _per_grade_history() -> pd.DataFrame | None:
#     """Trailing 30d and 90d stats per (generation, grade, storage_gb, customer_type)."""
#     p = DATA_ROOT / "processed" / "features.parquet"
#     if not p.exists():
#         return None
#     df = load_dataframe(str(p))
#     if df is None or df.empty:
#         return None

#     df = df.copy()
#     df["generation"] = df["generation"].astype(int)
#     df["grade"] = df["grade"].astype(str)
#     df["customer_type"] = df["customer_type"].astype(str)
#     df["storage_gb"] = df["storage_gb"].astype(int)

#     last = pd.Timestamp(df["sale_date"].max())
#     cutoff_30 = last - pd.Timedelta(days=30)
#     cutoff_90 = last - pd.Timedelta(days=90)

#     def _agg(cutoff, name):
#         sub = df.loc[df["sale_date"] >= cutoff]
#         g = (
#             sub.groupby(["generation", "grade", "storage_gb", "customer_type"])
#                ["total_price"]
#                .agg(["mean", "median", "size"])
#                .reset_index()
#         )
#         g = g.rename(columns={
#             "mean":   f"recent_{name}_mean",
#             "median": f"recent_{name}_median",
#             "size":   f"recent_{name}_n",
#         })
#         return g

#     g30 = _agg(cutoff_30, "30d")
#     g90 = _agg(cutoff_90, "90d")
#     merged = g30.merge(
#         g90,
#         on=["generation", "grade", "storage_gb", "customer_type"],
#         how="outer",
#     )
#     merged.attrs["reference_last_sale_date"] = str(last.date())
#     return merged


# def _lookup_history(hist: pd.DataFrame | None, gen: int, grade: str,
#                     storage: int, channel: str) -> dict:
#     """Return 30d/90d stats for one segment, or NaNs."""
#     nan = {
#         "recent_30d_mean":   float("nan"),
#         "recent_30d_median": float("nan"),
#         "recent_30d_n":      0,
#         "recent_90d_mean":   float("nan"),
#         "recent_90d_median": float("nan"),
#         "recent_90d_n":      0,
#     }
#     if hist is None or hist.empty:
#         return nan
#     sel = (
#         (hist["generation"] == gen)
#         & (hist["grade"] == grade)
#         & (hist["storage_gb"] == storage)
#         & (hist["customer_type"] == channel)
#     )
#     rows = hist.loc[sel]
#     if rows.empty:
#         return nan
#     r = rows.iloc[0]
#     return {k: (float(r[k]) if k in r and pd.notna(r[k]) else nan[k])
#             for k in nan}


# # ---- core analysis --------------------------------------------------------
# def analyse(gen: int, storage: int, channel: str, month: str,
#             grades: list[dict], offer_total: float,
#             monthly_decay: float = 0.012) -> dict:
#     """Compute references, thresholds, grade-mix counteroffer, and verdict inputs."""
#     # Batch predictions (also returns the model's recent_actual per grade)
#     payloads = [{
#         "generation":    gen,
#         "storage_gb":    storage,
#         "grade":         g["grade"],
#         "customer_type": channel,
#         "month":         month,
#     } for g in grades]

#     responses = _predict_batch(payloads)
#     hist = _per_grade_history()

#     # Months between the last known sale and the offer month
#     last_sale = pd.Timestamp(hist.attrs["reference_last_sale_date"]) if (
#         hist is not None and hist.attrs.get("reference_last_sale_date")
#     ) else pd.Timestamp.today().normalize()
#     offer_ts = pd.Timestamp(month)
#     months_forward = max(
#         (offer_ts.year - last_sale.year) * 12
#         + (offer_ts.month - last_sale.month),
#         0,
#     )

#     rows = []
#     for g, res in zip(grades, responses, strict=False):
#         h = _lookup_history(hist, gen, g["grade"], storage, channel)

#         model_unit       = res["price"]
#         model_lo_unit    = res["lo"]
#         model_hi_unit    = res["hi"]
#         flagged          = bool(res.get("flagged_for_review", False))
#         recent_actual    = res.get("recent_actual") or h["recent_30d_mean"]
#         recent_90d_med   = h["recent_90d_median"]

#         # Naive age-decay: recent 90d median projected forward
#         if pd.notna(recent_90d_med):
#             naive_unit = recent_90d_med * (1 - monthly_decay) ** months_forward
#         else:
#             naive_unit = float("nan")

#         # Review-adjusted unit: routed model, unless flagged → use recent median
#         if flagged and pd.notna(recent_90d_med):
#             review_unit = recent_90d_med
#             review_basis = "recent median (flagged)"
#         else:
#             review_unit = model_unit
#             review_basis = "routed model"

#         rows.append({
#             "grade":         g["grade"],
#             "qty":           g["qty"],
#             "family":        res["model"]["family"],
#             "population":    res["model"]["population"],
#             "flagged":       flagged,
#             "model_unit":    model_unit,
#             "model_lo_unit": model_lo_unit,
#             "model_hi_unit": model_hi_unit,
#             "recent_unit":   recent_actual,
#             "recent_90d_median_unit": recent_90d_med,
#             "naive_unit":    naive_unit,
#             "review_unit":   review_unit,
#             "review_basis":  review_basis,
#         })

#     df = pd.DataFrame(rows)

#     # ---- bundle totals ---------------------------------------------------
#     totals = {
#         "qty":                 int(df["qty"].sum()),
#         "recent_30d_total":    float((df["recent_unit"] * df["qty"]).sum()),
#         "recent_90d_median_total":
#             float((df["recent_90d_median_unit"] * df["qty"]).sum()),
#         "naive_total":         float((df["naive_unit"] * df["qty"]).sum()),
#         "model_total":         float((df["model_unit"] * df["qty"]).sum()),
#         "model_lo_total":      float((df["model_lo_unit"] * df["qty"]).sum()),
#         "model_hi_total":      float((df["model_hi_unit"] * df["qty"]).sum()),
#         "review_adjusted_total":
#             float((df["review_unit"] * df["qty"]).sum()),
#         "offer_total":         float(offer_total),
#         "offer_per_unit":      float(offer_total / df["qty"].sum()),
#         "months_forward":      months_forward,
#         "monthly_decay":       monthly_decay,
#     }

#     # ---- dynamic thresholds ----------------------------------------------
#     fair = totals["review_adjusted_total"]
#     totals["fair_value"] = fair
#     totals["target_low"]  = fair * THRESHOLDS["target_low_pct"]
#     totals["target_high"] = fair * THRESHOLDS["target_high_pct"]
#     totals["accept_floor"] = fair * THRESHOLDS["accept_floor_pct"]
#     totals["walk_away"]    = totals["naive_total"] * 1
#     totals["grade_mix_floor"] = fair * THRESHOLDS["grade_mix_floor_pct"]

#     totals["gap_to_fair"]      = totals["offer_total"] - fair
#     totals["gap_to_fair_pct"]  = (totals["gap_to_fair"] / fair * 100) if fair else 0.0
#     totals["gap_to_target_low"] = totals["offer_total"] - totals["target_low"]

#     # ---- verdict ---------------------------------------------------------
#     offer = totals["offer_total"]
#     if offer >= totals["target_high"]:
#         verdict = "accept_strong"
#     elif offer >= totals["target_low"]:
#         verdict = "accept_in_target"
#     elif offer >= totals["accept_floor"]:
#         verdict = "negotiate"
#     elif offer >= totals["grade_mix_floor"]:
#         verdict = "grade_mix"
#     else:
#         verdict = "reject"
#     totals["verdict"] = verdict
#     if hist is not None:
#         totals["reference_last_sale_date"] = hist.attrs.get(
#             "reference_last_sale_date", "n/a"
#         )
#     else:
#         totals["reference_last_sale_date"] = "n/a"

#     # ---- grade-mix counteroffer ------------------------------------------
#     # Grade-mix alternative: accept A and B at recent median, offer C at
#     # review-adjusted (which for flagged grades is already the median).
#     df["grade_mix_unit"] = df.apply(
#         lambda r: r["recent_90d_median_unit"]
#         if pd.notna(r["recent_90d_median_unit"]) and r["grade"] != "Grade C"
#         else r["review_unit"],
#         axis=1,
#     )
#     df["grade_mix_subtotal"] = df["grade_mix_unit"] * df["qty"]
#     totals["grade_mix_total"] = float(df["grade_mix_subtotal"].sum())

#     return {"df": df, "totals": totals, "hist_available": hist is not None}


# # ---- UI ------------------------------------------------------------------
# def _fmt_eur(x: float | None) -> str:
#     if x is None or pd.isna(x):
#         return "—"
#     return f"€{x:,.0f}"


# def _fmt_eur2(x: float | None) -> str:
#     if x is None or pd.isna(x):
#         return "—"
#     return f"€{x:,.2f}"


# def _inputs_form() -> dict | None:
#     with st.form("offer_inputs", clear_on_submit=False):
#         c1, c2, c3, c4 = st.columns(4)
#         gen     = c1.number_input("Generation", 1, 30, NEPTUNE["generation"])
#         storage = c2.selectbox(
#             "Storage (GB)",
#             [64, 128, 256, 512, 1024],
#             index=[64, 128, 256, 512, 1024].index(NEPTUNE["storage_gb"]),
#         )
#         channel = c3.selectbox(
#             "Channel", ["B2B", "B2C"],
#             index=["B2B", "B2C"].index(NEPTUNE["channel"]),
#         )
#         month = c4.date_input("Delivery month", value=date(2026, 10, 1))

#         st.markdown("**Quantity by grade:**")
#         gA, gB, gC = st.columns(3)
#         qA = gA.number_input("Grade A qty", 0, 100_000, 100, step=50)
#         qB = gB.number_input("Grade B qty", 0, 100_000, 300, step=50)
#         qC = gC.number_input("Grade C qty", 0, 100_000, 600, step=50)

#         st.markdown("**Offer:**")
#         c5, c6 = st.columns(2)
#         offer_total = c5.number_input(
#             "Offer price (EUR total)", 0.0, 100_000_000.0,
#             float(NEPTUNE["offer_total_eur"]), step=1000.0,
#         )
#         monthly_decay = c6.number_input(
#             "Assumed monthly decay (for the naive baseline)",
#             0.0, 0.05, 0.012, step=0.001, format="%.3f",
#             help="Fraction of price lost per month. Used only for the "
#                  "'naive age-decay continuation' reference.",
#         )

#         submitted = st.form_submit_button("Analyze offer", type="primary")

#     if not submitted:
#         return None

#     grades = [g for g in [
#         {"grade": "Grade A", "qty": int(qA)},
#         {"grade": "Grade B", "qty": int(qB)},
#         {"grade": "Grade C", "qty": int(qC)},
#     ] if g["qty"] > 0]
#     if not grades:
#         st.warning("Total quantity is 0 — nothing to evaluate.")
#         return None

#     return {
#         "gen": gen, "storage": int(storage), "channel": channel,
#         "month": month.isoformat(), "grades": grades,
#         "offer_total": float(offer_total),
#         "monthly_decay": float(monthly_decay),
#     }


# def _render_verdict(totals: dict) -> None:
#     offer = totals["offer_total"]
#     v = totals["verdict"]

#     if v == "accept_strong":
#         st.success(
#             f"**Accept.** Offer of {_fmt_eur(offer)} exceeds the recommended "
#             f"target range ({_fmt_eur(totals['target_low'])}–"
#             f"{_fmt_eur(totals['target_high'])})."
#         )
#     elif v == "accept_in_target":
#         st.success(
#             f"**Accept.** Offer of {_fmt_eur(offer)} sits inside the "
#             f"recommended target range "
#             f"({_fmt_eur(totals['target_low'])}–"
#             f"{_fmt_eur(totals['target_high'])})."
#         )
#     elif v == "negotiate":
#         st.warning(
#             f"**Negotiate.** Offer of {_fmt_eur(offer)} is below the target "
#             f"low of {_fmt_eur(totals['target_low'])} but above the accept "
#             f"floor of {_fmt_eur(totals['accept_floor'])}. "
#             f"Target {_fmt_eur(totals['target_low'])}–"
#             f"{_fmt_eur(totals['target_high'])}."
#         )
#     elif v == "grade_mix":
#         st.warning(
#             f"**Grade-mix counter.** Offer of {_fmt_eur(offer)} is below the "
#             f"accept floor of {_fmt_eur(totals['accept_floor'])}. "
#             f"Propose the grade-mix alternative at "
#             f"{_fmt_eur(totals['grade_mix_total'])} — accept A/B at recent "
#             f"median, offer C at review-adjusted price. Same unit count."
#         )
#     else:
#         st.error(
#             f"**Reject.** Offer of {_fmt_eur(offer)} is below the walk-away "
#             f"floor of {_fmt_eur(totals['walk_away'])}. Counter at "
#             f"{_fmt_eur(totals['target_low'])}–{_fmt_eur(totals['target_high'])}."
#         )


# def _render_reference_table(totals: dict) -> None:
#     ref_date = totals.get("reference_last_sale_date", "n/a")
#     rows = [
#         ("Recent 30d mean (weighted)", totals["recent_30d_total"],
#          f"Trailing 30-day mean × offered qty, as of {ref_date}"),
#         ("Recent 90d median (weighted)", totals["recent_90d_median_total"],
#          f"Publicly defensible market number, as of {ref_date}"),
#         ("Naive age-decay continuation", totals["naive_total"],
#          f"Recent 90d median projected forward at "
#          f"{totals['monthly_decay']*100:.1f}%/month over "
#          f"{totals['months_forward']} month(s)"),
#         ("Routed model total", totals["model_total"],
#          f"Sum of October predictions × qty; CI "
#          f"{_fmt_eur(totals['model_lo_total'])}–{_fmt_eur(totals['model_hi_total'])}"),
#         ("Review-adjusted fair value", totals["fair_value"],
#          "Routed October model, but flagged grades priced at recent median"),
#     ]
#     df = pd.DataFrame(rows, columns=["Reference", "Total", "Basis"])
#     df["Total"] = df["Total"].map(_fmt_eur)
#     st.dataframe(df, use_container_width=True, hide_index=True)


# def _render_comparison_chart(totals: dict) -> None:
#     labels = [
#         "Recent 30d mean",
#         "Recent 90d median",
#         "Naive age-decay",
#         "Routed model (CI shown)",
#         "Review-adjusted fair",
#         "Target range",
#         "Offer",
#     ]
#     values = [
#         totals["recent_30d_total"],
#         totals["recent_90d_median_total"],
#         totals["naive_total"],
#         totals["model_total"],
#         totals["fair_value"],
#         (totals["target_low"] + totals["target_high"]) / 2,
#         totals["offer_total"],
#     ]
#     colors = [
#         "#9ec9e2", "#7fb3d5", "#c0c0c0",
#         "#2f7db8", "#1f5f96",
#         "#f0ad4e",
#         "#d9534f" if totals["verdict"] in ("reject", "grade_mix") else "#5cb85c",
#     ]
#     err_x = [
#         0, 0, 0, 0, 0,
#         (totals["target_high"] - totals["target_low"]) / 2,
#         0,
#     ]

#     fig = go.Figure(go.Bar(
#         x=values, y=labels, orientation="h",
#         marker_color=colors,
#         error_x={"type": "data", "array": err_x, "visible": True,
#                      color="rgba(0,0,0,0.4)"},
#         text=[_fmt_eur(v) for v in values],
#         textposition="outside",
#     ))

#     # Threshold lines. We draw our own pill annotations at the TOP of the
#     # plot area so nothing collides with x-axis ticks.
#     thresholds = [
#         (totals["walk_away"],    "#c0392b", "walk-away",    0.98),
#         (totals["accept_floor"], "#b85c00", "accept floor", 0.90),
#         (totals["target_low"],   "#7f7f7f", "target low",   0.82),
#     ]
#     for x, color, label, y_pos in thresholds:
#         fig.add_vline(x=x, line_dash="dot", line_color=color, line_width=1.5)
#         fig.add_annotation(
#             x=x, y=y_pos, yref="paper",
#             text=f"<b>{label}</b>  {_fmt_eur(x)}",
#             showarrow=False,
#             xanchor="center",
#             yanchor="bottom",
#             font={"color": color, "size": 11},
#             bgcolor="rgba(255,255,255,0.95)",
#             bordercolor=color, borderwidth=1, borderpad=4,
#         )

#     max_val = max(values)
#     fig.update_layout(
#         height=460,
#         xaxis_title="EUR",
#         xaxis_range=[0, max_val * 1.28],
#         margin={"r": 140, "l": 180, "t": 140, "b": 60},
#         showlegend=False,
#         bargap=0.25,
#     )
#     st.plotly_chart(fig, use_container_width=True)


# def _render_grade_breakdown(df: pd.DataFrame, totals: dict) -> None:
#     view = df[[
#         "grade", "qty", "model_unit", "recent_unit",
#         "recent_90d_median_unit", "naive_unit", "review_unit",
#         "flagged", "family", "population",
#     ]].copy()
#     view["offer_unit"] = totals["offer_per_unit"]
#     view["delta_vs_review"] = view["review_unit"] - view["offer_unit"]

#     view = view.rename(columns={
#         "grade":                  "Grade",
#         "qty":                    "Qty",
#         "model_unit":             "Model unit",
#         "recent_unit":            "Recent unit (30d mean)",
#         "recent_90d_median_unit": "Recent unit (90d median)",
#         "naive_unit":             "Naive unit",
#         "review_unit":            "Review-adj unit",
#         "flagged":                "Flagged",
#         "family":                 "Family",
#         "population":             "Population",
#         "offer_unit":             "Offer unit",
#         "delta_vs_review":        "Δ vs review",
#     })
#     st.dataframe(
#         view.style.format({
#             "Model unit":                "€{:.2f}",
#             "Recent unit (30d mean)":    "€{:.2f}",
#             "Recent unit (90d median)":  "€{:.2f}",
#             "Naive unit":                "€{:.2f}",
#             "Review-adj unit":           "€{:.2f}",
#             "Offer unit":                "€{:.2f}",
#             "Δ vs review":               "{:+.2f}",
#         }, na_rep="—"),
#         use_container_width=True,
#     )

#     # per-grade bar: review-adjusted vs offer
#     fig = go.Figure()
#     fig.add_trace(go.Bar(
#         x=view["Grade"], y=view["Review-adj unit"],
#         name="Review-adjusted unit price",
#         marker_color="#2f7db8",
#     ))
#     fig.add_trace(go.Bar(
#         x=view["Grade"], y=view["Offer unit"],
#         name=f"Offer unit ({_fmt_eur2(totals['offer_per_unit'])})",
#         marker_color="#d68a36",
#     ))
#     fig.update_layout(
#         barmode="group", height=360,
#         yaxis_title="Unit price (EUR)",
#         legend={"orientation": "h", "y": -0.2},
#     )
#     st.plotly_chart(fig, use_container_width=True)


# def _render_grade_mix(df: pd.DataFrame, totals: dict) -> None:
#     st.markdown(
#         f"**Grade-mix counteroffer:** "
#         f"{_fmt_eur(totals['grade_mix_total'])} "
#         f"({_fmt_eur(totals['grade_mix_total']/totals['qty'])}/unit)"
#     )
#     st.caption(
#         "Accepts Grade A and Grade B at their recent 90-day median, and "
#         "Grade C at the review-adjusted price. Same unit count as the "
#         "original offer — only the price basis changes."
#     )
#     mix = df[["grade", "qty", "recent_90d_median_unit",
#               "review_unit", "grade_mix_unit", "grade_mix_subtotal"]].copy()
#     mix = mix.rename(columns={
#         "grade":                     "Grade",
#         "qty":                       "Qty",
#         "recent_90d_median_unit":    "Recent 90d median",
#         "review_unit":               "Review-adj",
#         "grade_mix_unit":            "Mix unit",
#         "grade_mix_subtotal":        "Mix subtotal",
#     })
#     st.dataframe(
#         mix.style.format({
#             "Recent 90d median": "€{:.2f}",
#             "Review-adj":        "€{:.2f}",
#             "Mix unit":          "€{:.2f}",
#             "Mix subtotal":      "€{:,.2f}",
#         }, na_rep="—"),
#         use_container_width=True,
#     )


# def _render_strategic_checklist(totals: dict) -> bool:
#     st.markdown(
#         "**Strategic justifications** — check any that apply. If at least "
#         "one is checked, the verdict downgrades from *negotiate* to "
#         "*accept with justification*."
#     )
#     c1, c2, c3 = st.columns(3)
#     j1 = c1.checkbox("Neptune commits to repeat Q4+ volume")
#     j2 = c2.checkbox("Need to clear inventory before year-end")
#     j3 = c3.checkbox("Want to transfer Gen 11 price-decline risk")
#     return j1 or j2 or j3


# def _render_deal_memo(totals: dict, df: pd.DataFrame, justified: bool) -> None:
#     v = totals["verdict"]
#     offer = totals["offer_total"]
#     fair = totals["fair_value"]
#     gap = totals["gap_to_fair"]
#     gap_pct = totals["gap_to_fair_pct"]
#     flagged_grades = df.loc[df["flagged"], "grade"].tolist()

#     if v in ("accept_strong", "accept_in_target"):
#         decision = "ACCEPT"
#     elif v == "negotiate" and justified:
#         decision = "ACCEPT with strategic justification"
#     elif v == "negotiate":
#         decision = "NEGOTIATE"
#     elif v == "grade_mix":
#         decision = "PROPOSE GRADE-MIX COUNTER"
#     else:
#         decision = "REJECT"

#     memo = f"""Deal memo — Neptune bulk offer

# Bundle:            {totals['qty']:,} × Gen {df['population'].iloc[0] if len(df) else '?'} / {df['family'].iloc[0] if len(df) else '?'}
# Grades:            {', '.join(f"{r['qty']} {r['grade']}" for _, r in df.iterrows())}
# Delivery month:    see offer terms
# Offer total:       {_fmt_eur(offer)}
# Offer per unit:    {_fmt_eur2(totals['offer_per_unit'])}

# Reference prices
#   Recent 30d mean (weighted):          {_fmt_eur(totals['recent_30d_total'])}
#   Recent 90d median (weighted):        {_fmt_eur(totals['recent_90d_median_total'])}
#   Naive age-decay continuation:        {_fmt_eur(totals['naive_total'])}
#   Routed model total:                  {_fmt_eur(totals['model_total'])}
#     Conformal interval:                {_fmt_eur(totals['model_lo_total'])} – {_fmt_eur(totals['model_hi_total'])}
#   Review-adjusted fair value:          {_fmt_eur(fair)}

# Gap to fair value: {_fmt_eur(gap)} ({gap_pct:+.1f}%)

# Dynamic thresholds (derived from review-adjusted fair value)
#   Target range:      {_fmt_eur(totals['target_low'])} – {_fmt_eur(totals['target_high'])}
#   Accept floor:      {_fmt_eur(totals['accept_floor'])}
#   Grade-mix floor:   {_fmt_eur(totals['grade_mix_floor'])}
#   Walk-away floor:   {_fmt_eur(totals['walk_away'])}

# Flagged grades: {', '.join(flagged_grades) if flagged_grades else 'none'}

# Decision:          {decision}
# """

#     if v == "negotiate":
#         memo += f"""
# Recommended action:
#   1. Counter at {_fmt_eur(totals['target_low'])} – {_fmt_eur(totals['target_high'])}.
#      Anchor on the recent 90d median ({_fmt_eur(totals['recent_90d_median_total'])})
#      as a factual statement of market price.
#   2. If Neptune won't move above {_fmt_eur(totals['accept_floor'])},
#      propose the grade-mix alternative at {_fmt_eur(totals['grade_mix_total'])}.
#   3. Accept {_fmt_eur(offer)} only with strategic justification.
# """
#     elif v == "grade_mix":
#         memo += f"""
# Recommended action:
#   1. Decline the flat offer at {_fmt_eur(offer)}.
#   2. Propose the grade-mix counter at {_fmt_eur(totals['grade_mix_total'])}:
#      accept A and B at recent median, offer C at the review-adjusted price.
#   3. If Neptune insists on a flat price, counter at
#      {_fmt_eur(totals['target_low'])} minimum.
# """
#     elif v == "reject":
#         memo += f"""
# Recommended action:
#   1. Reject {_fmt_eur(offer)} — below walk-away floor of
#      {_fmt_eur(totals['walk_away'])}.
#   2. Counter at {_fmt_eur(totals['target_low'])} – {_fmt_eur(totals['target_high'])}.
#   3. Do not accept below {_fmt_eur(totals['accept_floor'])} without strategic
#      justification on file.
# """

#     if justified:
#         memo += "\nStrategic justification is present in the deal record.\n"

#     st.text_area("Deal memo (copy into your email)", memo, height=420)


# # ---- main render ----------------------------------------------------------
# def render() -> None:
#     st.header("Offer Evaluation")
#     st.caption(
#         "Task 2 — evaluate whether to accept a bulk offer. Dynamic references "
#         "computed from the current production model + historical actuals. "
#         "Defaults to the Neptune scenario; adjust below."
#     )

#     with st.expander("Offer details", expanded=True):
#         params = _inputs_form()

#     if params is None:
#         st.info("Fill in the form and click **Analyze offer** to see the analysis.")
#         return

#     try:
#         result = analyse(
#             gen=params["gen"],
#             storage=params["storage"],
#             channel=params["channel"],
#             month=params["month"],
#             grades=params["grades"],
#             offer_total=params["offer_total"],
#             monthly_decay=params["monthly_decay"],
#         )
#     except Exception as e:
#         st.error(f"Analysis failed: {e}")
#         return

#     df, totals = result["df"], result["totals"]

#     if not result["hist_available"]:
#         st.warning(
#             "Historical data (`data/processed/features.parquet`) not available. "
#             "Reference prices that depend on history will be `—`. "
#             "Run `make pipeline` on the host to generate it."
#         )

#     st.subheader("Reference prices")
#     _render_reference_table(totals)

#     st.subheader("Comparison")
#     _render_comparison_chart(totals)

#     st.subheader("Decision")
#     _render_verdict(totals)

#     c1, c2, c3, c4 = st.columns(4)
#     c1.metric("Fair value",         _fmt_eur(totals["fair_value"]))
#     c2.metric("Offer",              _fmt_eur(totals["offer_total"]))
#     c3.metric("Gap to fair",
#               _fmt_eur(totals["gap_to_fair"]),
#               delta=f"{totals['gap_to_fair_pct']:+.1f}%",
#               delta_color="inverse")
#     c4.metric("Offer per unit",     _fmt_eur2(totals["offer_per_unit"]))

#     st.caption(
#         f"Target range: {_fmt_eur(totals['target_low'])} – "
#         f"{_fmt_eur(totals['target_high'])}  ·  "
#         f"Accept floor: {_fmt_eur(totals['accept_floor'])}  ·  "
#         f"Walk-away: {_fmt_eur(totals['walk_away'])}"
#     )

#     st.subheader("Grade breakdown")
#     _render_grade_breakdown(df, totals)

#     st.subheader("Grade-mix counteroffer")
#     _render_grade_mix(df, totals)

#     st.subheader("Strategic justifications")
#     justified = _render_strategic_checklist(totals)

#     st.subheader("Deal memo")
#     _render_deal_memo(totals, df, justified)

#     st.caption(
#         "All reference prices are computed on-the-fly from the current "
#         "production model and the local `features.parquet`. Change the "
#         "monthly-decay input to shift the naive-age-decay baseline; the "
#         "target range and accept floor are recomputed from the review-adjusted "
#         "fair value."
#     )


"""Offer evaluation page (Task 2) — dynamic reference-based negotiation analysis.

Computes five reference prices for the offered bundle:

    recent_30d_mean       — trailing 30-day mean, weighted by offered quantity
    recent_90d_median     — trailing 90-day median, the "publicly defensible" number
    naive_decay           — recent median projected forward at monthly decay
    routed_model          — batch prediction total (with conformal CI)
    review_adjusted_fair  — routed model, but grades flagged for review are priced
                            at the recent median instead

From these it derives:
    target_low, target_high   — recommended counter range
    accept_floor              — lowest acceptable without strategic justification
    walk_away                 — below this, reject

Plus a grade-mix counteroffer, a strategic-justification checklist, and a
copy-ready deal memo. Every threshold is computed from the model's
predictions plus the historical data — no hardcoded numbers.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from lib import API_URL, DATA_ROOT, TIMEOUT, load_dataframe

# ---- scenario defaults -----------------------------------------------------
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

# Fraction of fair value for each dynamic threshold. These mirror the
# reasoning in the recommendation doc: target slightly below fair value,
# accept-down-to ~5% below, walk-away anchored on the naive number.
THRESHOLDS = {
    "target_low_pct":  0.988,
    "target_high_pct": 1.020,
    "accept_floor_pct": 0.950,
    "grade_mix_floor_pct": 0.930,
}


# ---- data helpers ---------------------------------------------------------
def _predict_batch(payloads: list[dict]) -> list[dict]:
    r = requests.post(
        f"{API_URL}/predict/batch",
        json=payloads,
        timeout=max(TIMEOUT, 30),
    )
    r.raise_for_status()
    return r.json()


def _per_grade_history() -> pd.DataFrame | None:
    """Trailing 30d and 90d stats per (generation, grade, storage_gb, customer_type)."""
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
        g = g.rename(columns={
            "mean":   f"recent_{name}_mean",
            "median": f"recent_{name}_median",
            "size":   f"recent_{name}_n",
        })
        return g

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
    """Return 30d/90d stats for one segment, or NaNs."""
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


# ---- core analysis --------------------------------------------------------
def analyse(gen: int, storage: int, channel: str, month: str,
            grades: list[dict], offer_total: float,
            monthly_decay: float = 0.012) -> dict:
    """Compute references, thresholds, grade-mix counteroffer, and verdict inputs."""
    # Batch predictions (also returns the model's recent_actual per grade)
    payloads = [{
        "generation":    gen,
        "storage_gb":    storage,
        "grade":         g["grade"],
        "customer_type": channel,
        "month":         month,
    } for g in grades]

    responses = _predict_batch(payloads)
    hist = _per_grade_history()

    # Months between the last known sale and the offer month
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

        model_unit       = res["price"]
        model_lo_unit    = res["lo"]
        model_hi_unit    = res["hi"]
        flagged          = bool(res.get("flagged_for_review", False))
        recent_actual    = res.get("recent_actual") or h["recent_30d_mean"]
        recent_90d_med   = h["recent_90d_median"]

        # Naive age-decay: recent 90d median projected forward
        if pd.notna(recent_90d_med):
            naive_unit = recent_90d_med * (1 - monthly_decay) ** months_forward
        else:
            naive_unit = float("nan")

        # Review-adjusted unit: routed model, unless flagged → use recent median
        if flagged and pd.notna(recent_90d_med):
            review_unit = recent_90d_med
            review_basis = "recent median (flagged)"
        else:
            review_unit = model_unit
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

    # ---- bundle totals ---------------------------------------------------
    totals = {
        "qty":                 int(df["qty"].sum()),
        "recent_30d_total":    float((df["recent_unit"] * df["qty"]).sum()),
        "recent_90d_median_total":
            float((df["recent_90d_median_unit"] * df["qty"]).sum()),
        "naive_total":         float((df["naive_unit"] * df["qty"]).sum()),
        "model_total":         float((df["model_unit"] * df["qty"]).sum()),
        "model_lo_total":      float((df["model_lo_unit"] * df["qty"]).sum()),
        "model_hi_total":      float((df["model_hi_unit"] * df["qty"]).sum()),
        "review_adjusted_total":
            float((df["review_unit"] * df["qty"]).sum()),
        "offer_total":         float(offer_total),
        "offer_per_unit":      float(offer_total / df["qty"].sum()),
        "months_forward":      months_forward,
        "monthly_decay":       monthly_decay,
    }

    # ---- dynamic thresholds ----------------------------------------------
    fair = totals["review_adjusted_total"]
    totals["fair_value"] = fair
    totals["target_low"]  = fair * THRESHOLDS["target_low_pct"]
    totals["target_high"] = fair * THRESHOLDS["target_high_pct"]
    totals["accept_floor"] = fair * THRESHOLDS["accept_floor_pct"]
    totals["walk_away"]    = totals["naive_total"] * 1
    totals["grade_mix_floor"] = fair * THRESHOLDS["grade_mix_floor_pct"]

    totals["gap_to_fair"]      = totals["offer_total"] - fair
    totals["gap_to_fair_pct"]  = (totals["gap_to_fair"] / fair * 100) if fair else 0.0
    totals["gap_to_target_low"] = totals["offer_total"] - totals["target_low"]

    # ---- verdict ---------------------------------------------------------
    offer = totals["offer_total"]
    if offer >= totals["target_high"]:
        verdict = "accept_strong"
    elif offer >= totals["target_low"]:
        verdict = "accept_in_target"
    elif offer >= totals["accept_floor"]:
        verdict = "negotiate"
    elif offer >= totals["grade_mix_floor"]:
        verdict = "grade_mix"
    else:
        verdict = "reject"
    totals["verdict"] = verdict
    if hist is not None:
        totals["reference_last_sale_date"] = hist.attrs.get(
            "reference_last_sale_date", "n/a"
        )
    else:
        totals["reference_last_sale_date"] = "n/a"

    # ---- grade-mix counteroffer ------------------------------------------
    # Grade-mix alternative: accept A and B at recent median, offer C at
    # review-adjusted (which for flagged grades is already the median).
    df["grade_mix_unit"] = df.apply(
        lambda r: r["recent_90d_median_unit"]
        if pd.notna(r["recent_90d_median_unit"]) and r["grade"] != "Grade C"
        else r["review_unit"],
        axis=1,
    )
    df["grade_mix_subtotal"] = df["grade_mix_unit"] * df["qty"]
    totals["grade_mix_total"] = float(df["grade_mix_subtotal"].sum())

    return {"df": df, "totals": totals, "hist_available": hist is not None}


# ---- UI ------------------------------------------------------------------
def _fmt_eur(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"€{x:,.0f}"


def _fmt_eur2(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"€{x:,.2f}"


def _inputs_form() -> dict | None:
    with st.form("offer_inputs", clear_on_submit=False):
        c1, c2, c3, c4 = st.columns(4)
        gen     = c1.number_input("Generation", 1, 30, NEPTUNE["generation"])
        storage = c2.selectbox(
            "Storage (GB)",
            [64, 128, 256, 512, 1024],
            index=[64, 128, 256, 512, 1024].index(NEPTUNE["storage_gb"]),
        )
        channel = c3.selectbox(
            "Channel", ["B2B", "B2C"],
            index=["B2B", "B2C"].index(NEPTUNE["channel"]),
        )
        month = c4.date_input("Delivery month", value=date(2026, 10, 1))

        st.markdown("**Quantity by grade:**")
        gA, gB, gC = st.columns(3)
        qA = gA.number_input("Grade A qty", 0, 100_000, 100, step=50)
        qB = gB.number_input("Grade B qty", 0, 100_000, 300, step=50)
        qC = gC.number_input("Grade C qty", 0, 100_000, 600, step=50)

        st.markdown("**Offer:**")
        c5, c6, c7 = st.columns(3)
        offer_total = c5.number_input(
            "Offer price (EUR total)", 0.0, 100_000_000.0,
            float(NEPTUNE["offer_total_eur"]), step=1000.0,
        )
        cost_total = c6.number_input(
            "Cost basis (EUR total)", 0.0, 100_000_000.0,
            312_092.0, step=1000.0,
            help="Our total acquisition cost for the units in the offer. "
                 "Used as the cost-safety floor in the policy engine.",
        )
        monthly_decay = c7.number_input(
            "Assumed monthly decay (for the naive baseline)",
            0.0, 0.05, 0.012, step=0.001, format="%.3f",
            help="Fraction of price lost per month. Used only for the "
                 "'naive age-decay continuation' reference.",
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


def _render_verdict(totals: dict, justified: bool = False) -> None:
    offer = totals["offer_total"]
    v = totals["verdict"]

    if v == "accept_strong":
        st.success(
            f"**Accept.** Offer of {_fmt_eur(offer)} exceeds the recommended "
            f"target range ({_fmt_eur(totals['target_low'])} - "
            f"{_fmt_eur(totals['target_high'])})."
        )
    elif v == "accept_in_target":
        st.success(
            f"**Accept.** Offer of {_fmt_eur(offer)} sits inside the "
            f"recommended target range "
            f"({_fmt_eur(totals['target_low'])} - "
            f"{_fmt_eur(totals['target_high'])})."
        )
    elif v == "negotiate":
        if justified:
            st.success(
                f"**Accept with strategic justification.** Offer of "
                f"{_fmt_eur(offer)} is below the recommended target low of "
                f"{_fmt_eur(totals['target_low'])}, but at least one "
                f"strategic justification is on file. Without it, the "
                f"recommendation would be to counter at "
                f"{_fmt_eur(totals['target_low'])} - "
                f"{_fmt_eur(totals['target_high'])}."
            )
        else:
            st.warning(
                f"**Negotiate.** Offer of {_fmt_eur(offer)} is below the "
                f"target low of {_fmt_eur(totals['target_low'])} but above "
                f"the accept floor of {_fmt_eur(totals['accept_floor'])}. "
                f"Counter at {_fmt_eur(totals['target_low'])} - "
                f"{_fmt_eur(totals['target_high'])}."
            )
    elif v == "grade_mix":
        if justified:
            st.success(
                f"**Accept with strategic justification.** Offer of "
                f"{_fmt_eur(offer)} is below the accept floor of "
                f"{_fmt_eur(totals['accept_floor'])}, but a strategic "
                f"justification is on file. Without it, propose the "
                f"grade-mix counter at {_fmt_eur(totals['grade_mix_total'])}."
            )
        else:
            st.warning(
                f"**Grade-mix counter.** Offer of {_fmt_eur(offer)} is below "
                f"the accept floor of {_fmt_eur(totals['accept_floor'])}. "
                f"Propose the grade-mix alternative at "
                f"{_fmt_eur(totals['grade_mix_total'])}: accept Grade A and B "
                f"at the recent 90d median, Grade C at the review-adjusted "
                f"price. Same unit count as the original offer."
            )
    else:
        if justified:
            st.error(
                f"**Reject unless the strategic case is strong.** Offer of "
                f"{_fmt_eur(offer)} is below the walk-away floor of "
                f"{_fmt_eur(totals['walk_away'])}. Even a strategic "
                f"justification may not cover this gap — get sign-off before "
                f"accepting."
            )
        else:
            st.error(
                f"**Reject.** Offer of {_fmt_eur(offer)} is below the "
                f"walk-away floor of {_fmt_eur(totals['walk_away'])}. "
                f"Counter at {_fmt_eur(totals['target_low'])} - "
                f"{_fmt_eur(totals['target_high'])}."
            )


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
         f"Sum of October predictions × qty; CI "
         f"{_fmt_eur(totals['model_lo_total'])}–{_fmt_eur(totals['model_hi_total'])}"),
        ("Review-adjusted fair value", totals["fair_value"],
         "Routed October model, but flagged grades priced at recent median"),
    ]
    df = pd.DataFrame(rows, columns=["Reference", "Total", "Basis"])
    df["Total"] = df["Total"].map(_fmt_eur)
    st.dataframe(df, use_container_width=True, hide_index=True)



def _render_engine_recommendation(df, totals, cost_total_eur):
    """Render the policy-engine recommendation.

    Wraps src.offer.recommender against the live per-grade predictions.
    """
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


def _render_comparison_chart(totals: dict) -> None:
    labels = [
        "Recent 30d mean",
        "Recent 90d median",
        "Naive age-decay",
        "Routed model (CI shown)",
        "Review-adjusted fair",
        "Target range",
        "Offer",
    ]
    values = [
        totals["recent_30d_total"],
        totals["recent_90d_median_total"],
        totals["naive_total"],
        totals["model_total"],
        totals["fair_value"],
        (totals["target_low"] + totals["target_high"]) / 2,
        totals["offer_total"],
    ]
    colors = [
        "#9ec9e2", "#7fb3d5", "#c0c0c0",
        "#2f7db8", "#1f5f96",
        "#f0ad4e",
        "#d9534f" if totals["verdict"] in ("reject", "grade_mix") else "#5cb85c",
    ]
    err_x = [
        0, 0, 0, 0, 0,
        (totals["target_high"] - totals["target_low"]) / 2,
        0,
    ]

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=colors,
        error_x={"type": "data", "array": err_x, "visible": True,
         "color": "rgba(0,0,0,0.4)"},
        text=[_fmt_eur(v) for v in values],
        textposition="outside",
    ))

    # Threshold lines. We draw our own pill annotations at the TOP of the
    # plot area so nothing collides with x-axis ticks.
    thresholds = [
        (totals["walk_away"],    "#c0392b", "walk-away",    0.98),
        (totals["accept_floor"], "#b85c00", "accept floor", 0.90),
        (totals["target_low"],   "#7f7f7f", "target low",   0.82),
    ]
    for x, color, label, y_pos in thresholds:
        fig.add_vline(x=x, line_dash="dot", line_color=color, line_width=1.5)
        fig.add_annotation(
            x=x, y=y_pos, yref="paper",
            text=f"<b>{label}</b>  {_fmt_eur(x)}",
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            font={"color": color, "size": 11},
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor=color, borderwidth=1, borderpad=4,
        )

    max_val = max(values)
    fig.update_layout(
        height=460,
        xaxis_title="EUR",
        xaxis_range=[0, max_val * 1.28],
        margin={"r": 140, "l": 180, "t": 140, "b": 60},
        showlegend=False,
        bargap=0.25,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_grade_breakdown(df: pd.DataFrame, totals: dict) -> None:
    st.caption(
        "Per-grade breakdown of how each grade contributes to the bundle "
        "total. Each row is one grade in the offer; each price column is a "
        "different way of valuing that same device. See the expander below."
    )

    with st.expander("What do these columns mean?", expanded=False):
        st.markdown(
            "**Model unit** — the routed model's October price prediction for "
            "this grade. Each grade is served by a *different* segment model; "
            "see the *Family* and *Population* columns for which one, and the "
            "'Which model served each grade?' expander below for the specific "
            "model file.\n\n"
            "**Recent unit (30d mean)** — the average price this exact "
            "(gen, grade, storage, channel) segment has actually sold for "
            "over the last 30 days of the dataset.\n\n"
            "**Recent unit (90d median)** — the median over 90 days. More "
            "robust to outliers than the mean. This is the number we cite in "
            "negotiations as 'what the market has paid'.\n\n"
            "**Naive unit** — the 90-day median projected forward to the "
            "delivery month at the monthly decay rate set in the offer "
            "form. This is what a *no-model* baseline would say.\n\n"
            "**Review-adj unit** — the routed model's price, *unless* the "
            "model flagged this grade for review, in which case we substitute "
            "the recent 90d median. See the *Flagged* column. This is our "
            "best per-grade estimate of fair value.\n\n"
            "**Offer unit** — the offer total divided evenly across all "
            "units. The offer is a flat per-unit price; our valuation is "
            "grade-specific.\n\n"
            "**Δ vs review** — how much the flat offer unit under- or "
            "over-pays relative to the review-adjusted value for this grade. "
            "Negative = the flat offer underpays this grade.\n\n"
            "**Flagged** — the model's own review flag. It fires when the "
            "routed model's price diverges from the segment's recent actual "
            "by more than the pipeline's review threshold. Flagged grades "
            "have their *Review-adj unit* replaced by the recent 90d median."
        )

    with st.expander("Which model served each grade?", expanded=False):
        for _, r in df.iterrows():
            flag = "  🚩 flagged" if r["flagged"] else ""
            mae = r.get("mae")
            mae_str = f"  ·  MAE €{mae:.2f}" if mae is not None else ""
            channel = r.get("channel_used", "—")
            file_name = f"{r['population']}__{channel}__{r['family']}.joblib"
            st.markdown(
                f"- **{r['grade']}** → routed to "
                f"`{file_name}`{mae_str}{flag}"
            )
        st.caption(
            "The file name has three parts: **population** (which generation "
            "slice the model was trained on), **channel** (B2B / B2C / "
            "Combined), and **family** (ridge / linear / catboost). Two "
            "grades can share a family name but load different files if "
            "their population or channel differs. The router picks the cell "
            "with the lowest backtested MAE — it doesn't care whether that's "
            "a segment-specific model or an AllGen fallback. Model files "
            "live at `models/store/<population>__<channel>__<family>.joblib`."
        )

    base_cols = [
        "grade", "qty", "model_unit", "recent_unit",
        "recent_90d_median_unit", "naive_unit", "review_unit",
        "flagged", "family", "population",
    ]
    # include channel_used and mae if the API returned them
    for c in ("channel_used", "mae"):
        if c in df.columns:
            base_cols.append(c)
    view = df[base_cols].copy()
    view["offer_unit"] = totals["offer_per_unit"]
    view["delta_vs_review"] = view["review_unit"] - view["offer_unit"]

    rename_map = {
        "grade":                  "Grade",
        "qty":                    "Qty",
        "model_unit":             "Model unit",
        "recent_unit":            "Recent unit (30d mean)",
        "recent_90d_median_unit": "Recent unit (90d median)",
        "naive_unit":             "Naive unit",
        "review_unit":            "Review-adj unit",
        "flagged":                "Flagged",
        "family":                 "Family",
        "population":             "Population",
        "offer_unit":             "Offer unit",
        "delta_vs_review":        "Δ vs review",
        "channel_used":           "Channel",
        "mae":                    "Model MAE",
    }
    view = view.rename(columns=rename_map)
    st.dataframe(
        view.style.format({
            "Model unit":                "€{:.2f}",
            "Recent unit (30d mean)":    "€{:.2f}",
            "Recent unit (90d median)":  "€{:.2f}",
            "Naive unit":                "€{:.2f}",
            "Review-adj unit":           "€{:.2f}",
            "Offer unit":                "€{:.2f}",
            "Δ vs review":               "{:+.2f}",
            "Model MAE":                 "€{:.2f}",
        }, na_rep="—"),
        use_container_width=True,
    )

    # per-grade bar: review-adjusted vs offer
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=view["Grade"], y=view["Review-adj unit"],
        name="Review-adjusted unit price",
        marker_color="#2f7db8",
    ))
    fig.add_trace(go.Bar(
        x=view["Grade"], y=view["Offer unit"],
        name=f"Offer unit ({_fmt_eur2(totals['offer_per_unit'])})",
        marker_color="#d68a36",
    ))
    fig.update_layout(
        barmode="group", height=360,
        yaxis_title="Unit price (EUR)",
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(fig, use_container_width=True)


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


def _render_strategic_checklist(totals: dict) -> bool:
    st.markdown(
        "**Strategic justifications.** A sub-par offer can still be the right "
        "call if a **non-price** factor outweighs the price gap. Tick any that "
        "apply — the decision banner above will upgrade from *Negotiate* or "
        "*Grade-mix* to *Accept with strategic justification*. Unticking all "
        "boxes restores the pure-price recommendation."
    )

    c1, c2, c3 = st.columns(3)
    j1 = c1.checkbox(
        "Neptune commits to repeat Q4+ volume",
        help=(
            "A committed follow-on order in Q4 or beyond can justify a lower "
            "price now, since the customer-acquisition cost is amortised over "
            "the pipeline. Without a written commitment, this box should stay "
            "unticked — a verbal 'maybe next quarter' is not a justification."
        ),
    )
    j2 = c2.checkbox(
        "Need to clear inventory before year-end",
        help=(
            "Warehouse cost, cash-flow pressure, or a year-end tax reason to "
            "move stock before 2027-01-01. Quantify the carrying cost per "
            "unit before ticking — the number should at least cover the gap "
            "between the offer and the accept floor."
        ),
    )
    j3 = c3.checkbox(
        "Want to transfer Gen 11 price-decline risk",
        help=(
            "The routed model extrapolates the Gen 11 uptrend forward. If you "
            "believe that uptrend is weaker than the model suggests, selling "
            "now at the offer price transfers the downside risk to Neptune. "
            "Tick only if you hold that contrarian view."
        ),
    )

    justified = j1 or j2 or j3
    if justified:
        which = ", ".join(name for name, val in [
            ("repeat volume", j1),
            ("inventory clearance", j2),
            ("price-decline risk transfer", j3),
        ] if val)
        st.caption(f"✅ Justification(s) on file: **{which}**.")
    else:
        st.caption("No justification on file — verdict reflects the pure price comparison.")

    return justified


def _render_deal_memo(totals: dict, df: pd.DataFrame, justified: bool) -> None:
    v = totals["verdict"]
    offer = totals["offer_total"]
    fair = totals["fair_value"]
    gap = totals["gap_to_fair"]
    gap_pct = totals["gap_to_fair_pct"]
    flagged_grades = df.loc[df["flagged"], "grade"].tolist()

    if v in ("accept_strong", "accept_in_target"):
        decision = "ACCEPT"
    elif v == "negotiate" and justified:
        decision = "ACCEPT with strategic justification"
    elif v == "negotiate":
        decision = "NEGOTIATE"
    elif v == "grade_mix":
        decision = "PROPOSE GRADE-MIX COUNTER"
    else:
        decision = "REJECT"

    memo = f"""Deal memo — Neptune bulk offer

Bundle:            {totals['qty']:,} × Gen {df['population'].iloc[0] if len(df) else '?'} / {df['family'].iloc[0] if len(df) else '?'}
Grades:            {', '.join(f"{r['qty']} {r['grade']}" for _, r in df.iterrows())}
Delivery month:    see offer terms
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

Dynamic thresholds (derived from review-adjusted fair value)
  Target range:      {_fmt_eur(totals['target_low'])} – {_fmt_eur(totals['target_high'])}
  Accept floor:      {_fmt_eur(totals['accept_floor'])}
  Grade-mix floor:   {_fmt_eur(totals['grade_mix_floor'])}
  Walk-away floor:   {_fmt_eur(totals['walk_away'])}

Flagged grades: {', '.join(flagged_grades) if flagged_grades else 'none'}

Decision:          {decision}
"""

    if v == "negotiate":
        memo += f"""
Recommended action:
  1. Counter at {_fmt_eur(totals['target_low'])} – {_fmt_eur(totals['target_high'])}.
     Anchor on the recent 90d median ({_fmt_eur(totals['recent_90d_median_total'])})
     as a factual statement of market price.
  2. If Neptune won't move above {_fmt_eur(totals['accept_floor'])},
     propose the grade-mix alternative at {_fmt_eur(totals['grade_mix_total'])}.
  3. Accept {_fmt_eur(offer)} only with strategic justification.
"""
    elif v == "grade_mix":
        memo += f"""
Recommended action:
  1. Decline the flat offer at {_fmt_eur(offer)}.
  2. Propose the grade-mix counter at {_fmt_eur(totals['grade_mix_total'])}:
     accept A and B at recent median, offer C at the review-adjusted price.
  3. If Neptune insists on a flat price, counter at
     {_fmt_eur(totals['target_low'])} minimum.
"""
    elif v == "reject":
        memo += f"""
Recommended action:
  1. Reject {_fmt_eur(offer)} — below walk-away floor of
     {_fmt_eur(totals['walk_away'])}.
  2. Counter at {_fmt_eur(totals['target_low'])} – {_fmt_eur(totals['target_high'])}.
  3. Do not accept below {_fmt_eur(totals['accept_floor'])} without strategic
     justification on file.
"""

    if justified:
        memo += "\nStrategic justification is present in the deal record.\n"

    st.text_area("Deal memo (copy into your email)", memo, height=420)


# ---- main render ----------------------------------------------------------
def render() -> None:
    st.header("Offer Evaluation")
    st.caption(
        "Task 2 — evaluate whether to accept a bulk offer. Dynamic references "
        "computed from the current production model + historical actuals. "
        "Defaults to the Neptune scenario; adjust below."
    )

    with st.expander("How to read this page", expanded=False):
        st.markdown(
            "This page evaluates a **bulk offer** against the current "
            "production model and recent market data. It computes five "
            "independent reference prices for the bundle, derives four "
            "negotiation thresholds from them, then recommends one of five "
            "actions based on where the offer sits.\n\n"
            "**Reference prices** (from cheapest to most expensive way of "
            "valuing the bundle):\n"
            "- *Recent 30d mean* — trailing 30-day average × offered qty\n"
            "- *Recent 90d median* — trailing 90-day median × offered qty "
            "(robust to outliers)\n"
            "- *Naive age-decay* — recent 90d median projected forward to "
            "the delivery month\n"
            "- *Routed model* — sum of the model's October predictions per grade\n"
            "- *Review-adjusted fair* — routed model, but flagged grades "
            "priced at the recent median instead\n\n"
            "**Thresholds** (drawn as vertical lines on the comparison chart):\n"
            "- *Target range* — recommended counter-offer window\n"
            "- *Accept floor* — lowest we'd accept without justification\n"
            "- *Grade-mix floor* — below this, propose a grade-mix counter\n"
            "- *Walk-away* — below this, reject outright\n\n"
            "**Verdict** — where the offer lands relative to those thresholds.\n\n"
            "**Strategic justifications** — non-price reasons to accept a "
            "sub-par offer. Ticking any upgrades a *Negotiate* verdict to "
            "*Accept with justification*."
        )

    with st.expander("Offer details", expanded=True):
        params = _inputs_form()

    if params is None:
        st.info("Fill in the form and click **Analyze offer** to see the analysis.")
        return

    try:
        result = analyse(
            gen=params["gen"],
            storage=params["storage"],
            channel=params["channel"],
            month=params["month"],
            grades=params["grades"],
            offer_total=params["offer_total"],
            monthly_decay=params["monthly_decay"],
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

    st.subheader("Reference prices")
    _render_reference_table(totals)

    st.subheader("Comparison")
    _render_comparison_chart(totals)

    st.subheader("Recommendation")
    _render_engine_recommendation(df, totals, params["cost_total"])

    st.subheader("Strategic justifications")
    justified = _render_strategic_checklist(totals)

    st.subheader("Decision")
    _render_verdict(totals, justified=justified)

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Fair value",
        _fmt_eur(totals["fair_value"]),
        help=(
            "**Review-adjusted fair value.** The routed model's October "
            "predictions for each grade, with one adjustment: for any grade "
            "the model itself flagged for review (large divergence from "
            "recent actuals), we substitute the recent 90-day median "
            "instead. This blends the model's forward-looking view with the "
            "market's recent actuals where the model isn't confident. This "
            "is the number we negotiate against."
        ),
    )
    c2.metric(
        "Offer",
        _fmt_eur(totals["offer_total"]),
        help=(
            "The total price on the offer, taken as-is from the "
            "**Offer price** field of the form."
        ),
    )
    c3.metric(
        "Gap to fair",
        _fmt_eur(totals["gap_to_fair"]),
        delta=f"{totals['gap_to_fair_pct']:+.1f}%",
        delta_color="inverse",
        help=(
            "Offer minus fair value. **Negative** = the offer is below fair "
            "value (we lose vs. the model's valuation). **Positive** = the "
            "offer exceeds fair value. The percentage in the delta shows the "
            "gap relative to fair value."
        ),
    )

    # -----------------------------------------------------------------
    # Per-unit view: the offer is a *flat* rate, our valuation is not.
    # Compare the two side by side.
    # -----------------------------------------------------------------
    weighted_fair_per_unit = totals["fair_value"] / totals["qty"]
    per_unit_delta = totals["offer_per_unit"] - weighted_fair_per_unit

    c4, c5 = st.columns(2)
    c4.metric(
        "Offer per unit (flat)",
        _fmt_eur2(totals["offer_per_unit"]),
        help=(
            "**The customer's price structure.** Neptune's offer is a single "
            "bulk price — €370,000 ÷ 1,000 units = €370 per unit, **the same "
            "for every grade**. A Grade A device and a Grade C device both "
            "clear at €370 if you accept a flat deal.\n\n"
            "This is the number to compare against the *fair value per unit "
            "(weighted)* card next to it, and against the per-grade columns "
            "in the *Grade breakdown* table."
        ),
    )
    c5.metric(
        "Fair value per unit (weighted)",
        _fmt_eur2(weighted_fair_per_unit),
        delta=_fmt_eur2(per_unit_delta),
        delta_color="inverse",
        help=(
            "**Our grade-specific valuation, weighted by the offer's mix.** "
            "Each grade has its own review-adjusted fair value (see the "
            "*Grade breakdown* table); this card takes the quantity-weighted "
            "average across the bundle.\n\n"
            "The delta shows the per-unit gap between the flat offer and the "
            "weighted fair value:\n"
            "- **Positive delta** (green) → the flat offer *overpays* on "
            "aggregate.\n"
            "- **Negative delta** (red) → the flat offer *underpays* on "
            "aggregate.\n\n"
            "Note this can be positive even when some individual grades are "
            "underpaid — the aggregate is dominated by the largest-quantity "
            "grade. The *Grade breakdown* table shows the per-grade story."
        ),
    )

    st.caption(
        f"Target range: {_fmt_eur(totals['target_low'])} - "
        f"{_fmt_eur(totals['target_high'])}  ·  "
        f"Accept floor: {_fmt_eur(totals['accept_floor'])}  ·  "
        f"Walk-away: {_fmt_eur(totals['walk_away'])}"
    )

    st.subheader("Grade breakdown")
    _render_grade_breakdown(df, totals)

    st.subheader("Grade-mix counteroffer")
    _render_grade_mix(df, totals)

    st.subheader("Deal memo")
    _render_deal_memo(totals, df, justified)

    st.caption(
        "All reference prices are computed on-the-fly from the current "
        "production model and the local `features.parquet`. Change the "
        "monthly-decay input to shift the naive-age-decay baseline; the "
        "target range and accept floor are recomputed from the "
        "review-adjusted fair value."
    )
