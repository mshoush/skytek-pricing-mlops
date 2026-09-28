#!/usr/bin/env python
"""
October 2026 forecast verdict board.

Run:  uv run python scripts/plot_forecast_verdict.py
Out:  reports/forecast_verdict.png  (+ .svg)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

# ---- Data ------------------------------------------------------------------
VERDICTS = [
    ("Publish (agree with recent sales)", 18, "#2E7D32"),   # green
    ("Human review",                      12, "#F9A825"),   # amber
    ("Too thin to cross-check",            6, "#9E9E9E"),   # gray
]

GENS = [
    ("Gen 11", -2),
    ("Gen 8",  -8),
    ("Gen 10", -17),
]

# ---- Figure ----------------------------------------------------------------
fig = plt.figure(figsize=(12, 5.0))
gs = fig.add_gridspec(
    2, 2,
    height_ratios=[1, 0.18],
    width_ratios=[1, 1.15],
    hspace=0.35, wspace=0.28,
    left=0.04, right=0.98, top=0.80, bottom=0.06,
)

fig.suptitle("October 2026 forecast — 36 product segments",
             fontsize=14, fontweight="bold", x=0.04, ha="left", y=0.95)
fig.text(0.04, 0.86,
         "18 agree with recent sales  ·  12 need a human look  ·  6 too thin to cross-check",
         fontsize=9.5, color="#555", ha="left")

# ---- Left panel: 6×6 tile grid --------------------------------------------
ax = fig.add_subplot(gs[0, 0])
flat = [c for _, n, c in VERDICTS for _ in range(n)]  # 18 + 12 + 6 = 36
N = 6
for i, color in enumerate(flat):
    r, c = divmod(i, N)
    ax.add_patch(Rectangle(
        (c, N - 1 - r), 0.90, 0.90,
        facecolor=color, edgecolor="white", linewidth=1.6,
    ))
ax.set_xlim(-0.15, N)
ax.set_ylim(-0.15, N)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Verdict at a glance", fontsize=10.5, loc="left", pad=8, color="#333")

# ---- Right panel: generation-level 3-month change -------------------------
ax2 = fig.add_subplot(gs[0, 1])
labels = [g for g, _ in GENS]
vals   = [v for _, v in GENS]
bar_colors = ["#66BB6A", "#EF6C00", "#C62828"]  # mild / moderate / steep

y = np.arange(len(labels))
bars = ax2.barh(y, vals, color=bar_colors, height=0.62)
ax2.set_yticks(y)
ax2.set_yticklabels(labels, fontsize=10.5)
ax2.invert_yaxis()
ax2.axvline(0, color="#333", linewidth=0.8)
ax2.set_xlabel("3-month price change (%)", fontsize=9.5)
ax2.spines[["top", "right", "left"]].set_visible(False)
ax2.tick_params(axis="y", length=0)
ax2.set_title("Generation-level trend (last 3 months)",
              fontsize=10.5, loc="left", pad=8, color="#333")

for b, v in zip(bars, vals, strict=False):
    ax2.text(v - 0.7, b.get_y() + b.get_height() / 2,
             f"{v}%", va="center", ha="right",
             fontsize=11, fontweight="bold", color="#333")

ax2.set_xlim(min(vals) * 1.30, 3)

# ---- Bottom: shared legend ------------------------------------------------
legend_ax = fig.add_subplot(gs[1, :])
legend_ax.axis("off")
handles = [
    Patch(facecolor=color, label=f"{label}  —  {count}")
    for label, count, color in VERDICTS
]
legend_ax.legend(handles=handles, loc="center", ncol=3,
                 frameon=False, fontsize=10)

# ---- Save ------------------------------------------------------------------
out = Path("reports")
out.mkdir(exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(out / f"forecast_verdict.{ext}", dpi=150, bbox_inches="tight")
print(f"wrote {out}/forecast_verdict.png and .svg")
