"""Per-segment model selection.

For each (generation, grade, storage_gb, customer_type) cell, look at the
backtest evidence for every (population, channel, family) combination and
pick the simplest family within `tolerance_pct` of the best MAE.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import config, storage


def _key(g, grade, storage, cust) -> str:
    return f"{int(g)}|{grade}|{int(storage)}|{cust}"


def build_routing_table(evidence: pd.DataFrame) -> dict:
    cfg = config.routing()
    tol = cfg["tolerance_pct"] / 100.0
    families = config.models()["families"]

    table: dict[str, dict] = {}

    # For every segment cell present in evidence, pick the winner
    group_cols = ["generation", "grade", "storage_gb", "customer_type"]
    for key_vals, group in evidence.groupby(group_cols, dropna=False):
        best_mae = group["mae"].min()
        within = group[group["mae"] <= best_mae * (1 + tol)].copy()
        within["complexity"] = within["family"].map(
            lambda f: families.get(f, {}).get("complexity", 99)
        )
        within = within.sort_values(["complexity", "mae"])
        winner = within.iloc[0]
        table[_key(*key_vals)] = {
            "population": str(winner["population"]),
            "channel": str(winner["channel"]),
            "family": str(winner["family"]),
            "mae": float(winner["mae"]),
            "best_mae": float(best_mae),
            "tolerance_used": tol,
        }
    return table


def save_routing_table(table: dict) -> Path:
    p = storage.path("routing_table.json")
    with open(p, "w") as f:
        json.dump(table, f, indent=2)
    return p


def load_routing_table() -> dict:
    p = storage.path("routing_table.json")
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


def lookup(table: dict, generation: int, grade: str, storage_gb: int, customer_type: str) -> dict:
    cfg = config.routing()
    key = _key(generation, grade, storage_gb, customer_type)
    if key in table:
        return table[key]
    # Fall back to wildcard storage
    for k, v in table.items():
        g, gr, s, c = k.split("|")
        if int(g) == generation and gr == grade and c == customer_type:
            return {**v, "fallback": "storage_wildcard", "matched_key": k}
    # Fall back to AllGen/Combined
    return {
        "population": cfg["fallback_population"],
        "channel": cfg["fallback_channel"],
        "family": "ridge",
        "mae": float("inf"),
        "fallback": "global",
    }