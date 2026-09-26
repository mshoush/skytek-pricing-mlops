"""Conformal prediction interval helpers.

The pipeline writes a per-segment table of q_hat values (the conformal
quantile of absolute residuals) to disk. Everything that needs the table
— the API, the dashboard, CI assertions — should resolve the path via
``src.paths`` and load it here, never hardcode the location.
"""
import json
from pathlib import Path

from src import paths


def load() -> dict[str, float]:
    """Return the per-segment conformal q_hat table.

    Keys are ``"<generation>|<grade>|<storage_gb>|<customer_type>"``
    (e.g. ``"11|Grade B|128|B2B"``); values are the q_hat in the target
    units (dollars). Raises ``FileNotFoundError`` with a helpful message
    if the table hasn't been generated yet.
    """
    path: Path = paths.conformal_q()
    if not path.exists():
        raise FileNotFoundError(
            f"Conformal table not found at {path}. "
            "Run 'make pipeline' (or 'make engine-v1'/'engine-v2' then "
            "'make pipeline') to generate it."
        )
    with open(path) as f:
        return json.load(f)


def lookup(
    table: dict[str, float],
    *,
    generation: int,
    grade: str,
    storage_gb: int,
    customer_type: str,
) -> float:
    """Look up one q_hat, with a clear error naming the missing key."""
    key = f"{generation}|{grade}|{storage_gb}|{customer_type}"
    try:
        return table[key]
    except KeyError:
        raise KeyError(
            f"No conformal q_hat for {key!r}. "
            f"Available keys: {sorted(table)[:3]}... ({len(table)} total)"
        ) from None
