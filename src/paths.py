"""Central resolver for engine-dependent paths.

The pipeline has two modes, selected by `configs/pipeline.yaml -> training.engine`:

    legacy   — v1 artifacts under data/processed/ and models/store/
    closure  — v2 artifacts under data/processed/v2/ and models/store_v2/

Every reader/writer of evidence, models, or backtests should call these
helpers instead of hardcoding a path. That way flipping the engine is a
single config change — no file edits required.
"""
from __future__ import annotations

from pathlib import Path


def engine() -> str:
    """Return 'legacy' or 'closure' (defaults to 'legacy' if unset)."""
    # avoid a hard import at module load to keep the module dep-free
    from src import config
    return config.pipeline().get("training", {}).get("engine", "legacy")


def is_v2() -> bool:
    return engine() == "closure"


# ---- evidence / OOS --------------------------------------------------------

def evidence_dir() -> Path:
    """Directory holding backtest evidence CSVs and OOS parquet."""
    return Path("data/processed/v2") if is_v2() else Path("data/processed")


def evidence_csv() -> Path:
    return evidence_dir() / "backtest_evidence.csv"


def evidence_by_model_csv() -> Path:
    return evidence_dir() / "backtest_evidence_by_model.csv"


def oos_parquet() -> Path:
    return evidence_dir() / "backtest_oos.parquet"


# ---- trained model bundles -------------------------------------------------

def model_store() -> Path:
    """Directory holding per-segment `.joblib` bundles."""
    return Path("models/store_v2") if is_v2() else Path("models/store")


# ---- promotions ------------------------------------------------------------

def promotion_state() -> Path:
    return Path("data/promotion_state.json")


# ---- routing / conformal tables --------------------------------------------

def routing_table() -> Path:
    return Path("data/routing_table.json")


def conformal_q() -> Path:
    # Matches where conformal.save() writes: storage.path("conformal_q.json")
    # resolves under STORAGE_URI (./data by default).
    return Path("data/conformal_q.json")
