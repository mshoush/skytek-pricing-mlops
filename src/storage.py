"""Storage abstraction. Local FS now, S3-ready."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def _root() -> Path:
    uri = os.environ.get("STORAGE_URI", "file://./data")
    if uri.startswith("file://"):
        return Path(uri[len("file://"):]).resolve()
    raise NotImplementedError(f"storage URI not supported: {uri}")


def path(*parts: str) -> Path:
    p = _root().joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_parquet(df: pd.DataFrame, *parts: str) -> Path:
    p = path(*parts)
    df.to_parquet(p, index=False)
    return p


def write_csv(df: pd.DataFrame, *parts: str) -> Path:
    p = path(*parts)
    df.to_csv(p, index=False)
    return p


def read_parquet(*parts: str) -> pd.DataFrame:
    return pd.read_parquet(path(*parts))


def read_csv(*parts: str) -> pd.DataFrame:
    return pd.read_csv(path(*parts))


def exists(*parts: str) -> bool:
    return path(*parts).exists()