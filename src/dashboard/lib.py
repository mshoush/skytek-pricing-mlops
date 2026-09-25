"""Shared helpers for the dashboard."""
from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st

API_URL      = os.getenv("API_URL", "http://api:8000").rstrip("/")
DATA_ROOT    = Path(os.getenv("DATA_ROOT", "/app/data"))
MODELS_ROOT  = Path(os.getenv("MODELS_ROOT", "/app/models"))
REPORTS_ROOT = Path(os.getenv("REPORTS_ROOT", "/app/reports"))
CONFIGS_ROOT = Path(os.getenv("CONFIGS_ROOT", "/app/configs"))
TIMEOUT = 10


@st.cache_data(ttl=15, show_spinner=False)
def api_get(path: str) -> dict | None:
    try:
        r = requests.get(f"{API_URL}{path}", timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def api_post(path: str, payload: dict) -> tuple[dict | None, str | None]:
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json(), None
    except requests.HTTPError as exc:
        body = exc.response.text[:300] if exc.response is not None else ""
        return None, f"HTTP {exc.response.status_code if exc.response else '?'}: {body}"
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


def find_data_files() -> dict[str, Path]:
    files: dict[str, Path] = {}
    for sub in ("raw", "interim", "processed", "windows"):
        d = DATA_ROOT / sub
        if not d.exists():
            continue
        for f in sorted(d.glob("*.parquet")) + sorted(d.glob("*.csv")):
            files[f"{sub}/{f.name}"] = f
    return files


@st.cache_data(show_spinner=False)
def load_dataframe(path_str: str):
    import pandas as pd
    p = Path(path_str)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".csv":
        return pd.read_csv(p)
    return None
