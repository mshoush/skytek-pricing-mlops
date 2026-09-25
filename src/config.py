"""Load YAML configs and expose as plain dicts."""
from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import yaml

CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", "configs"))


def _load(name: str) -> dict:
    path = CONFIG_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


@cache
def schema() -> dict:
    return _load("schema.yaml")


@cache
def pipeline() -> dict:
    return _load("pipeline.yaml")


@cache
def models() -> dict:
    return _load("models.yaml")


@cache
def routing() -> dict:
    return _load("routing.yaml")


@cache
def drift() -> dict:
    return _load("drift_thresholds.yaml")


def reload() -> None:
    for fn in (schema, pipeline, models, routing, drift):
        fn.cache_clear()