"""Model families with graceful fallback if boosting libs are absent."""
from __future__ import annotations
from typing import Any
import importlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src import config


def _try_import(module: str):
    try:
        return importlib.import_module(module)
    except Exception:
        return None


def _preprocessor(numerical: list[str], categorical: list[str]) -> ColumnTransformer:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, numerical), ("cat", cat, categorical)])


def _wrap(spec: dict, module: str | None) -> Any:
    """Build an unfitted instance for a family spec."""
    cls_name = spec["class"]
    if module is None:
        if cls_name == "Ridge":
            return Ridge(**spec.get("params", {}))
        if cls_name == "LinearRegression":
            return LinearRegression(**spec.get("params", {}))
        raise ImportError(f"family {cls_name} requires optional dependency")
    mod = _try_import(module)
    if mod is None:
        # Fallback to Ridge for any boosting family we can't import
        return Ridge(alpha=1.0)
    return getattr(mod, cls_name)(**spec.get("params", {}))


def build_family(family: str, numerical: list[str], categorical: list[str]) -> Pipeline:
    spec = config.models()["families"][family]
    module = spec.get("module")
    est = _wrap(spec, module)
    return Pipeline([("prep", _preprocessor(numerical, categorical)), ("model", est)])


def available_families() -> list[str]:
    return list(config.models()["families"].keys())