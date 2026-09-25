"""Preprocessing: parsing, contract checks, dedup, imputation.

The raw parquet extract (`dataset2026.parquet`) ships the grade as the column
`appearance` and embeds storage capacity inside `product_name`
(e.g. "Skytek Edge Gen8 64GB"). The rest of the pipeline speaks the contract
vocabulary defined in `configs/schema.yaml`: `grade`, `generation`, `storage_gb`.

`_normalise_raw_schema` reconciles the two once, at the entry point, so every
later stage can rely on the contract names.
"""
from __future__ import annotations

import re

import pandas as pd

from src import config, storage

# ---------------------------------------------------------------------------
# Product name parsing
# ---------------------------------------------------------------------------

_GEN_RE     = re.compile(r"Gen\s*(\d+)")
_STORAGE_RE = re.compile(r"Gen\s*\d+\s+(\d+)\s*GB", re.IGNORECASE)


def extract_generation(product_name: pd.Series) -> pd.Series:
    """Pull the generation number out of e.g. 'Skytek Edge Gen8 64GB'."""
    return (
        product_name.astype(str)
        .str.extract(_GEN_RE)[0]
        .astype("Int64")
    )


def extract_storage(product_name: pd.Series) -> pd.Series:
    """Pull the storage capacity (GB) out of e.g. 'Skytek Edge Gen8 64GB'."""
    return pd.to_numeric(
        product_name.astype(str).str.extract(_STORAGE_RE)[0],
        errors="coerce",
    )


# ---------------------------------------------------------------------------
# Schema normalisation
# ---------------------------------------------------------------------------

# Columns that must exist after normalisation, for every downstream stage.
_REQUIRED_AFTER_NORMALISE = [
    "product_name",
    "sale_date",
    "release_date",
    "total_price",
    "customer_type",
    "generation",
    "grade",
    "storage_gb",
]


def _normalise_raw_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reconcile the raw parquet schema with the contract vocabulary.

    The raw extract uses `appearance` for grade and keeps storage embedded in
    `product_name`; downstream code expects `grade`, `generation` and
    `storage_gb`. Normalise once, here.
    """
    # appearance -> grade
    if "grade" not in df.columns and "appearance" in df.columns:
        df = df.rename(columns={"appearance": "grade"})

    # generation <- product_name
    if "generation" not in df.columns:
        df["generation"] = extract_generation(df["product_name"])

    # storage_gb <- product_name
    if "storage_gb" not in df.columns:
        df["storage_gb"] = extract_storage(df["product_name"])

    missing = [c for c in _REQUIRED_AFTER_NORMALISE if c not in df.columns]
    if missing:
        raise ValueError(
            f"after normalisation, raw data is missing required columns: {missing}. "
            f"Got columns: {list(df.columns)}"
        )

    return df


# ---------------------------------------------------------------------------
# Contract validation
# ---------------------------------------------------------------------------

def _validate_contract(df: pd.DataFrame) -> None:
    spec = config.schema()["contract"]

    missing = [c for c in spec["required_columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    for col in spec.get("non_negative", []):
        if col not in df.columns:
            raise ValueError(f"non_negative check references unknown column: {col}")
        if (df[col].dropna() < 0).any():
            raise ValueError(f"negative values in {col}")

    allowed = spec.get("allowed_values", {})
    for col, vals in allowed.items():
        if col not in df.columns:
            raise ValueError(f"allowed_values references unknown column: {col}")
        bad = set(df[col].dropna().unique()) - set(vals)
        if bad:
            raise ValueError(f"{col} contains unexpected values: {bad}")


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = _normalise_raw_schema(raw.copy())

    df["sale_date"]    = pd.to_datetime(df["sale_date"])
    df["release_date"] = pd.to_datetime(df["release_date"])

    df["grade"]         = df["grade"].astype(str)
    df["customer_type"] = df["customer_type"].astype(str)
    df["storage_gb"]    = pd.to_numeric(df["storage_gb"], errors="coerce")

    # Guard: if storage parsing failed entirely, fail loudly rather than
    # letting the median-imputation line below raise an opaque IntCastingNaN.
    if df["storage_gb"].isna().all():
        raise ValueError(
            "storage_gb could not be parsed from product_name for any row; "
            "check the product_name pattern."
        )

    # deduplicate on natural key
    key = [
        "product_name",
        "sale_date",
        "storage_gb",
        "customer_type",
        "total_price",
        "grade",
    ]
    df = df.drop_duplicates(subset=[k for k in key if k in df.columns])

    # impute storage_gb by segment mode
    seg = ["generation", "grade", "customer_type"]
    mode = (
        df.groupby(seg)["storage_gb"]
        .transform(lambda s: s.mode().iloc[0] if not s.mode().empty else s.median())
    )
    df["storage_gb"] = (
        df["storage_gb"]
        .fillna(mode)
        .fillna(df["storage_gb"].median())
        .astype(int)
    )

    # drop rows we can't model
    df = df.dropna(subset=["total_price", "sale_date"])
    df = df[df["total_price"] > 0]

    _validate_contract(df)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run() -> None:
    if storage.exists("raw", "dataset2026.parquet"):
        raw = storage.read_parquet("raw", "dataset2026.parquet")
    else:
        raw = pd.read_parquet(config.schema()["dataset"]["source"])

    cleaned = clean(raw)
    storage.write_parquet(cleaned, "interim", "listings.parquet")
    print(f"[preprocess] {len(raw)} -> {len(cleaned)} rows, contract_passed")