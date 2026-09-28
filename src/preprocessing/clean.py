# """Preprocessing: parsing, contract checks, dedup, imputation.

# The raw parquet extract (`dataset2026.parquet`) ships the grade as the column
# `appearance` and embeds storage capacity inside `product_name`
# (e.g. "Skytek Edge Gen8 64GB"). The rest of the pipeline speaks the contract
# vocabulary defined in `configs/schema.yaml`: `grade`, `generation`, `storage_gb`.

# `_normalise_raw_schema` reconciles the two once, at the entry point, so every
# later stage can rely on the contract names.
# """
# from __future__ import annotations

# import re

# import pandas as pd

# from src import config, storage

# # ---------------------------------------------------------------------------
# # Product name parsing
# # ---------------------------------------------------------------------------

# _GEN_RE     = re.compile(r"Gen\s*(\d+)")
# _STORAGE_RE = re.compile(r"Gen\s*\d+\s+(\d+)\s*GB", re.IGNORECASE)


# def extract_generation(product_name: pd.Series) -> pd.Series:
#     """Pull the generation number out of e.g. 'Skytek Edge Gen8 64GB'."""
#     return (
#         product_name.astype(str)
#         .str.extract(_GEN_RE)[0]
#         .astype("Int64")
#     )


# def extract_storage(product_name: pd.Series) -> pd.Series:
#     """Pull the storage capacity (GB) out of e.g. 'Skytek Edge Gen8 64GB'."""
#     return pd.to_numeric(
#         product_name.astype(str).str.extract(_STORAGE_RE)[0],
#         errors="coerce",
#     )


# # ---------------------------------------------------------------------------
# # Schema normalisation
# # ---------------------------------------------------------------------------

# # Columns that must exist after normalisation, for every downstream stage.
# _REQUIRED_AFTER_NORMALISE = [
#     "product_name",
#     "sale_date",
#     "release_date",
#     "total_price",
#     "customer_type",
#     "generation",
#     "grade",
#     "storage_gb",
# ]


# def _normalise_raw_schema(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Reconcile the raw parquet schema with the contract vocabulary.

#     The raw extract uses `appearance` for grade and keeps storage embedded in
#     `product_name`; downstream code expects `grade`, `generation` and
#     `storage_gb`. Normalise once, here.
#     """
#     # appearance -> grade
#     if "grade" not in df.columns and "appearance" in df.columns:
#         df = df.rename(columns={"appearance": "grade"})

#     # generation <- product_name
#     if "generation" not in df.columns:
#         df["generation"] = extract_generation(df["product_name"])

#     # storage_gb <- product_name
#     if "storage_gb" not in df.columns:
#         df["storage_gb"] = extract_storage(df["product_name"])

#     missing = [c for c in _REQUIRED_AFTER_NORMALISE if c not in df.columns]
#     if missing:
#         raise ValueError(
#             f"after normalisation, raw data is missing required columns: {missing}. "
#             f"Got columns: {list(df.columns)}"
#         )

#     return df


# # ---------------------------------------------------------------------------
# # Contract validation
# # ---------------------------------------------------------------------------

# def _validate_contract(df: pd.DataFrame) -> None:
#     spec = config.schema()["contract"]

#     missing = [c for c in spec["required_columns"] if c not in df.columns]
#     if missing:
#         raise ValueError(f"missing required columns: {missing}")

#     for col in spec.get("non_negative", []):
#         if col not in df.columns:
#             raise ValueError(f"non_negative check references unknown column: {col}")
#         if (df[col].dropna() < 0).any():
#             raise ValueError(f"negative values in {col}")

#     allowed = spec.get("allowed_values", {})
#     for col, vals in allowed.items():
#         if col not in df.columns:
#             raise ValueError(f"allowed_values references unknown column: {col}")
#         bad = set(df[col].dropna().unique()) - set(vals)
#         if bad:
#             raise ValueError(f"{col} contains unexpected values: {bad}")


# # ---------------------------------------------------------------------------
# # Cleaning
# # ---------------------------------------------------------------------------

# def clean(raw: pd.DataFrame) -> pd.DataFrame:
#     df = _normalise_raw_schema(raw.copy())

#     df["sale_date"]    = pd.to_datetime(df["sale_date"])
#     df["release_date"] = pd.to_datetime(df["release_date"])

#     df["grade"]         = df["grade"].astype(str)
#     df["customer_type"] = df["customer_type"].astype(str)
#     df["storage_gb"]    = pd.to_numeric(df["storage_gb"], errors="coerce")

#     # Guard: if storage parsing failed entirely, fail loudly rather than
#     # letting the median-imputation line below raise an opaque IntCastingNaN.
#     if df["storage_gb"].isna().all():
#         raise ValueError(
#             "storage_gb could not be parsed from product_name for any row; "
#             "check the product_name pattern."
#         )

#     # deduplicate on natural key
#     key = [
#         "product_name",
#         "sale_date",
#         "storage_gb",
#         "customer_type",
#         "total_price",
#         "grade",
#     ]
#     df = df.drop_duplicates(subset=[k for k in key if k in df.columns])

#     # impute storage_gb by segment mode
#     seg = ["generation", "grade", "customer_type"]
#     mode = (
#         df.groupby(seg)["storage_gb"]
#         .transform(lambda s: s.mode().iloc[0] if not s.mode().empty else s.median())
#     )
#     df["storage_gb"] = (
#         df["storage_gb"]
#         .fillna(mode)
#         .fillna(df["storage_gb"].median())
#         .astype(int)
#     )

#     # drop rows we can't model
#     df = df.dropna(subset=["total_price", "sale_date"])
#     df = df[df["total_price"] > 0]

#     _validate_contract(df)
#     return df.reset_index(drop=True)


# # ---------------------------------------------------------------------------
# # Entry point
# # ---------------------------------------------------------------------------

# def run() -> None:
#     if storage.exists("raw", "dataset2026.parquet"):
#         raw = storage.read_parquet("raw", "dataset2026.parquet")
#     else:
#         raw = pd.read_parquet(config.schema()["dataset"]["source"])

#     cleaned = clean(raw)
#     storage.write_parquet(cleaned, "interim", "listings.parquet")
#     print(f"[preprocess] {len(raw)} -> {len(cleaned)} rows, contract_passed")

"""Preprocessing: parsing, contract checks, dedup, cleaning.

Mirrors the notebook's `clean_and_prepare` pipeline so that production and
the analysis notebook train on identical data.

Pipeline (in order):
    1. Normalise schema (appearance -> grade).
    2. Parse product_name with an anchored regex; drop unparseable rows.
    3. Drop total_price <= 0.
    4. Standardise dtypes; add sale_month, is_b2b, grade_ord.
    5. Deduplicate on the natural key.
    6. Inspect and (conditionally) trim the refund-like bottom price tail.
    7. Validate the schema contract.

What this module deliberately does NOT do:
    - Feature engineering (static / calendar / segment-dynamics features).
      Those live in `src/features/` so that the same feature code can be
      called by the notebook and by the production pipeline.
    - The log1p transform of the target. That is applied once, at the
      feature-engineering step, so the cleaned parquet stays in EUR.

Design notes:
    - The product-name regex is anchored. Anything that does not match is
      dropped and counted, never silently misassigned.
    - storage_gb is never imputed. A value we do not know is worse than a
      row we do not use.
    - The bottom 1% of prices is only trimmed if the diagnostics classify
      it as refund-like. The top 1% is never trimmed.
"""
from __future__ import annotations

import re

import pandas as pd

from src import config, storage

# ---------------------------------------------------------------------------
# Product-name parsing
# ---------------------------------------------------------------------------

# Anchored pattern. Do NOT relax this to `Gen\s*(\d+)`: a loose regex would
# match strings like "refurb Gen8 64GB" or "Gen8 replica" and silently assign
# a generation to a product we do not actually sell.
_PRODUCT_PATTERN = re.compile(
    r"^\s*Skytek\s+Edge\s+Gen(?P<gen>\d+)\s+(?P<storage>\d+)\s*GB\s*$"
)


def parse_product_name(series: pd.Series) -> pd.DataFrame:
    """Extract generation and storage (GB) from the free-text product_name.

    Rows that do not match the expected pattern surface as NaN rather than
    being silently misassigned; `clean()` drops them and prints a count.
    """
    extracted = (
        series.astype("string")
        .str.strip()
        .str.extract(_PRODUCT_PATTERN)
    )
    return pd.DataFrame(
        {
            "generation": pd.to_numeric(extracted["gen"], errors="coerce").astype("Int64"),
            "storage_gb": pd.to_numeric(extracted["storage"], errors="coerce").astype("Int64"),
        }
    )


# ---------------------------------------------------------------------------
# Schema normalisation
# ---------------------------------------------------------------------------

# Columns that must be present in the raw extract as-is.
_REQUIRED_RAW = [
    "product_name",
    "sale_date",
    "release_date",
    "total_price",
    "customer_type",
    "grade",
]

# After parse_product_name() has run, these must all exist.
_REQUIRED_AFTER_PARSE = _REQUIRED_RAW + [
    "generation",
    "storage_gb",
]

def _normalise_raw_schema(df: pd.DataFrame) -> pd.DataFrame:
    # Older extracts used `appearance` for grade; current extract ships
    # `grade` directly. Rename only if needed.
    if "grade" not in df.columns and "appearance" in df.columns:
        df = df.rename(columns={"appearance": "grade"})

    missing = [c for c in _REQUIRED_RAW if c not in df.columns]
    if missing:
        raise ValueError(
            f"raw data is missing required columns: {missing}. "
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
# Price-tail inspection
# ---------------------------------------------------------------------------

def inspect_and_trim_price_tails(
    frame: pd.DataFrame,
    drop_if_refund_like: bool = True,
    refund_zero_cost_fraction: float = 0.5,
) -> pd.DataFrame:
    """Inspect the extreme 1% tails of `total_price` before deciding what to do.

    The bottom 1% of prices are often refunds, warranty replacements, or
    cancelled orders. If a large share of them have total_cost == 0, they
    are almost certainly not real sales and they poison every segment
    median and rolling stat downstream. The top 1% are almost always
    genuine high-end configurations; dropping them would systematically
    under-price the exact devices Neptune is asking us to sell, so we
    never drop the top tail.

    `total_cost` is required to classify the bottom tail. If the column is
    not present in the incoming frame (new extract, renamed column), the
    trim is skipped with a printed reason rather than guessed.
    """
    out = frame.copy()
    if len(out) < 100:
        print("  tail inspection skipped (fewer than 100 rows)")
        return out

    if "total_cost" not in out.columns:
        print("  tail inspection skipped (total_cost column not present)")
        return out

    q01 = out.total_price.quantile(0.01)
    q99 = out.total_price.quantile(0.99)
    bottom = out[out.total_price <= q01]
    top = out[out.total_price >= q99]

    print("\n  --- price-tail inspection ---")
    print(f"  bottom-1% cutoff       : EUR {q01:,.2f}   (n={len(bottom):,})")
    print(f"  bottom-1% median cost  : EUR {bottom.total_cost.median():,.2f}")
    print(f"  bottom-1% zero-cost    : {(bottom.total_cost == 0).mean():.1%}")
    print(f"  top-1% cutoff          : EUR {q99:,.2f}   (n={len(top):,})")
    print(f"  top-1% median cost     : EUR {top.total_cost.median():,.2f}")

    bottom_zero_cost_frac = (bottom.total_cost == 0).mean()
    bottom_looks_like_refunds = bottom_zero_cost_frac >= refund_zero_cost_fraction

    if bottom_looks_like_refunds:
        print(
            f"  -> bottom-1% classified as REFUNDS "
            f"(zero-cost {bottom_zero_cost_frac:.1%})"
        )
    else:
        print(
            f"  -> bottom-1% classified as REAL "
            f"(zero-cost {bottom_zero_cost_frac:.1%})"
        )
    print("  -> top-1% classified as REAL -- NOT dropping")

    if drop_if_refund_like and bottom_looks_like_refunds:
        print(f"  dropping {len(bottom):,} bottom-1% rows")
        out = out[out.total_price > q01].reset_index(drop=True)

    return out


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

_GRADE_ORDER = {"Grade A": 0, "Grade B": 1, "Grade C": 2}

_DEDUP_KEY = [
    "product_name",
    "sale_date",
    "storage_gb",
    "customer_type",
    "total_price",
    "grade",
]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """End-to-end cleaning. Mirrors `clean_and_prepare` in the notebook.

    Every drop is counted and printed so data loss is visible, not silent.
    """
    out = _normalise_raw_schema(raw.copy())
    n0 = len(out)

    # ---- 1. typed dates early, they are needed for dedup -----------------
    out["sale_date"] = pd.to_datetime(out["sale_date"])
    out["release_date"] = pd.to_datetime(out["release_date"])

    # ---- 2. parse product_name into structured fields --------------------
    parsed = parse_product_name(out["product_name"])
    out["generation"] = parsed["generation"]
    out["storage_gb"] = parsed["storage_gb"]

    # Fail loudly if the parse step produced no usable rows at all —
    # otherwise the "drop NaN rows" step below would silently delete the
    # whole dataset.
    if out["generation"].notna().sum() == 0:
        raise ValueError(
            "parse_product_name() produced no valid generations. "
            f"First 5 product_name values: "
            f"{out['product_name'].head().tolist()}"
        )

    unparsed_gen = int(out["generation"].isna().sum())
    unparsed_sto = int(out["storage_gb"].isna().sum())

    unparsed_gen = int(out["generation"].isna().sum())
    unparsed_sto = int(out["storage_gb"].isna().sum())
    if unparsed_gen or unparsed_sto:
        print(
            f"  dropping rows with unparseable product_name "
            f"(generation NaN: {unparsed_gen:,}, storage NaN: {unparsed_sto:,})"
        )
    out = out[out["generation"].notna() & out["storage_gb"].notna()]

    # ---- 3. drop non-positive prices -------------------------------------
    n_price = int((out["total_price"] <= 0).sum())
    if n_price:
        print(f"  dropping {n_price:,} rows with total_price <= 0")
        out = out[out["total_price"] > 0]

    # ---- 4. standardise types --------------------------------------------
    out["generation"] = out["generation"].astype(int)
    out["storage_gb"] = out["storage_gb"].astype(int)
    out["grade"] = out["grade"].astype(str)
    out["customer_type"] = out["customer_type"].astype(str)

    out["sale_month"] = (
        out["sale_date"].dt.to_period("M").dt.to_timestamp()
    )
    out["is_b2b"] = (out["customer_type"] == "B2B").astype(int)

    out["grade_ord"] = out["grade"].map(_GRADE_ORDER).astype("Int64")
    bad_grades = int(out["grade_ord"].isna().sum())
    if bad_grades:
        raise ValueError(
            f"{bad_grades} rows have a grade outside {sorted(_GRADE_ORDER)}"
        )
    out["grade_ord"] = out["grade_ord"].astype(int)

    # ---- 5. deduplicate on the natural key -------------------------------
    n_before_dedup = len(out)
    dedup_cols = [k for k in _DEDUP_KEY if k in out.columns]
    out = out.drop_duplicates(subset=dedup_cols)
    n_dropped = n_before_dedup - len(out)
    if n_dropped:
        print(f"  deduplicated: {n_dropped:,} duplicate rows removed")

    # ---- 6. inspect and (conditionally) trim the bottom tail -------------
    out = inspect_and_trim_price_tails(out)

    # ---- 7. contract validation ------------------------------------------
    _validate_contract(out)

    if len(out) == 0:
        raise ValueError("cleaning produced an empty frame; check the inputs")

    print(f"  {n0:,} -> {len(out):,} rows retained ({len(out) / n0:.1%})")
    return out.reset_index(drop=True)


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


if __name__ == "__main__":
    run()