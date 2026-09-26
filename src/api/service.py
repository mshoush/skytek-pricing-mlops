"""Serving logic: routing table + conformal q_hat + trained models on disk.

The API on startup calls `Service.load()`, which:
  1. Reads the routing table and conformal q_hat from `models/`.
  2. Loads each needed (population, channel, family) model from `models/store/`.
  3. Exposes `predict(...)` and `recent_actual(...)`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config, paths, storage
from src.conformal import weighted as conformal
from src.routing import selector

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))


@dataclass
class Prediction:
    price: float
    lo: float
    hi: float
    model_population: str
    model_channel: str
    model_family: str
    mae: float | None
    recent_actual: float | None
    flagged: bool


class Service:
    def __init__(self) -> None:
        self.routing: dict = {}
        self.q_hat: dict = {}
        self.models: dict[tuple[str, str, str], object] = {}
        self.smearing: dict[tuple[str, str, str], float] = {}
        self.reference_frame: pd.DataFrame | None = None
        self.numerical: list[str] = []
        self.categorical: list[str] = []
        self.recent_stats: dict[tuple[str, str, str, str], tuple[float, float]] = {}
        self.segment_features: dict[tuple[str, str, str, str], dict[str, float]] = {}
        self.reference_last_date: pd.Timestamp | None = None
        self.reference_median: float = 0.0
        self._loaded = False

    # ---- lifecycle ---------------------------------------------------------
    def load(self) -> None:
        self.routing = selector.load_routing_table()
        self.q_hat = conformal.load()
        self._load_models()
        self._load_reference()
        self._build_recent_stats()
        self._build_segment_features()
        s = config.schema()["features"]
        self.numerical = (s["numerical"]
                          + s.get("temporal", [])
                          + s.get("rolling", []))
        self.categorical = s["categorical"]
        self._loaded = True

    def _load_models(self) -> None:
        """Load model files from either store.

        v2 store (`store_v2/`) holds bundle dicts with a `family` key.
        v1 store (`store/`) holds raw sklearn Pipelines.

        Both can coexist: we load whichever directory exists, preferring
        v2 when both are present.
        """
        store = paths.model_store()
        if not store.exists():
            # fall back to the opposite store if the preferred one is empty
            alt = MODELS_DIR / ("store" if paths.is_v2() else "store_v2")
            if alt.exists() and any(alt.glob("*.joblib")):
                store = alt
            else:
                return
        self._loaded_store = str(store)

        for f in store.glob("*.joblib"):
            stem = f.stem
            try:
                pop, chan, fam = stem.split("__")
            except ValueError:
                continue
            obj = joblib.load(f)

            if isinstance(obj, dict) and "closure" in obj:
                # closure bundle — has feature_columns, cat_cols, closure
                self.models[(pop, chan, fam)] = obj
                self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))

            elif isinstance(obj, dict) and "model" in obj and "numerical" in obj:
                # legacy bundle — has numerical, categorical, family
                # unwrap to the raw sklearn Pipeline so Service.predict's
                # else-branch handles it like a v1 model
                self.models[(pop, chan, fam)] = obj["model"]
                self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))

            elif hasattr(obj, "predict"):
                # bare sklearn Pipeline
                self.models[(pop, chan, fam)] = obj
                self.smearing[(pop, chan, fam)] = 1.0

            else:
                continue

    def _load_reference(self) -> None:
        p = storage.path("processed", "features.parquet")
        if p.exists():
            self.reference_frame = pd.read_parquet(p)

    def _build_recent_stats(self) -> None:
        """Pre-aggregate per-segment stats over the trailing 30-day window.

        Called once at load(); converts per-predict O(N) reference scans
        into O(1) dict lookups.
        """
        if self.reference_frame is None or self.reference_frame.empty:
            return
        r = self.reference_frame
        self.reference_median = float(r["total_price"].median())
        cutoff = pd.Timestamp(r["sale_date"].max()) - pd.Timedelta(days=30)
        recent = r.loc[r["sale_date"] >= cutoff].copy()
        if recent.empty:
            return
        recent["generation"] = recent["generation"].astype(int)
        recent["grade"] = recent["grade"].astype(str)
        recent["customer_type"] = recent["customer_type"].astype(str)
        grp = (
            recent.groupby(["generation", "grade", "storage_gb", "customer_type"])
                  ["total_price"]
                  .agg(["mean", "size"])
        )
        for (gen, grade, storage_gb, cust), row in grp.iterrows():
            self.recent_stats[(str(gen), grade, str(storage_gb), cust)] = (
                float(row["mean"]), float(row["size"])
            )

    # ---- inference ---------------------------------------------------------

    def _build_segment_features(self) -> None:
        """Precompute per-segment seg_roll_3m_median + seg_slope_6m.

        Uses the last row of each segment in the reference frame. Those
        columns are already computed leakage-safe in features.parquet.
        """
        if self.reference_frame is None or self.reference_frame.empty:
            self.segment_features = {}
            return
        r = self.reference_frame.sort_values("sale_date")
        last = r.groupby(
            ["generation", "grade", "storage_gb", "customer_type"],
            observed=True, dropna=False,
        ).tail(1)
        self.segment_features = {}
        for _, row in last.iterrows():
            key = (str(row["generation"]), str(row["grade"]),
                   str(row["storage_gb"]), str(row["customer_type"]))
            self.segment_features[key] = {
                "seg_roll_3m_median": float(row.get("seg_roll_3m_median") or 0.0),
                "seg_slope_6m": float(row.get("seg_slope_6m") or 0.0),
            }
        self.reference_last_date = pd.Timestamp(r["sale_date"].max())

    def _feature_row(self, generation: int, storage_gb: int, grade: str,
                     customer_type: str, month: pd.Timestamp) -> pd.DataFrame:
        # derive age from release date for the generation
        release = {
            8: pd.Timestamp("2020-09-06"),
            10: pd.Timestamp("2022-09-10"),
            11: pd.Timestamp("2023-09-02"),
        }.get(generation, pd.Timestamp("2020-01-01"))
        age = max((month - release).days, 1)
        row = {
            "storage_gb": storage_gb,
            "months_on_market": age / 30.44,
            "age_at_sale_days": age,
            "generation": generation,
            "grade": grade,
            "customer_type": customer_type,
            "month_sin": np.sin(2 * np.pi * month.month / 12.0),
            "month_cos": np.cos(2 * np.pi * month.month / 12.0),
            "quarter": month.quarter,
        }
        # recent_price_30d / recent_volume_30d from the reference frame if available
        recent_price, recent_vol = self._recent_stats(generation, grade, storage_gb, customer_type)
        row["recent_price_30d"] = recent_price
        row["recent_volume_30d"] = recent_vol

        # --- segment-level features (from the reference frame) ---
        seg_key = (str(generation), str(grade), str(storage_gb), str(customer_type))
        seg = self.segment_features.get(seg_key, {})
        row["seg_roll_3m_median"] = float(
            seg.get("seg_roll_3m_median", recent_price or 300.0)
        )
        row["seg_slope_6m"] = float(seg.get("seg_slope_6m", 0.0))
        df = pd.DataFrame([row])
        for c in self.categorical:
            df[c] = df[c].astype("category")
        return df

    def _recent_stats(self, generation: int, grade: str, storage_gb: int, customer_type: str):
        key = (str(generation), str(grade), str(storage_gb), str(customer_type))
        return self.recent_stats.get(key, (self.reference_median, 0.0))

    def predict(self, generation: int, storage_gb: int, grade: str,
                customer_type: str, month: str | pd.Timestamp) -> Prediction:
        month = pd.Timestamp(month)
        route = selector.lookup(self.routing, generation, grade, storage_gb, customer_type)
        pop = route.get("population", "AllGen")
        chan = route.get("channel", "Combined")
        fam = route.get("family", "ridge")

        key = (pop, chan, fam)
        if key not in self.models:
            # Last-resort: build an untrained ridge on the fly won't help.
            # Fall back to the reference frame's median as a naive predictor.
            price = self._recent_stats(generation, grade, storage_gb, customer_type)[0] or 300.0
            return Prediction(price=price, lo=price * 0.8, hi=price * 1.2,
                              model_population=pop, model_channel=chan, model_family=fam,
                              mae=route.get("mae"), recent_actual=price, flagged=True)

        model = self.models[key]
        smear = self.smearing.get(key, 1.0)
        x = self._feature_row(generation, storage_gb, grade, customer_type, month)

        if isinstance(model, dict) and "family" in model:
            # v2 bundle → use the predictor module
            from src.api.predictor import bundle_predict
            row = x.iloc[0].to_dict()
            # rebind generation/grade/customer_type keys to their raw values
            row["generation"]    = generation
            row["grade"]         = grade
            row["customer_type"] = customer_type
            row["storage_gb"]    = storage_gb
            price = float(bundle_predict(model, row))
        else:
            # v1 sklearn Pipeline
            pred_log = float(model.predict(x[self.numerical + self.categorical])[0])
            price = float(np.exp(pred_log) * smear)

        q = conformal.lookup(self.q_hat, generation, grade, storage_gb, customer_type)
        lo = max(price - q, 1.0)
        hi = price + q

        recent, _ = self._recent_stats(generation, grade, storage_gb, customer_type)
        divergence = abs(price - recent) / recent * 100 if recent else 0.0
        flagged = divergence > config.pipeline()["review"]["flag_if_divergence_from_recent_pct"]

        return Prediction(price=price, lo=lo, hi=hi,
                          model_population=pop, model_channel=chan, model_family=fam,
                          mae=route.get("mae"), recent_actual=recent, flagged=flagged)

    def model_info(self) -> dict:
        return {
            "n_models": len(self.models),
            "n_routes": len(self.routing),
            "n_q_hat": len(self.q_hat),
        }


@lru_cache(maxsize=1)
def get_service() -> Service:
    s = Service()
    try:
        s.load()
    except Exception as e:  # pragma: no cover
        print(f"[api] service load failed: {e}")
    return s