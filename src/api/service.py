# # """Serving logic: routing table + conformal q_hat + trained models on disk.

# # The API on startup calls `Service.load()`, which:
# #   1. Reads the routing table and conformal q_hat from `models/`.
# #   2. Loads each needed (population, channel, family) model from `models/store/`.
# #   3. Exposes `predict(...)` and `recent_actual(...)`.
# # """
# # from __future__ import annotations

# # import os
# # from dataclasses import dataclass
# # from functools import lru_cache
# # from pathlib import Path

# # import joblib
# # import numpy as np
# # import pandas as pd

# # from src import config, paths, storage
# # from src.conformal import weighted as conformal
# # from src.routing import selector

# # MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))


# # @dataclass
# # class Prediction:
# #     price: float
# #     lo: float
# #     hi: float
# #     model_population: str
# #     model_channel: str
# #     model_family: str
# #     mae: float | None
# #     recent_actual: float | None
# #     flagged: bool


# # class Service:
# #     def __init__(self) -> None:
# #         self.routing: dict = {}
# #         self.q_hat: dict = {}
# #         self.models: dict[tuple[str, str, str], object] = {}
# #         self.smearing: dict[tuple[str, str, str], float] = {}
# #         self.reference_frame: pd.DataFrame | None = None
# #         self.numerical: list[str] = []
# #         self.categorical: list[str] = []
# #         self.recent_stats: dict[tuple[str, str, str, str], tuple[float, float]] = {}
# #         self.segment_features: dict[tuple[str, str, str, str], dict[str, float]] = {}
# #         self.reference_last_date: pd.Timestamp | None = None
# #         self.reference_median: float = 0.0
# #         self._loaded = False

# #     # ---- lifecycle ---------------------------------------------------------
# #     def load(self) -> None:
# #         self.routing = selector.load_routing_table()
# #         self.q_hat = conformal.load()
# #         self._load_models()
# #         self._load_reference()
# #         self._build_recent_stats()
# #         self._build_segment_features()
# #         s = config.schema()["features"]
# #         self.numerical = (s["numerical"]
# #                           + s.get("temporal", [])
# #                           + s.get("rolling", []))
# #         self.categorical = s["categorical"]
# #         self._loaded = True

# #     def _load_models(self) -> None:
# #         """Load model files from either store.

# #         v2 store (`store_v2/`) holds bundle dicts with a `family` key.
# #         v1 store (`store/`) holds raw sklearn Pipelines.

# #         Both can coexist: we load whichever directory exists, preferring
# #         v2 when both are present.
# #         """
# #         store = paths.model_store()
# #         if not store.exists():
# #             # fall back to the opposite store if the preferred one is empty
# #             alt = MODELS_DIR / ("store" if paths.is_v2() else "store_v2")
# #             if alt.exists() and any(alt.glob("*.joblib")):
# #                 store = alt
# #             else:
# #                 return
# #         self._loaded_store = str(store)

# #         for f in store.glob("*.joblib"):
# #             stem = f.stem
# #             try:
# #                 pop, chan, fam = stem.split("__")
# #             except ValueError:
# #                 continue
# #             obj = joblib.load(f)

# #             if isinstance(obj, dict) and "closure" in obj:
# #                 # closure bundle — has feature_columns, cat_cols, closure
# #                 self.models[(pop, chan, fam)] = obj
# #                 self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))

# #             elif isinstance(obj, dict) and "model" in obj and "numerical" in obj:
# #                 # legacy bundle — has numerical, categorical, family
# #                 # unwrap to the raw sklearn Pipeline so Service.predict's
# #                 # else-branch handles it like a v1 model
# #                 self.models[(pop, chan, fam)] = obj["model"]
# #                 self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))

# #             elif hasattr(obj, "predict"):
# #                 # bare sklearn Pipeline
# #                 self.models[(pop, chan, fam)] = obj
# #                 self.smearing[(pop, chan, fam)] = 1.0

# #             else:
# #                 continue

# #     def _load_reference(self) -> None:
# #         p = storage.path("processed", "features.parquet")
# #         if p.exists():
# #             self.reference_frame = pd.read_parquet(p)

# #     def _build_recent_stats(self) -> None:
# #         """Pre-aggregate per-segment stats over the trailing 30-day window.

# #         Called once at load(); converts per-predict O(N) reference scans
# #         into O(1) dict lookups.
# #         """
# #         if self.reference_frame is None or self.reference_frame.empty:
# #             return
# #         r = self.reference_frame
# #         self.reference_median = float(r["total_price"].median())
# #         cutoff = pd.Timestamp(r["sale_date"].max()) - pd.Timedelta(days=30)
# #         recent = r.loc[r["sale_date"] >= cutoff].copy()
# #         if recent.empty:
# #             return
# #         recent["generation"] = recent["generation"].astype(int)
# #         recent["grade"] = recent["grade"].astype(str)
# #         recent["customer_type"] = recent["customer_type"].astype(str)
# #         grp = (
# #             recent.groupby(["generation", "grade", "storage_gb", "customer_type"])
# #                   ["total_price"]
# #                   .agg(["mean", "size"])
# #         )
# #         for (gen, grade, storage_gb, cust), row in grp.iterrows():
# #             self.recent_stats[(str(gen), grade, str(storage_gb), cust)] = (
# #                 float(row["mean"]), float(row["size"])
# #             )

# #     # ---- inference ---------------------------------------------------------

# #     def _build_segment_features(self) -> None:
# #         """Precompute per-segment seg_roll_3m_median + seg_slope_6m.

# #         Uses the last row of each segment in the reference frame. Those
# #         columns are already computed leakage-safe in features.parquet.
# #         """
# #         if self.reference_frame is None or self.reference_frame.empty:
# #             self.segment_features = {}
# #             return
# #         r = self.reference_frame.sort_values("sale_date")
# #         last = r.groupby(
# #             ["generation", "grade", "storage_gb", "customer_type"],
# #             observed=True, dropna=False,
# #         ).tail(1)
# #         self.segment_features = {}
# #         for _, row in last.iterrows():
# #             key = (str(row["generation"]), str(row["grade"]),
# #                    str(row["storage_gb"]), str(row["customer_type"]))
# #             self.segment_features[key] = {
# #                 "seg_roll_3m_median": float(row.get("seg_roll_3m_median") or 0.0),
# #                 "seg_slope_6m": float(row.get("seg_slope_6m") or 0.0),
# #             }
# #         self.reference_last_date = pd.Timestamp(r["sale_date"].max())

# #     def _feature_row(self, generation: int, storage_gb: int, grade: str,
# #                      customer_type: str, month: pd.Timestamp) -> pd.DataFrame:
# #         # derive age from release date for the generation
# #         release = {
# #             8: pd.Timestamp("2020-09-06"),
# #             10: pd.Timestamp("2022-09-10"),
# #             11: pd.Timestamp("2023-09-02"),
# #         }.get(generation, pd.Timestamp("2020-01-01"))
# #         age = max((month - release).days, 1)
# #         row = {
# #             "storage_gb": storage_gb,
# #             "age_months": age / 30.44,
# #             "age_at_sale_days": age,
# #             "generation": generation,
# #             "grade": grade,
# #             "customer_type": customer_type,
# #             "month_sin": np.sin(2 * np.pi * month.month / 12.0),
# #             "month_cos": np.cos(2 * np.pi * month.month / 12.0),
# #             "quarter": month.quarter,
# #         }
# #         # recent_price_30d / recent_volume_30d from the reference frame if available
# #         recent_price, recent_vol = self._recent_stats(generation, grade, storage_gb, customer_type)
# #         row["recent_price_30d"] = recent_price
# #         row["recent_volume_30d"] = recent_vol

# #         # --- segment-level features (from the reference frame) ---
# #         seg_key = (str(generation), str(grade), str(storage_gb), str(customer_type))
# #         seg = self.segment_features.get(seg_key, {})
# #         row["seg_roll_3m_median"] = float(
# #             seg.get("seg_roll_3m_median", recent_price or 300.0)
# #         )
# #         row["seg_slope_6m"] = float(seg.get("seg_slope_6m", 0.0))
# #         df = pd.DataFrame([row])
# #         for c in self.categorical:
# #             df[c] = df[c].astype("category")
# #         return df

# #     def _recent_stats(self, generation: int, grade: str, storage_gb: int, customer_type: str):
# #         key = (str(generation), str(grade), str(storage_gb), str(customer_type))
# #         return self.recent_stats.get(key, (self.reference_median, 0.0))

# #     def predict(self, generation: int, storage_gb: int, grade: str,
# #                 customer_type: str, month: str | pd.Timestamp) -> Prediction:
# #         month = pd.Timestamp(month)
# #         route = selector.lookup(self.routing, generation, grade, storage_gb, customer_type)
# #         pop = route.get("population", "AllGen")
# #         chan = route.get("channel", "Combined")
# #         fam = route.get("family", "ridge")

# #         key = (pop, chan, fam)
# #         if key not in self.models:
# #             # Last-resort: build an untrained ridge on the fly won't help.
# #             # Fall back to the reference frame's median as a naive predictor.
# #             price = self._recent_stats(generation, grade, storage_gb, customer_type)[0] or 300.0
# #             return Prediction(price=price, lo=price * 0.8, hi=price * 1.2,
# #                               model_population=pop, model_channel=chan, model_family=fam,
# #                               mae=route.get("mae"), recent_actual=price, flagged=True)

# #         model = self.models[key]
# #         smear = self.smearing.get(key, 1.0)
# #         x = self._feature_row(generation, storage_gb, grade, customer_type, month)

# #         if isinstance(model, dict) and "family" in model:
# #             # v2 bundle → use the predictor module
# #             from src.api.predictor import bundle_predict
# #             row = x.iloc[0].to_dict()
# #             # rebind generation/grade/customer_type keys to their raw values
# #             row["generation"]    = generation
# #             row["grade"]         = grade
# #             row["customer_type"] = customer_type
# #             row["storage_gb"]    = storage_gb
# #             price = float(bundle_predict(model, row))
# #         else:
# #             # v1 sklearn Pipeline
# #             pred_log = float(model.predict(x[self.numerical + self.categorical])[0])
# #             price = float(np.exp(pred_log) * smear)

# #         q = conformal.lookup(self.q_hat, generation, grade, storage_gb, customer_type)
# #         lo = max(price - q, 1.0)
# #         hi = price + q

# #         recent, _ = self._recent_stats(generation, grade, storage_gb, customer_type)
# #         divergence = abs(price - recent) / recent * 100 if recent else 0.0
# #         flagged = divergence > config.pipeline()["review"]["flag_if_divergence_from_recent_pct"]

# #         return Prediction(price=price, lo=lo, hi=hi,
# #                           model_population=pop, model_channel=chan, model_family=fam,
# #                           mae=route.get("mae"), recent_actual=recent, flagged=flagged)

# #     def model_info(self) -> dict:
# #         return {
# #             "n_models": len(self.models),
# #             "n_routes": len(self.routing),
# #             "n_q_hat": len(self.q_hat),
# #         }


# # @lru_cache(maxsize=1)
# # def get_service() -> Service:
# #     s = Service()
# #     try:
# #         s.load()
# #     except Exception as e:  # pragma: no cover
# #         print(f"[api] service load failed: {e}")
# #     return s


# """Serving logic: routing table + conformal q_hat + trained models on disk.

# The API on startup calls `Service.load()`, which:
#   1. Reads the routing table and conformal q_hat from `models/`.
#   2. Loads each needed (population, channel, family) model from the active store.
#   3. Exposes `predict(...)` and `recent_actual(...)`.

# CORRECTED vs. the previous version:
#   - `_feature_row` now produces every feature the notebook trains on
#     (STATIC + CATEGORICAL + SEGMENT), matching FULL_FEATURES in
#     skytek_pricing.py exactly. Previously it produced a v1-shaped row and
#     crashed with `KeyError: 'grade_ord'`.
#   - Segment statistics are recomputed at load time as of the last observed
#     month (mirrors the notebook's `latest_segment_stats`).
#   - Generation-level constants (launch price, country mode, colour mode,
#     release date) are derived once from features.parquet.
#   - The bundle `family` field is normalised to the CamelCase names
#     expected by `predictor.bundle_predict` (routing gives snake_case).
#   - All bundle shapes are loaded:
#       * v2 family bundle   : {"family", "feature_columns", "model", "encoder", ...}
#       * v2 closure bundle  : {"closure", "feature_columns", "cat_cols", ...}
#       * v1 legacy bundle   : {"model", "numerical", "categorical", ...}
#       * bare sklearn object: has .predict()
# """
# from __future__ import annotations

# import os
# from dataclasses import dataclass
# from functools import lru_cache
# from pathlib import Path

# import joblib
# import numpy as np
# import pandas as pd

# from src import config, paths, storage
# from src.conformal import weighted as conformal
# from src.routing import selector

# MODELS_DIR = Path(os.environ.get("MODELS_DIR", "models"))

# # ---------------------------------------------------------------------------
# # Canonical feature lists — must match the Skytek pricing notebook
# # ---------------------------------------------------------------------------
# STATIC_FEATURES = [
#     "age_months", "log_launch_price", "grade_ord", "storage_gb", "ym_idx",
# ]
# CATEGORICAL_FEATURES = [
#     "generation", "customer_type",
#     "gen_grade", "channel_grade",
#     "gen_storage", "gen_customer", "storage_appearance",
#     "sale_country", "color",
# ]
# SEGMENT_FEATURES = [
#     "seg_prev_month_median", "seg_roll_3m_median", "seg_roll_6m_median",
#     "seg_momentum_3m", "seg_slope_6m",
# ]
# FULL_FEATURES = STATIC_FEATURES + CATEGORICAL_FEATURES + SEGMENT_FEATURES

# GRADE_ORDER = {"Grade A": 0, "Grade B": 1, "Grade C": 2}

# _RELEASE_FALLBACK = {
#     8:  pd.Timestamp("2020-09-06"),
#     10: pd.Timestamp("2022-09-10"),
#     11: pd.Timestamp("2023-09-02"),
# }

# # routing returns snake_case family; predictor.bundle_predict expects CamelCase
# _FAMILY_ALIASES = {
#     "naive_decay":              "NaiveDecay",
#     "recent_median":            "RecentMedian",
#     "rolling_ridge":            "RollingTrendRegression",
#     "rolling_catboost":         "CatBoost",
#     "rolling_catboost_tuned":   "CatBoost",
#     "rolling_catboost_mono":    "CatBoost_MonotonicAge",
# }


# def _normalise_family(name: str | None) -> str | None:
#     if name is None:
#         return None
#     return _FAMILY_ALIASES.get(str(name).lower(), name)


# @dataclass
# class Prediction:
#     price: float
#     lo: float
#     hi: float
#     model_population: str
#     model_channel: str
#     model_family: str
#     mae: float | None
#     recent_actual: float | None
#     flagged: bool


# class Service:
#     def __init__(self) -> None:
#         self.routing: dict = {}
#         self.q_hat: dict = {}
#         self.models: dict[tuple[str, str, str], object] = {}
#         self.smearing: dict[tuple[str, str, str], float] = {}
#         self.reference_frame: pd.DataFrame | None = None

#         # Canonical — do NOT source from config.schema()["features"]; that
#         # schema has drifted from the notebook's FULL_FEATURES.
#         self.numerical: list[str] = list(STATIC_FEATURES + SEGMENT_FEATURES)
#         self.categorical: list[str] = list(CATEGORICAL_FEATURES)

#         self.recent_stats: dict[tuple[str, str, str, str], tuple[float, float]] = {}
#         self.segment_features: dict[tuple[str, str, str, str], dict[str, float]] = {}

#         self.min_date: pd.Timestamp | None = None
#         self.reference_last_date: pd.Timestamp | None = None
#         self.reference_median: float = 0.0
#         self.launch_map: dict[int, float] = {}
#         self.release_map: dict[int, pd.Timestamp] = {}
#         self.country_mode: dict[int, str] = {}
#         self.color_mode: dict[int, str] = {}

#         self._loaded = False
#         self._loaded_store: str | None = None

#     # ---- lifecycle ---------------------------------------------------------
#     def load(self) -> None:
#         self.routing = selector.load_routing_table()
#         self.q_hat = conformal.load()
#         self._load_models()
#         self._load_reference()
#         self._build_recent_stats()
#         self._build_segment_features()
#         self._build_generation_lookups()
#         self._loaded = True

#     def _load_models(self) -> None:
#         store = paths.model_store()
#         if not store.exists():
#             alt = MODELS_DIR / ("store" if paths.is_v2() else "store_v2")
#             if alt.exists() and any(alt.glob("*.joblib")):
#                 store = alt
#             else:
#                 print(f"[api] no model store found at {store}")
#                 return
#         self._loaded_store = str(store)

#         for f in store.glob("*.joblib"):
#             stem = f.stem
#             try:
#                 pop, chan, fam = stem.split("__")
#             except ValueError:
#                 continue
#             try:
#                 obj = joblib.load(f)
#             except Exception as e:
#                 print(f"[api] failed to load {f.name}: {e}")
#                 continue

#             if isinstance(obj, dict) and "family" in obj:
#                 # v2 bundle — normalise the family field once, here, so
#                 # downstream dispatch in predictor.bundle_predict works.
#                 obj = dict(obj)
#                 obj["family"] = _normalise_family(obj["family"])
#                 self.models[(pop, chan, fam)] = obj
#                 self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))
#             elif isinstance(obj, dict) and "closure" in obj:
#                 self.models[(pop, chan, fam)] = obj
#                 self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))
#             elif isinstance(obj, dict) and "model" in obj and "numerical" in obj:
#                 self.models[(pop, chan, fam)] = obj["model"]
#                 self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))
#             elif hasattr(obj, "predict"):
#                 self.models[(pop, chan, fam)] = obj
#                 self.smearing[(pop, chan, fam)] = 1.0
#             else:
#                 print(f"[api] unrecognised bundle shape in {f.name}: {type(obj)}")

#     def _load_reference(self) -> None:
#         p = storage.path("processed", "features.parquet")
#         if not p.exists():
#             print(f"[api] reference frame not found at {p}")
#             return
#         df = pd.read_parquet(p)
#         if df.empty:
#             return
#         if "sale_month" not in df.columns:
#             df["sale_month"] = (
#                 pd.to_datetime(df["sale_date"]).dt.to_period("M").dt.to_timestamp()
#             )
#         self.reference_frame = df
#         self.min_date = pd.Timestamp(df["sale_date"].min())
#         self.reference_last_date = pd.Timestamp(df["sale_date"].max())

#     def _build_recent_stats(self) -> None:
#         if self.reference_frame is None or self.reference_frame.empty:
#             return
#         r = self.reference_frame
#         self.reference_median = float(r["total_price"].median())
#         cutoff = pd.Timestamp(r["sale_date"].max()) - pd.Timedelta(days=30)
#         recent = r.loc[r["sale_date"] >= cutoff]
#         if recent.empty:
#             return
#         # `appearance` is the notebook's column name for grade
#         grade_col = "appearance" if "appearance" in recent.columns else "grade"
#         grp = (
#             recent.groupby(["generation", grade_col, "storage_gb", "customer_type"])
#                   ["total_price"].agg(["median", "size"])
#         )
#         for (gen, grade, storage_gb, cust), row in grp.iterrows():
#             self.recent_stats[(str(gen), str(grade), str(storage_gb), str(cust))] = (
#                 float(row["median"]), float(row["size"])
#             )

#     def _build_segment_features(self) -> None:
#         if self.reference_frame is None or self.reference_frame.empty:
#             return
#         r = self.reference_frame
#         grade_col = "appearance" if "appearance" in r.columns else "grade"

#         as_of = pd.Timestamp(r["sale_date"].max()).to_period("M").to_timestamp()
#         hist = r[r["sale_month"] <= as_of]
#         if hist.empty:
#             return

#         keys = ["generation", grade_col, "storage_gb", "customer_type"]
#         seg_month = (
#             hist.groupby(keys + ["sale_month"], observed=True)["total_price"]
#                 .median().rename("median").reset_index()
#                 .sort_values(keys + ["sale_month"])
#         )
#         seg_month["log_med"] = np.log(seg_month["median"].clip(lower=1e-12))

#         for key, g in seg_month.groupby(keys, observed=True):
#             g = g.sort_values("sale_month").reset_index(drop=True)
#             if g.empty:
#                 continue

#             last3 = g.tail(3)
#             last6 = g.tail(6)
#             roll_3m = float(last3["median"].median())
#             roll_6m = float(last6["median"].median())
#             momentum = (roll_3m / roll_6m) - 1.0 if roll_6m > 0 else 0.0

#             if len(last6) >= 3:
#                 x = ((last6["sale_month"] - last6["sale_month"].iloc[0])
#                      .dt.days / 30.44).to_numpy()
#                 y = last6["log_med"].to_numpy()
#                 if len(np.unique(x)) >= 2 and np.isfinite(x).all() and np.isfinite(y).all():
#                     slope = float(np.polyfit(x, y, 1)[0])
#                 else:
#                     slope = 0.0
#             else:
#                 slope = 0.0

#             self.segment_features[(str(key[0]), str(key[1]), str(key[2]), str(key[3]))] = {
#                 "seg_prev_month_median": float(g["median"].iloc[-1]),
#                 "seg_roll_3m_median":    roll_3m,
#                 "seg_roll_6m_median":    roll_6m,
#                 "seg_momentum_3m":       momentum,
#                 "seg_slope_6m":          slope,
#             }

#     def _build_generation_lookups(self) -> None:
#         if self.reference_frame is None or self.reference_frame.empty:
#             self.release_map = dict(_RELEASE_FALLBACK)
#             return

#         r = self.reference_frame
#         self.launch_map = (
#             r.groupby("generation")["launch_price"].median().to_dict()
#         )
#         self.release_map = dict(_RELEASE_FALLBACK)
#         for g, sub in r.groupby("generation"):
#             rd = pd.to_datetime(sub["release_date"]).min()
#             if pd.notna(rd):
#                 self.release_map[int(g)] = pd.Timestamp(rd)

#         def _safe_mode(s: pd.Series, default: str) -> str:
#             m = s.dropna().mode()
#             return str(m.iloc[0]) if not m.empty else default

#         self.country_mode = {
#             int(g): _safe_mode(sub["sale_country"], "FRA")
#             for g, sub in r.groupby("generation")
#         }
#         self.color_mode = {
#             int(g): _safe_mode(sub["color"], "Black")
#             for g, sub in r.groupby("generation")
#         }

#     # ---- inference ---------------------------------------------------------

#     def _feature_row(
#         self,
#         generation: int,
#         storage_gb: int,
#         grade: str,
#         customer_type: str,
#         month: pd.Timestamp,
#         bundle: object | None = None,
#     ) -> pd.DataFrame:
#         """Build a 1-row DataFrame with every feature the notebook trains on."""
#         if grade not in GRADE_ORDER:
#             raise ValueError(f"Unknown grade: {grade!r}")

#         month = pd.Timestamp(month).to_period("M").to_timestamp()
#         release = self.release_map.get(generation)
#         if release is None:
#             raise ValueError(f"No release date for generation {generation}")

#         # --- static identity ---
#         age_months = (month - release).days / 30.44
#         launch_price = float(self.launch_map.get(generation, 300.0))
#         log_launch_price = float(np.log1p(launch_price))
#         min_date = self.min_date if self.min_date is not None else month
#         ym_idx = (month.year - min_date.year) * 12 + (month.month - min_date.month)
#         grade_ord = GRADE_ORDER[grade]

#         # --- composition / interactions ---
#         gen_grade          = f"{generation}_{grade}"
#         channel_grade      = f"{customer_type}_{grade}"
#         gen_storage        = f"{generation}_{storage_gb}"
#         gen_customer       = f"{generation}_{customer_type}"
#         storage_appearance = f"{storage_gb}_{grade}"

#         # --- generation-level categoricals ---
#         sale_country = self.country_mode.get(generation, "FRA")
#         color        = self.color_mode.get(generation, "Black")

#         # --- segment dynamics (as of the last observed month) ---
#         seg_key = (str(generation), str(grade), str(storage_gb), str(customer_type))
#         seg = self.segment_features.get(seg_key, {})

#         recent_price, _ = self._recent_stats(generation, grade, storage_gb, customer_type)
#         fallback = recent_price if recent_price else self.reference_median

#         row = {
#             # STATIC_FEATURES
#             "age_months":       age_months,
#             "log_launch_price": log_launch_price,
#             "grade_ord":        grade_ord,
#             "storage_gb":       storage_gb,
#             "ym_idx":           ym_idx,
#             # CATEGORICAL_FEATURES
#             "generation":         generation,
#             "customer_type":      customer_type,
#             "gen_grade":          gen_grade,
#             "channel_grade":      channel_grade,
#             "gen_storage":        gen_storage,
#             "gen_customer":       gen_customer,
#             "storage_appearance": storage_appearance,
#             "sale_country":       sale_country,
#             "color":              color,
#             # SEGMENT_FEATURES
#             "seg_prev_month_median": float(seg.get("seg_prev_month_median", fallback)),
#             "seg_roll_3m_median":    float(seg.get("seg_roll_3m_median",    fallback)),
#             "seg_roll_6m_median":    float(seg.get("seg_roll_6m_median",    fallback)),
#             "seg_momentum_3m":       float(seg.get("seg_momentum_3m",       0.0)),
#             "seg_slope_6m":          float(seg.get("seg_slope_6m",          0.0)),
#         }

#         df = pd.DataFrame([row])

#         # Restrict to the model's exact feature_columns when the bundle has them
#         if isinstance(bundle, dict):
#             feature_columns = bundle.get("feature_columns")
#             if feature_columns:
#                 missing = [c for c in feature_columns if c not in df.columns]
#                 if missing:
#                     raise ValueError(
#                         f"Feature row missing columns the model expects: {missing}. "
#                         f"Available: {sorted(df.columns)}"
#                     )
#                 df = df[feature_columns]

#         # Categorical dtype for CatBoost's cat_features
#         for c in CATEGORICAL_FEATURES:
#             if c in df.columns:
#                 df[c] = df[c].astype("category")

#         return df

#     def _recent_stats(self, generation: int, grade: str, storage_gb: int, customer_type: str):
#         key = (str(generation), str(grade), str(storage_gb), str(customer_type))
#         return self.recent_stats.get(key, (self.reference_median, 0.0))

#     def predict(self, generation: int, storage_gb: int, grade: str,
#                 customer_type: str, month: str | pd.Timestamp) -> Prediction:
#         month = pd.Timestamp(month)
#         route = selector.lookup(self.routing, generation, grade, storage_gb, customer_type)
#         pop  = route.get("population", "AllGen")
#         chan = route.get("channel", "Combined")
#         fam  = route.get("family", "rolling_ridge")

#         key = (pop, chan, fam)
#         if key not in self.models:
#             price = self._recent_stats(generation, grade, storage_gb, customer_type)[0] or 300.0
#             return Prediction(
#                 price=price, lo=price * 0.8, hi=price * 1.2,
#                 model_population=pop, model_channel=chan, model_family=fam,
#                 mae=route.get("mae"), recent_actual=price, flagged=True,
#             )

#         model = self.models[key]
#         smear = self.smearing.get(key, 1.0)
#         x = self._feature_row(generation, storage_gb, grade, customer_type,
#                               month, bundle=model)

#         if isinstance(model, dict) and "family" in model:
#             # v2 bundle — family already normalised in _load_models
#             from src.api.predictor import bundle_predict
#             row = x.iloc[0].to_dict()
#             row["generation"]    = generation
#             row["grade"]         = grade
#             row["customer_type"] = customer_type
#             row["storage_gb"]    = storage_gb
#             price = float(bundle_predict(model, row))
#         elif isinstance(model, dict) and "closure" in model:
#             from src.api.predictor import bundle_predict
#             row = x.iloc[0].to_dict()
#             price = float(bundle_predict(model, row))
#         else:
#             # v1 sklearn Pipeline — uses the encoded feature matrix
#             pred_log = float(model.predict(x[self.numerical + self.categorical])[0])
#             price = float(np.exp(pred_log) * smear)

#         q = conformal.lookup(self.q_hat, generation, grade, storage_gb, customer_type)
#         lo = max(price - q, 1.0)
#         hi = price + q

#         recent, _ = self._recent_stats(generation, grade, storage_gb, customer_type)
#         divergence = abs(price - recent) / recent * 100 if recent else 0.0
#         flagged = divergence > config.pipeline()["review"]["flag_if_divergence_from_recent_pct"]

#         return Prediction(
#             price=price, lo=lo, hi=hi,
#             model_population=pop, model_channel=chan, model_family=fam,
#             mae=route.get("mae"), recent_actual=recent, flagged=flagged,
#         )

#     def model_info(self) -> dict:
#         return {
#             "n_models":       len(self.models),
#             "n_routes":       len(self.routing),
#             "n_q_hat":        len(self.q_hat),
#             "loaded_store":   self._loaded_store,
#             "reference_rows": int(len(self.reference_frame))
#                               if self.reference_frame is not None else 0,
#         }


# @lru_cache(maxsize=1)
# def get_service() -> Service:
#     s = Service()
#     try:
#         s.load()
#     except Exception as e:  # pragma: no cover
#         print(f"[api] service load failed: {e}")
#     return s

"""Serving logic: routing table + conformal q_hat + trained models on disk.

The API on startup calls `Service.load()`, which:
  1. Reads the routing table and conformal q_hat from `models/`.
  2. Loads each needed (population, channel, family) model from the active store.
  3. Exposes `predict(...)` and `recent_actual(...)`.

Feature contract
----------------
Every model in `store_v2/` must be trained on the notebook's v2 feature
set (see `skytek_pricing.py` section 8):

    STATIC_FEATURES      (5) : age_months, log_launch_price, grade_ord,
                                storage_gb, ym_idx
    CATEGORICAL_FEATURES (9) : generation, customer_type, gen_grade,
                                channel_grade, gen_storage, gen_customer,
                                storage_appearance, sale_country, color
    SEGMENT_FEATURES     (5) : seg_prev_month_median, seg_roll_3m_median,
                                seg_roll_6m_median, seg_momentum_3m,
                                seg_slope_6m

`_feature_row` builds exactly this 19-feature row. Legacy v1 bundles that
expect other columns (months_on_market, recent_price_30d, ...) are still
loaded so the demo keeps working, but the API logs a WARNING at startup
listing every legacy bundle so they can be retrained and removed.

Transitional shim
-----------------
The block marked `# --- transitional shim` in `_feature_row` synthesises
v1-era columns for legacy bundles. Once every bundle in `store_v2/` is
v2-aligned, delete that block and `_V1_LEGACY_COLUMNS`.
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

# ---------------------------------------------------------------------------
# Canonical v2 feature spec — MUST match skytek_pricing.py section 8
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Canonical v2 feature spec — single source of truth is src/features/spec.py
# ---------------------------------------------------------------------------
from src.features.spec import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FULL_FEATURES,
    SEGMENT_FEATURES,
    STATIC_FEATURES,
)

# v1 columns the transitional shim synthesises for legacy bundles.
# Every column the API might need to synthesise for a non-v2 bundle.
# - v1 aliases: months_on_market, age_at_sale_days, recent_price_30d, ...
# - calendar (USE_CALENDAR_FEATURES=True): trend_idx, dow_sin/cos, week, ...
_V1_LEGACY_COLUMNS = {
    # v1 aliases
    "months_on_market", "age_at_sale_days",
    "month_sin", "month_cos", "quarter",
    "recent_price_30d", "recent_volume_30d",
    # calendar-feature bundles
    "trend_idx", "week", "year", "month", "dow",
    "dow_sin", "dow_cos",
}

GRADE_ORDER = {"Grade A": 0, "Grade B": 1, "Grade C": 2}

_RELEASE_FALLBACK = {
    8:  pd.Timestamp("2020-09-06"),
    10: pd.Timestamp("2022-09-10"),
    11: pd.Timestamp("2023-09-02"),
}

# routing-table snake_case -> notebook/predictor CamelCase
_FAMILY_ALIASES = {
    "naive_decay":            "NaiveDecay",
    "recent_median":          "RecentMedian",
    "rolling_ridge":          "RollingTrendRegression",
    "rolling_catboost":       "CatBoost",
    "rolling_catboost_tuned": "CatBoost",
    "rolling_catboost_mono":  "CatBoost_MonotonicAge",
    "naivedecay":             "NaiveDecay",
    "recentmedian":           "RecentMedian",
    "rollingtrendregression": "RollingTrendRegression",
    "catboost":               "CatBoost",
    "catboost_monotonicage":  "CatBoost_MonotonicAge",
}


def _normalise_family(name: str | None) -> str | None:
    if name is None:
        return None
    return _FAMILY_ALIASES.get(str(name).lower(), name)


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

        # Canonical feature lists (do NOT source from config.schema())
        self.numerical: list[str] = list(STATIC_FEATURES + SEGMENT_FEATURES)
        self.categorical: list[str] = list(CATEGORICAL_FEATURES)

        self.recent_stats: dict[tuple[str, str, str, str], tuple[float, float]] = {}
        self.segment_features: dict[tuple[str, str, str, str], dict[str, float]] = {}

        self.min_date: pd.Timestamp | None = None
        self.reference_last_date: pd.Timestamp | None = None
        self.reference_median: float = 0.0
        self.launch_map: dict[int, float] = {}
        self.release_map: dict[int, pd.Timestamp] = {}
        self.country_mode: dict[int, str] = {}
        self.color_mode: dict[int, str] = {}

        # Populated by _load_models: list of (filename, stray_v1_columns)
        self.legacy_bundles: list[tuple[str, list[str]]] = []

        self._loaded = False
        self._loaded_store: str | None = None

    # ---- lifecycle ---------------------------------------------------------
    def load(self) -> None:
        self.routing = selector.load_routing_table()
        self.q_hat = conformal.load()
        self._load_models()
        self._load_reference()
        self._build_recent_stats()
        self._build_segment_features()
        self._build_generation_lookups()
        self._loaded = True

    # ---- bundle loading ----------------------------------------------------
    def _load_models(self) -> None:
        store = paths.model_store()
        if not store.exists():
            alt = MODELS_DIR / ("store" if paths.is_v2() else "store_v2")
            if alt.exists() and any(alt.glob("*.joblib")):
                store = alt
            else:
                print(f"[api] no model store found at {store}")
                return
        self._loaded_store = str(store)

        for f in store.glob("*.joblib"):
            stem = f.stem
            try:
                pop, chan, fam = stem.split("__")
            except ValueError:
                continue
            try:
                obj = joblib.load(f)
            except Exception as e:
                print(f"[api] failed to load {f.name}: {e}")
                continue

            if isinstance(obj, dict) and "family" in obj:
                obj = dict(obj)
                obj["family"] = _normalise_family(obj["family"])

                # Classify: v2-aligned or legacy?
                feats = set(obj.get("feature_columns") or [])
                feats = {c for c in feats if not c.endswith("__te")}
                stray_v1 = sorted(_V1_LEGACY_COLUMNS & feats)
                if stray_v1:
                    self.legacy_bundles.append((f.name, stray_v1))

                self.models[(pop, chan, fam)] = obj
                self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))
            elif isinstance(obj, dict) and "closure" in obj:
                self.models[(pop, chan, fam)] = obj
                self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))
            elif isinstance(obj, dict) and "model" in obj and "numerical" in obj:
                self.models[(pop, chan, fam)] = obj["model"]
                self.smearing[(pop, chan, fam)] = float(obj.get("smearing", 1.0))
            elif hasattr(obj, "predict"):
                self.models[(pop, chan, fam)] = obj
                self.smearing[(pop, chan, fam)] = 1.0
            else:
                print(f"[api] unrecognised bundle shape in {f.name}: {type(obj)}")

        if self.legacy_bundles:
            print(
                f"[api] WARNING: {len(self.legacy_bundles)} bundle(s) use v1-era "
                f"features. The API synthesises those columns as a transitional "
                f"shim so predictions still work, but for full alignment retrain "
                f"with the v2 feature spec: {sorted(FULL_FEATURES)}"
            )
            for name, cols in self.legacy_bundles[:5]:
                print(f"  - {name}: needs {cols}")
            if len(self.legacy_bundles) > 5:
                print(f"  ... and {len(self.legacy_bundles) - 5} more")

    # ---- reference frame ---------------------------------------------------
    def _load_reference(self) -> None:
        p = storage.path("processed", "features.parquet")
        if not p.exists():
            print(f"[api] reference frame not found at {p}")
            return
        df = pd.read_parquet(p)
        if df.empty:
            return
        if "sale_month" not in df.columns:
            df["sale_month"] = (
                pd.to_datetime(df["sale_date"]).dt.to_period("M").dt.to_timestamp()
            )
        self.reference_frame = df
        self.min_date = pd.Timestamp(df["sale_date"].min())
        self.reference_last_date = pd.Timestamp(df["sale_date"].max())

    def _build_recent_stats(self) -> None:
        if self.reference_frame is None or self.reference_frame.empty:
            return
        r = self.reference_frame
        self.reference_median = float(r["total_price"].median())
        cutoff = pd.Timestamp(r["sale_date"].max()) - pd.Timedelta(days=30)
        recent = r.loc[r["sale_date"] >= cutoff]
        if recent.empty:
            return
        grade_col = "appearance" if "appearance" in recent.columns else "grade"
        grp = (
            recent.groupby(["generation", grade_col, "storage_gb", "customer_type"])
                  ["total_price"].agg(["median", "size"])
        )
        for (gen, grade, storage_gb, cust), row in grp.iterrows():
            self.recent_stats[(str(gen), str(grade), str(storage_gb), str(cust))] = (
                float(row["median"]), float(row["size"])
            )

    def _build_segment_features(self) -> None:
        if self.reference_frame is None or self.reference_frame.empty:
            return
        r = self.reference_frame
        grade_col = "appearance" if "appearance" in r.columns else "grade"

        as_of = pd.Timestamp(r["sale_date"].max()).to_period("M").to_timestamp()
        hist = r[r["sale_month"] <= as_of]
        if hist.empty:
            return

        keys = ["generation", grade_col, "storage_gb", "customer_type"]
        seg_month = (
            hist.groupby(keys + ["sale_month"], observed=True)["total_price"]
                .median().rename("median").reset_index()
                .sort_values(keys + ["sale_month"])
        )
        seg_month["log_med"] = np.log(seg_month["median"].clip(lower=1e-12))

        for key, g in seg_month.groupby(keys, observed=True):
            g = g.sort_values("sale_month").reset_index(drop=True)
            if g.empty:
                continue

            last3 = g.tail(3)
            last6 = g.tail(6)
            roll_3m = float(last3["median"].median())
            roll_6m = float(last6["median"].median())
            momentum = (roll_3m / roll_6m) - 1.0 if roll_6m > 0 else 0.0

            if len(last6) >= 3:
                x = ((last6["sale_month"] - last6["sale_month"].iloc[0])
                     .dt.days / 30.44).to_numpy()
                y = last6["log_med"].to_numpy()
                if len(np.unique(x)) >= 2 and np.isfinite(x).all() and np.isfinite(y).all():
                    slope = float(np.polyfit(x, y, 1)[0])
                else:
                    slope = 0.0
            else:
                slope = 0.0

            self.segment_features[(str(key[0]), str(key[1]), str(key[2]), str(key[3]))] = {
                "seg_prev_month_median": float(g["median"].iloc[-1]),
                "seg_roll_3m_median":    roll_3m,
                "seg_roll_6m_median":    roll_6m,
                "seg_momentum_3m":       momentum,
                "seg_slope_6m":          slope,
            }

    def _build_generation_lookups(self) -> None:
        if self.reference_frame is None or self.reference_frame.empty:
            self.release_map = dict(_RELEASE_FALLBACK)
            return

        r = self.reference_frame
        self.launch_map = (
            r.groupby("generation")["launch_price"].median().to_dict()
        )
        self.release_map = dict(_RELEASE_FALLBACK)
        for g, sub in r.groupby("generation"):
            rd = pd.to_datetime(sub["release_date"]).min()
            if pd.notna(rd):
                self.release_map[int(g)] = pd.Timestamp(rd)

        def _safe_mode(s: pd.Series, default: str) -> str:
            m = s.dropna().mode()
            return str(m.iloc[0]) if not m.empty else default

        self.country_mode = {
            int(g): _safe_mode(sub["sale_country"], "FRA")
            for g, sub in r.groupby("generation")
        }
        self.color_mode = {
            int(g): _safe_mode(sub["color"], "Black")
            for g, sub in r.groupby("generation")
        }

    # ---- inference ---------------------------------------------------------

    def _feature_row(
        self,
        generation: int,
        storage_gb: int,
        grade: str,
        customer_type: str,
        month: pd.Timestamp,
        bundle: object | None = None,
    ) -> pd.DataFrame:
        """Build a 1-row DataFrame with the notebook's v2 feature set.

        19 features: 5 static + 9 categorical + 5 segment.
        """
        if grade not in GRADE_ORDER:
            raise ValueError(f"Unknown grade: {grade!r}")

        month = pd.Timestamp(month).to_period("M").to_timestamp()
        release = self.release_map.get(generation) or _RELEASE_FALLBACK.get(generation)
        if release is None:
            raise ValueError(f"No release date for generation {generation}")

        # --- 5 static ---
        age_days         = int((month - release).days)
        age_months       = age_days / 30.44
        log_launch_price = float(np.log1p(self.launch_map.get(generation, 300.0)))
        grade_ord        = GRADE_ORDER[grade]
        min_date         = self.min_date if self.min_date is not None else month
        ym_idx           = (month.year - min_date.year) * 12 + (month.month - min_date.month)

        # --- 9 categorical ---
        gen_grade          = f"{generation}_{grade}"
        channel_grade      = f"{customer_type}_{grade}"
        gen_storage        = f"{generation}_{storage_gb}"
        gen_customer       = f"{generation}_{customer_type}"
        storage_appearance = f"{storage_gb}_{grade}"
        sale_country       = self.country_mode.get(generation, "FRA")
        color              = self.color_mode.get(generation, "Black")

        # --- 5 segment, as of the last observed month ---
        seg_key = (str(generation), str(grade), str(storage_gb), str(customer_type))
        seg = self.segment_features.get(seg_key, {})
        recent_price, recent_vol = self._recent_stats(
            generation, grade, storage_gb, customer_type
        )
        fallback = recent_price if recent_price else self.reference_median

        row = {
            # static
            "age_months":       float(age_months),
            "log_launch_price": log_launch_price,
            "grade_ord":        grade_ord,
            "storage_gb":       int(storage_gb),
            "ym_idx":           int(ym_idx),
            # categorical
            "generation":         int(generation),
            "customer_type":      customer_type,
            "gen_grade":          gen_grade,
            "channel_grade":      channel_grade,
            "gen_storage":        gen_storage,
            "gen_customer":       gen_customer,
            "storage_appearance": storage_appearance,
            "sale_country":       sale_country,
            "color":              color,
            # segment
            "seg_prev_month_median": float(seg.get("seg_prev_month_median", fallback)),
            "seg_roll_3m_median":    float(seg.get("seg_roll_3m_median",    fallback)),
            "seg_roll_6m_median":    float(seg.get("seg_roll_6m_median",    fallback)),
            "seg_momentum_3m":       float(seg.get("seg_momentum_3m",       0.0)),
            "seg_slope_6m":          float(seg.get("seg_slope_6m",          0.0)),
        }

        # --- transitional shim (DELETE after retrain) ---------------------
        # Synthesises v1-era columns for legacy bundles so predictions keep
        # working. Remove this whole block + _V1_LEGACY_COLUMNS once every
        # bundle in store_v2/ is v2-aligned.
        if isinstance(bundle, dict):
            needs = set(bundle.get("feature_columns") or [])
            if needs & _V1_LEGACY_COLUMNS or any(n.endswith("__te") for n in needs):
                month_sin = float(np.sin(2 * np.pi * month.month / 12))
                month_cos = float(np.cos(2 * np.pi * month.month / 12))
                dow       = int(month.dayofweek)           # 0=Mon, 6=Sun
                dow_sin   = float(np.sin(2 * np.pi * dow / 7))
                dow_cos   = float(np.cos(2 * np.pi * dow / 7))
                row.update({
                    # --- v1 aliases ---
                    "months_on_market":  float(age_months),
                    "age_at_sale_days":  age_days,
                    "quarter":           int(month.quarter),
                    "recent_price_30d":  float(recent_price) if recent_price else float(fallback),
                    "recent_volume_30d": float(recent_vol),
                    "grade":             grade,
                    "appearance":        grade,
                    # --- calendar ---
                    "year":      int(month.year),
                    "month":     int(month.month),
                    "dow":       dow,
                    "week":      int(month.isocalendar().week),
                    "month_sin": month_sin,
                    "month_cos": month_cos,
                    "dow_sin":   dow_sin,
                    "dow_cos":   dow_cos,
                    "trend_idx": int(ym_idx),
                })
        # ------------------------------------------------------------------

        df = pd.DataFrame([row])

        # Encoder-derived <cat>__te columns, if the bundle ships one
        if isinstance(bundle, dict):
            encoder = bundle.get("encoder")
            if encoder is not None and hasattr(encoder, "transform"):
                try:
                    enc_df = encoder.transform(df)
                    for c in enc_df.columns:
                        df[c] = enc_df[c].values
                except Exception as e:
                    print(f"[api] encoder.transform failed: {e}")

        # Restrict to the bundle's exact feature_columns when it declares them
        if isinstance(bundle, dict):
            feature_columns = bundle.get("feature_columns")
            if feature_columns:
                missing = [c for c in feature_columns if c not in df.columns]
                if missing:
                    raise ValueError(
                        f"Feature row cannot satisfy bundle: missing {missing}. "
                        f"Retrain the bundle with the v2 feature spec."
                    )
                df = df[feature_columns]

        # Cast categorical columns for CatBoost's native handling
        for c in CATEGORICAL_FEATURES:
            if c in df.columns:
                df[c] = df[c].astype("category")

        return df

    def _recent_stats(self, generation: int, grade: str, storage_gb: int, customer_type: str):
        key = (str(generation), str(grade), str(storage_gb), str(customer_type))
        return self.recent_stats.get(key, (self.reference_median, 0.0))

    def predict(self, generation: int, storage_gb: int, grade: str,
                customer_type: str, month: str | pd.Timestamp) -> Prediction:
        month = pd.Timestamp(month)
        route = selector.lookup(self.routing, generation, grade, storage_gb, customer_type)
        pop  = route.get("population", "AllGen")
        chan = route.get("channel", "Combined")
        fam  = route.get("family", "rolling_ridge")

        key = (pop, chan, fam)
        if key not in self.models:
            price = self._recent_stats(generation, grade, storage_gb, customer_type)[0] or 300.0
            return Prediction(
                price=price, lo=price * 0.8, hi=price * 1.2,
                model_population=pop, model_channel=chan, model_family=fam,
                mae=route.get("mae"), recent_actual=price, flagged=True,
            )

        model = self.models[key]
        smear = self.smearing.get(key, 1.0)
        x = self._feature_row(generation, storage_gb, grade, customer_type,
                              month, bundle=model)

        if isinstance(model, dict) and "family" in model:
            from src.api.predictor import bundle_predict
            row = x.iloc[0].to_dict()
            row["generation"]    = generation
            row["grade"]         = grade
            row["customer_type"] = customer_type
            row["storage_gb"]    = storage_gb
            price = float(bundle_predict(model, row))
        elif isinstance(model, dict) and "closure" in model:
            from src.api.predictor import bundle_predict
            row = x.iloc[0].to_dict()
            price = float(bundle_predict(model, row))
        else:
            pred_log = float(model.predict(x[self.numerical + self.categorical])[0])
            price = float(np.expm1(pred_log) * smear)

        q = conformal.lookup(self.q_hat, generation, grade, storage_gb, customer_type)
        lo = max(price - q, 1.0)
        hi = price + q

        recent, _ = self._recent_stats(generation, grade, storage_gb, customer_type)
        divergence = abs(price - recent) / recent * 100 if recent else 0.0
        flagged = divergence > config.pipeline()["review"]["flag_if_divergence_from_recent_pct"]

        return Prediction(
            price=price, lo=lo, hi=hi,
            model_population=pop, model_channel=chan, model_family=fam,
            mae=route.get("mae"), recent_actual=recent, flagged=flagged,
        )

    def model_info(self) -> dict:
        return {
            "n_models":         len(self.models),
            "n_routes":         len(self.routing),
            "n_q_hat":          len(self.q_hat),
            "loaded_store":     self._loaded_store,
            "reference_rows":   int(len(self.reference_frame))
                                if self.reference_frame is not None else 0,
            "n_legacy_bundles": len(self.legacy_bundles),
            "legacy_bundles":   [n for n, _ in self.legacy_bundles],
            "feature_spec":     FULL_FEATURES,
        }


@lru_cache(maxsize=1)
def get_service() -> Service:
    s = Service()
    try:
        s.load()
    except Exception as e:  # pragma: no cover
        print(f"[api] service load failed: {e}")
    return s