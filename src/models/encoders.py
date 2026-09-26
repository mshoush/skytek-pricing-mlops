"""Categorical encoders for the linear model families.

`SmoothedTargetEncoder` collapses each categorical to a single float via
smoothed target encoding:

    encoded = (sum_y + prior * smoothing) / (count + smoothing)

Out-of-fold (OOF) computation on the training set is essential: without it
the encoded column is just a memorised target mean and Ridge overfits.
`fit_transform_oof` splits train into k folds, encodes each fold using the
other folds' data, and stores the full-train maps for later use on val/test.

`encode_linear` is the helper used by the closure-based model families — it
returns `(X_train, X_val)` where categoricals are collapsed to one float
column each and numerics pass through unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


class SmoothedTargetEncoder:
    """Smoothed target encoder with optional frequency features and OOF mode.

    Parameters
    ----------
    cats : list[str]
        Column names treated as categorical.
    target_col : str
        Column in the training frame holding the continuous target.
    smoothing : float
        Shrinkage strength. Higher = more pull toward the prior.
    n_folds : int
        Folds used for OOF encoding.
    seed : int
        RNG seed for the KFold split.
    add_frequency : bool
        If True, adds a per-category frequency column alongside the encoding.
    """

    def __init__(self, cats, target_col="log_price", smoothing=20.0,
                 n_folds=5, seed=42, add_frequency=False):
        self.cats = list(cats)
        self.target_col = target_col
        self.smoothing = float(smoothing)
        self.n_folds = int(n_folds)
        self.seed = int(seed)
        self.add_frequency = bool(add_frequency)
        self.prior_ = None
        self.maps_ = {}
        self.freq_maps_ = {}

    def _fit_one(self, series, y):
        s = series.astype(str)
        df = pd.DataFrame({"cat": s.values, "y": np.asarray(y, dtype=float)})
        agg = df.groupby("cat")["y"].agg(["sum", "count"])
        smoothed = (agg["sum"] + self.prior_ * self.smoothing) / (agg["count"] + self.smoothing)
        freq = df.groupby("cat").size() / len(df)
        return smoothed, freq

    def fit(self, train_df):
        y = train_df[self.target_col].values
        self.prior_ = float(np.mean(y))
        for c in self.cats:
            m, f = self._fit_one(train_df[c], y)
            self.maps_[c] = m
            self.freq_maps_[c] = f
        return self

    def transform(self, df):
        out = pd.DataFrame(index=df.index)
        for c in self.cats:
            key = df[c].astype(str)
            out[f"{c}__te"] = key.map(self.maps_[c]).fillna(self.prior_).astype(float).values
            if self.add_frequency:
                out[f"{c}__freq"] = key.map(self.freq_maps_[c]).fillna(0.0).astype(float).values
        return out

    def fit_transform_oof(self, train_df):
        y = train_df[self.target_col].values
        self.prior_ = float(np.mean(y))

        for c in self.cats:
            m, f = self._fit_one(train_df[c], y)
            self.maps_[c] = m
            self.freq_maps_[c] = f

        out = pd.DataFrame(index=train_df.index)
        for c in self.cats:
            out[f"{c}__te"] = np.empty(len(train_df), dtype=float)
            if self.add_frequency:
                out[f"{c}__freq"] = np.empty(len(train_df), dtype=float)

        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        for tr_idx, va_idx in kf.split(train_df):
            tr_df, va_df = train_df.iloc[tr_idx], train_df.iloc[va_idx]
            y_tr = tr_df[self.target_col].values
            prior_tr = float(np.mean(y_tr))

            for c in self.cats:
                s = tr_df[c].astype(str)
                tmp = pd.DataFrame({"cat": s.values, "y": y_tr})
                agg = tmp.groupby("cat")["y"].agg(["sum", "count"])
                smoothed = (agg["sum"] + prior_tr * self.smoothing) / (agg["count"] + self.smoothing)

                key = va_df[c].astype(str)
                out.loc[va_df.index, f"{c}__te"] = key.map(smoothed).fillna(prior_tr).values

                if self.add_frequency:
                    freq = tmp.groupby("cat").size() / len(tmp)
                    out.loc[va_df.index, f"{c}__freq"] = key.map(freq).fillna(0.0).values

        return out


def encode_linear(train_df, val_df, features, cats,
                  encoder_type="target", smoothing=20.0, n_folds=5):
    """Return (X_train, X_val) with categoricals collapsed to floats.

    encoder_type:
        "target"    — OOF smoothed target encoding
        "frequency" — frequency-only encoding (no leakage risk)
    """
    num_cols = [f for f in features if f not in cats]

    Xtr_num = train_df[num_cols].astype(float).reset_index(drop=True)
    Xva_num = val_df[num_cols].astype(float).reset_index(drop=True)

    if encoder_type == "target":
        enc = SmoothedTargetEncoder(cats, smoothing=smoothing, n_folds=n_folds)
        Xtr_cat = enc.fit_transform_oof(train_df).reset_index(drop=True)
        Xva_cat = enc.transform(val_df).reset_index(drop=True)
    elif encoder_type == "frequency":
        Xtr_cat = pd.DataFrame(index=train_df.index)
        Xva_cat = pd.DataFrame(index=val_df.index)
        for c in cats:
            freq = train_df[c].astype(str).value_counts(normalize=True)
            Xtr_cat[f"{c}__freq"] = train_df[c].astype(str).map(freq).fillna(0.0).values
            Xva_cat[f"{c}__freq"] = val_df[c].astype(str).map(freq).fillna(0.0).values
        Xtr_cat = Xtr_cat.reset_index(drop=True)
        Xva_cat = Xva_cat.reset_index(drop=True)
    else:
        raise ValueError(f"Unknown encoder_type: {encoder_type}")

    return pd.concat([Xtr_num, Xtr_cat], axis=1), pd.concat([Xva_num, Xva_cat], axis=1)
