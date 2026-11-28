"""sklearn-compatible estimators over the FEATURE_COLUMNS frame (P5).

Every estimator takes a DataFrame that holds (at least) the columns of `features.FEATURE_COLUMNS` and returns
predictions clipped to [0, 100] (occupancy is a percentage). NaN is allowed in the inputs: LightGBM / HistGB use it
natively, Ridge imputes (median + missing indicators). The raw ids (film_code, cinema_code) are NOT features, so the
"per-cinema median" of baseline E cannot be used here; the estimator-level fallback chain is instead

    anchor = pair_last -> cin_day_last -> cin_occ_28d -> fitted global median of the training labels

(pair_last = last occupancy of the same film x cinema pair, cin_day_last = cinema's latest day, cin_occ_28d = cinema's
28-day mean; each only when it is not NaN). `LagBaselineRegressor` predicts the anchor; `ResidualRegressor` fits
y - anchor with a base estimator and predicts anchor + residual.

`drop_columns` removes columns before the base model sees them (the ablation without `planned_shows`). The anchor
columns are always read from the full frame, so dropping never changes the anchor. All classes are picklable
(joblib / cloudpickle) and cloneable (`sklearn.base.clone`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from showtime.features import FEATURE_COLUMNS

ANCHOR_CHAIN = ("pair_last", "cin_day_last", "cin_occ_28d")


def _as_frame(X) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("expected a DataFrame with the FEATURE_COLUMNS")
    missing = [c for c in FEATURE_COLUMNS if c not in X.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    return X


def anchor_from_frame(X: pd.DataFrame, fallback: float) -> np.ndarray:
    """pair_last -> cin_day_last -> cin_occ_28d -> `fallback`, first non-NaN value per row."""
    out = np.full(len(X), np.nan, dtype=float)
    for col in ANCHOR_CHAIN:
        v = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float)
        out = np.where(np.isnan(out), v, out)
    return np.where(np.isnan(out), fallback, out)


def _kept_columns(X: pd.DataFrame, drop_columns) -> list[str]:
    drop = set(drop_columns or ())
    return [c for c in FEATURE_COLUMNS if c not in drop]


def _clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 0.0, 100.0)


class ClippedRegressor(BaseEstimator, RegressorMixin):
    """Direct regressor on the feature frame: selects the kept columns, fits `estimator`, clips to [0, 100]."""

    def __init__(self, estimator, drop_columns=()):
        self.estimator = estimator
        self.drop_columns = drop_columns

    def fit(self, X, y):
        X = _as_frame(X)
        self.columns_ = _kept_columns(X, self.drop_columns)
        self.estimator_ = clone(self.estimator).fit(X[self.columns_], np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        X = _as_frame(X)
        return _clip(self.estimator_.predict(X[self.columns_]))


class LagBaselineRegressor(BaseEstimator, RegressorMixin):
    """Baseline E over feature columns: pair_last -> cin_day_last -> cin_occ_28d -> fitted global median."""

    def __init__(self, drop_columns=()):
        self.drop_columns = drop_columns      # accepted for a uniform interface; the anchor ignores planned_shows

    def fit(self, X, y):
        _as_frame(X)
        self.global_median_ = float(np.nanmedian(np.asarray(y, dtype=float)))
        return self

    def predict(self, X):
        return _clip(anchor_from_frame(_as_frame(X), self.global_median_))


class ResidualRegressor(BaseEstimator, RegressorMixin):
    """Fits y - anchor with `base_estimator` (unclipped) and predicts clip(anchor + residual, 0, 100)."""

    def __init__(self, base_estimator, drop_columns=()):
        self.base_estimator = base_estimator
        self.drop_columns = drop_columns

    def fit(self, X, y):
        X = _as_frame(X)
        y = np.asarray(y, dtype=float)
        self.global_median_ = float(np.nanmedian(y))
        self.columns_ = _kept_columns(X, self.drop_columns)
        anchor = anchor_from_frame(X, self.global_median_)
        self.base_ = clone(self.base_estimator).fit(X[self.columns_], y - anchor)
        return self

    def predict(self, X):
        X = _as_frame(X)
        anchor = anchor_from_frame(X, self.global_median_)
        return _clip(anchor + np.asarray(self.base_.predict(X[self.columns_]), dtype=float))


# ----------------------------------------------------------------------------- factories
def _wrap(raw, residual: bool, drop_columns):
    drop = tuple(drop_columns or ())
    return ResidualRegressor(raw, drop) if residual else ClippedRegressor(raw, drop)


def make_lightgbm(params: dict, seed: int, drop_columns=(), residual: bool = False, n_jobs: int | None = None):
    """LightGBM with the l1 objective (NaN-native). `params` are LGBMRegressor keyword arguments."""
    kw = {"objective": "l1", "verbose": -1, "deterministic": True, "force_row_wise": True}
    kw.update(params)
    kw["objective"] = "l1"
    if n_jobs is not None:
        kw["n_jobs"] = int(n_jobs)
    return _wrap(LGBMRegressor(random_state=int(seed), **kw), residual, drop_columns)


def make_hist_gb(params: dict, seed: int, drop_columns=(), residual: bool = False):
    """HistGradientBoostingRegressor with loss='absolute_error' (NaN-native)."""
    kw = dict(params)
    kw["loss"] = "absolute_error"
    return _wrap(HistGradientBoostingRegressor(random_state=int(seed), **kw), residual, drop_columns)


def make_ridge(params: dict, drop_columns=(), residual: bool = False):
    """Median imputer with missing-indicator columns, StandardScaler, Ridge."""
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("ridge", Ridge(**params)),
    ])
    return _wrap(pipe, residual, drop_columns)
