"""V3 models: anchored residual regressor, hit classifier and the `V3Model` bundle (all picklable, sklearn + lightgbm only).

Anchors (the level a prediction starts from; the base model learns y - anchor):
  chain  pair_last -> cin_day_last -> cin_occ_28d -> fitted global median of the training labels (same chain as
         `estimators.ResidualRegressor` / `LagBaselineRegressor`)
  hier   the `hier_prior` column (shrinkage pair -> film -> cinema -> global); a NaN falls back to the chain

The anchor is always read from the FULL frame, while the base model only sees `columns` (a subset, e.g. a group ablation).
So a frame passed to `fit` / `predict` must hold the anchor columns even when they are not in `columns`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, RegressorMixin, clone

from showtime.estimators import ANCHOR_CHAIN, anchor_from_frame

ANCHORS = ("chain", "hier")
HIER_COLUMN = "hier_prior"


def _clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), 0.0, 100.0)


def anchor_columns(anchor: str) -> list[str]:
    """Columns the anchor reads from the frame."""
    if anchor == "chain":
        return list(ANCHOR_CHAIN)
    if anchor == "hier":
        return [HIER_COLUMN, *ANCHOR_CHAIN]
    raise ValueError(f"anchor must be one of {ANCHORS}, got {anchor!r}")


def _check_frame(X, needed: list[str]) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("expected a DataFrame")
    missing = [c for c in needed if c not in X.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return X


class AnchoredResidualRegressor(BaseEstimator, RegressorMixin):
    """Fits y - anchor with `base` on X[columns]; predicts clip(anchor + base prediction, 0, 100).

    `columns=None` means every column of the frame given to `fit`. The fitted global median (chain fallback) is
    stored in `global_median_`.
    """

    def __init__(self, base, anchor: str = "chain", columns=None):
        self.base = base
        self.anchor = anchor
        self.columns = columns

    def _anchor(self, X: pd.DataFrame) -> np.ndarray:
        chain = anchor_from_frame(X, self.global_median_)
        if self.anchor == "chain":
            return chain
        hier = pd.to_numeric(X[HIER_COLUMN], errors="coerce").to_numpy(dtype=float)
        return np.where(np.isnan(hier), chain, hier)

    def fit(self, X, y):
        if self.anchor not in ANCHORS:
            raise ValueError(f"anchor must be one of {ANCHORS}, got {self.anchor!r}")
        cols = list(self.columns) if self.columns is not None else (list(X.columns) if isinstance(X, pd.DataFrame) else [])
        X = _check_frame(X, [*anchor_columns(self.anchor), *cols])
        y = np.asarray(y, dtype=float)
        self.columns_ = cols
        self.global_median_ = float(np.nanmedian(y))
        self.base_ = clone(self.base).fit(X[self.columns_], y - self._anchor(X))
        return self

    def predict(self, X):
        X = _check_frame(X, [*anchor_columns(self.anchor), *self.columns_])
        return _clip(self._anchor(X) + np.asarray(self.base_.predict(X[self.columns_]), dtype=float))


class HitClassifier(BaseEstimator):
    """LightGBM binary classifier of busy shows: busy = y >= `threshold` (T_HIT). `fit` takes the continuous occupancy."""

    def __init__(self, params: dict | None = None, threshold: float = 46.79, columns=None, seed: int = 42,
                 n_jobs: int | None = None):
        self.params = params
        self.threshold = threshold
        self.columns = columns
        self.seed = seed
        self.n_jobs = n_jobs

    def _make(self) -> LGBMClassifier:
        kw = {"objective": "binary", "verbose": -1, "deterministic": True, "force_row_wise": True}
        kw.update(self.params or {})
        kw["objective"] = "binary"
        if self.n_jobs is not None:
            kw["n_jobs"] = int(self.n_jobs)
        return LGBMClassifier(random_state=int(self.seed), **kw)

    def fit(self, X, y):
        cols = list(self.columns) if self.columns is not None else list(X.columns)
        X = _check_frame(X, cols)
        busy = (np.asarray(y, dtype=float) >= float(self.threshold)).astype(int)
        if busy.min() == busy.max():
            raise ValueError("the training rows contain a single class (all busy or none busy)")
        self.columns_ = cols
        self.clf_ = self._make().fit(X[cols], busy)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = _check_frame(X, self.columns_)
        return self.clf_.predict_proba(X[self.columns_])

    def hit_probability(self, X) -> np.ndarray:
        """P(busy) = predict_proba[:, 1]."""
        return self.predict_proba(X)[:, 1]


class V3Model:
    """Point model + hit classifier + fitted conformal table. `predict` returns the point predictions (drop-in).

    `predict_full(X, hist_segment)` returns a DataFrame with prediction, hit_probability, lo_80, hi_80, lo_90, hi_90
    (intervals clipped to [0, 100]; lo <= prediction <= hi). X must hold the full v3 feature frame (`meta["input_columns"]`),
    because the anchor may read columns that are not model features.
    """

    def __init__(self, point: AnchoredResidualRegressor, hit: HitClassifier, conformal, feature_columns: list[str],
                 meta: dict | None = None):
        self.point = point
        self.hit = hit
        self.conformal = conformal
        self.feature_columns = list(feature_columns)
        self.meta = dict(meta or {})

    def predict(self, X) -> np.ndarray:
        return self.point.predict(X)

    def predict_full(self, X, hist_segment=None) -> pd.DataFrame:
        if hist_segment is None:
            if "hist_segment" not in X.columns:
                raise ValueError("hist_segment is required (argument or column)")
            hist_segment = X["hist_segment"]
        seg = np.asarray(hist_segment, dtype=object)
        if len(seg) != len(X):
            raise ValueError("hist_segment must have one value per row")
        pred = self.predict(X)
        out = pd.DataFrame({"prediction": pred, "hit_probability": self.hit.hit_probability(X)}, index=X.index)
        for alpha in sorted(self.conformal.alphas, reverse=True):            # 0.2 -> 80, 0.1 -> 90
            tag = int(round((1.0 - alpha) * 100))
            lo, hi = self.conformal.interval(pred, seg, alpha)
            out[f"lo_{tag}"] = np.minimum(lo, pred)
            out[f"hi_{tag}"] = np.maximum(hi, pred)
        return out
