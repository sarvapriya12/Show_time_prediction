"""Drift (PSI) and per-group error. Pure functions, easy to test."""
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index between two samples.

    Bin edges are the quantiles of `expected` (the cleaned train data), the
    outer edges are open, so values outside the train range land in the first
    or last bin. Empty bins are floored at `eps`.
    """
    expected = pd.Series(expected).dropna().to_numpy(dtype=float)
    actual = pd.Series(actual).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(train: pd.DataFrame, later: pd.DataFrame, numeric_cols: list[str], bins: int = 10) -> dict[str, float]:
    return {c: psi(train[c], later[c], bins) for c in numeric_cols}


def mae_by_group(y_true: pd.Series, y_pred, groups: pd.Series) -> dict[str, float]:
    err = (pd.Series(np.asarray(y_true), index=groups.index) - np.asarray(y_pred)).abs()
    return {str(g): float(v) for g, v in err.groupby(groups).mean().items()}


def decide(mae_v1: float, mae_v2: float, min_improvement: float) -> str:
    """Client rule: promote v2 only if its MAE is at least 10% lower than v1's."""
    return "promote" if mae_v2 <= mae_v1 * (1 - min_improvement) else "keep"
