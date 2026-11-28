"""Drift (PSI, missing rates), per-group error and the promotion rule. Pure functions, easy to test."""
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


def missing_rate_change(train_df: pd.DataFrame, later_df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    """Share of missing values in `later_df` minus the share in `train_df`, per column (positive = more missing)."""
    return {c: float(later_df[c].isna().mean() - train_df[c].isna().mean()) for c in cols}


def most_drifted(psi_dict: dict[str, float]) -> str:
    """Name with the largest PSI (ties: the first one). NaN values are ignored."""
    valid = {k: v for k, v in psi_dict.items() if v is not None and not np.isnan(v)}
    if not valid:
        raise ValueError("no PSI values")
    return max(valid, key=valid.get)


def decide(mae_v1: float, mae_v2: float, min_improvement: float, ci_low: float | None = None) -> str:
    """Promotion rule: 'promote' iff MAE(v2) <= MAE(v1) * (1 - min_improvement) AND (ci_low is None or ci_low > 0).

    `ci_low` is the lower bound of the date-block bootstrap CI of the gain of v2 over v1. With ci_low=None only the
    improvement threshold is checked (the old behaviour).
    """
    improved = mae_v2 <= mae_v1 * (1 - min_improvement) + 1e-12      # tiny slack so an exact 10% counts
    return "promote" if improved and (ci_low is None or ci_low > 0) else "keep"
