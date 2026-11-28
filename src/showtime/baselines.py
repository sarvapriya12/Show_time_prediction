"""The five baselines of the contract. Each is fitted on the TRAIN labels passed in and predicts for `df`.

`train` needs cinema_code, film_code and the target column; `df` needs cinema_code, film_code and (for the lag
baselines) the feature columns pair_last and cin_day_last. Every function returns a float array aligned to `df`.
Unseen cinemas / films fall back to the global train median.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _group_median(train: pd.DataFrame, key: str, target: str) -> pd.Series:
    return train.groupby(key)[target].median()


def _lookup(df: pd.DataFrame, key: str, table: pd.Series, fallback: float) -> np.ndarray:
    return df[key].map(table).astype(float).fillna(fallback).to_numpy()


def global_median(train: pd.DataFrame, df: pd.DataFrame, target: str) -> np.ndarray:
    return np.full(len(df), float(train[target].median()))


def cinema_median(train: pd.DataFrame, df: pd.DataFrame, target: str) -> np.ndarray:
    """Per-cinema train median (fallback: global train median)."""
    return _lookup(df, "cinema_code", _group_median(train, "cinema_code", target), float(train[target].median()))


def film_median(train: pd.DataFrame, df: pd.DataFrame, target: str) -> np.ndarray:
    """Per-film train median (fallback: global train median)."""
    return _lookup(df, "film_code", _group_median(train, "film_code", target), float(train[target].median()))


def pair_last_cinema_median(train: pd.DataFrame, df: pd.DataFrame, target: str) -> np.ndarray:
    """pair_last -> per-cinema train median -> global train median."""
    base = cinema_median(train, df, target)
    return np.where(df["pair_last"].isna().to_numpy(), base, df["pair_last"].to_numpy(dtype=float))


def baseline_e(train: pd.DataFrame, df: pd.DataFrame, target: str) -> np.ndarray:
    """Baseline E: pair_last -> cin_day_last -> per-cinema train median -> global train median."""
    base = cinema_median(train, df, target)
    pred = np.where(df["cin_day_last"].isna().to_numpy(), base, df["cin_day_last"].to_numpy(dtype=float))
    return np.where(df["pair_last"].isna().to_numpy(), pred, df["pair_last"].to_numpy(dtype=float))


BASELINES = {
    "global_median": global_median,
    "cinema_median": cinema_median,
    "film_median": film_median,
    "pair_last_cinema_median": pair_last_cinema_median,
    "baseline_e": baseline_e,
}


def predict_baselines(train: pd.DataFrame, df: pd.DataFrame, target: str) -> dict[str, np.ndarray]:
    """All five baselines fitted on `train`, predicted for `df`."""
    return {name: fn(train, df, target) for name, fn in BASELINES.items()}
