"""Synthetic frames shaped like data/processed/features.parquet (tests never read the real parquet)."""
import numpy as np
import pandas as pd

from showtime.features import FEATURE_COLUMNS
from showtime.splits import assign_split


def make_feature_frame(n=400, seed=0, start="2018-03-01", end="2018-11-04", nan_rate=0.15) -> pd.DataFrame:
    """Rows with all FEATURE_COLUMNS (some NaN), a target that follows pair_last / cin_day_last plus noise."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(rng.choice(pd.date_range(start, end), n))
    X = pd.DataFrame({c: rng.uniform(0, 50, n) for c in FEATURE_COLUMNS})
    X["dow"] = dates.dayofweek.astype(float)
    X["planned_shows"] = rng.integers(1, 8, n).astype(float)
    X["film_is_new"] = rng.integers(0, 2, n).astype(float)
    for c in ("pair_last", "cin_day_last", "cin_occ_28d", "film_occ_7d"):
        X.loc[rng.random(n) < nan_rate, c] = np.nan
    base = X["pair_last"].fillna(X["cin_day_last"]).fillna(X["cin_occ_28d"]).fillna(15.0)
    y = np.clip(base + rng.normal(0, 4, n), 0, 100)
    df = pd.DataFrame({
        "record_id": [f"r{i}" for i in range(n)], "date": dates,
        "film_code": rng.integers(1, 9, n), "cinema_code": rng.integers(1, 15, n),
        "occu_perc": y, "target_clipped": False,
    })
    df = pd.concat([df, X], axis=1)
    df["hist_segment"] = rng.choice(["cold_film", "warm_film_cold_pair", "warm_pair"], n)
    df["film_unseen_in_train"] = rng.random(n) < 0.3
    df["cinema_size_band"] = rng.choice(["small", "medium", "large", "unknown"], n)
    return df.sort_values("date").reset_index(drop=True)


def with_split(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = df.copy()
    out.insert(2, "split", assign_split(out, params).to_numpy())
    return out


def make_v3_frame(n=1500, seed=0, start="2018-02-21", end="2018-11-04") -> pd.DataFrame:
    """Rows with all FEATURE_COLUMNS_V3 (G0 + G1 + G2 + G4), a split column and the target; shaped like features_v3.parquet."""
    from showtime.config import load_params
    from showtime.features_v3 import COUNT_COLUMNS, NEW_COLUMNS

    df = make_feature_frame(n, seed=seed, start=start, end=end)
    rng = np.random.default_rng(seed + 1000)
    for c in NEW_COLUMNS:
        df[c] = rng.uniform(0, 50, n)
        if c in COUNT_COLUMNS:
            df[c] = rng.integers(0, 6, n).astype(float)
        elif rng.random() < 0.5:
            df.loc[rng.random(n) < 0.2, c] = np.nan
    chain = df["pair_last"].fillna(df["cin_day_last"]).fillna(df["cin_occ_28d"]).fillna(15.0)
    df["hier_prior"] = np.clip(chain + rng.normal(0, 2, n), 0, 100)
    return with_split(df, load_params())
