"""Cleaning of train.csv, driven by what data_checks found (nothing hard-coded)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def clean_train(raw: pd.DataFrame, issues: dict, cols: dict) -> pd.DataFrame:
    """Return a cleaned copy of the raw train frame sorted by date.

    Missing readings stay as NaN; the model pipeline imputes them (fitted on
    train only, so nothing leaks).
    """
    df = raw.copy()

    # 1. duplicates: keep the first copy
    if issues["duplicate_rows"]["present"]:
        df = df.drop_duplicates()

    # 2. text columns: trim stray spaces (spelling variants, if any)
    for c in cols["categorical"]:
        df[c] = df[c].astype(str).str.strip()

    # 3. unit mix-up: one group recorded a column in another unit
    um = issues["unit_mixup"]
    if um["present"]:
        mask = df[cols["group"]] == um["group_value"]
        df.loc[mask, um["column"]] = df.loc[mask, um["column"]] / um["factor"]

    # 4. sentinel value typed instead of a blank -> missing
    sv = issues["sentinel_value"]
    if sv["present"]:
        df[sv["column"]] = df[sv["column"]].replace(sv["value"], np.nan)

    # 5. stuck sensor: values inside the stuck window are not real readings
    ss = issues["stuck_sensor"]
    if ss["present"]:
        d = pd.to_datetime(df[cols["date"]])
        window = (d >= ss["start_date"]) & (d <= ss["end_date"]) & (df[ss["column"]] == ss["value"])
        df.loc[window, ss["column"]] = np.nan

    # 6. target typos (10x too big): divide back
    if issues["target_typos"]["present"]:
        y = df[cols["target"]]
        df.loc[y > 100, cols["target"]] = y[y > 100] / 10

    # 7. leaking column: never a feature
    if issues["leaking_column"]["present"]:
        df = df.drop(columns=[issues["leaking_column"]["column"]])

    df[cols["date"]] = pd.to_datetime(df[cols["date"]])
    return df.sort_values(cols["date"], kind="stable").reset_index(drop=True)


def prepare_later(later: pd.DataFrame, issues: dict, cols: dict) -> pd.DataFrame:
    """later.csv is clean; only drop the leaking column and sort by date."""
    df = later.copy()
    leak = issues["leaking_column"]
    if leak["present"] and leak["column"] in df.columns:
        df = df.drop(columns=[leak["column"]])
    df[cols["date"]] = pd.to_datetime(df[cols["date"]])
    return df.sort_values(cols["date"], kind="stable").reset_index(drop=True)
