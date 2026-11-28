"""Post-cleaning validation of the cinema frame (plain pandas, no extra dependencies).

`validate_clean(df, params)` returns a list of human-readable failures; an empty list means pass.
"""
from __future__ import annotations

import pandas as pd

KEY = ["film_code", "cinema_code", "date"]


def _is_int(s: pd.Series) -> bool:
    return pd.api.types.is_integer_dtype(s)


def validate_clean(df: pd.DataFrame, params: dict) -> list[str]:
    c = params["contract"]
    target = c["target"]
    lo, hi = c["cleaning"]["target_clip"]
    st = c["api"]["planned_shows"]
    dmin, dmax = pd.Timestamp(c["validation"]["date_min"]), pd.Timestamp(c["validation"]["date_max"])
    fails: list[str] = []

    need = [*KEY, "show_time", target, "record_id"]
    missing = [col for col in need if col not in df.columns]
    if missing:
        return [f"missing required columns: {missing}"]

    n_dup = int(df.duplicated(subset=KEY).sum())
    if n_dup:
        fails.append(f"key {KEY} is not unique: {n_dup} duplicated rows")

    s = df["show_time"]
    if not _is_int(s):
        fails.append(f"show_time is not an integer column (dtype {s.dtype})")
    n_bad = int(((s < st["ge"]) | (s > st["le"])).sum() + s.isna().sum())
    if n_bad:
        fails.append(f"show_time outside [{st['ge']}, {st['le']}] or missing in {n_bad} rows")

    for col in ("film_code", "cinema_code"):
        x = df[col]
        if not _is_int(x):
            fails.append(f"{col} is not an integer column (dtype {x.dtype})")
        elif int((x <= 0).sum()):
            fails.append(f"{col} has {int((x <= 0).sum())} non-positive values")

    y = df[target]
    if int(y.isna().sum()):
        fails.append(f"{target} has {int(y.isna().sum())} missing values")
    n_out = int(((y < lo) | (y > hi)).sum())
    if n_out:
        fails.append(f"{target} outside [{lo}, {hi}] in {n_out} rows")

    n_id = int(df["record_id"].duplicated().sum())
    if n_id:
        fails.append(f"record_id is not unique: {n_id} duplicated ids")

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        fails.append(f"date is not datetime64 (dtype {df['date'].dtype})")
    else:
        n_date = int(((df["date"] < dmin) | (df["date"] > dmax) | df["date"].isna()).sum())
        if n_date:
            fails.append(f"date outside [{dmin.date()}, {dmax.date()}] or missing in {n_date} rows")
    return fails
