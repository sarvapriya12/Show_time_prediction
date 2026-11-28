"""Time splits (contract "Split A"): everything comes from `params["contract"]["split"]`.

`assign_split` only decides which rows supply LABELS. Feature history is a different thing (all rows dated <= D - 7).
"""
from __future__ import annotations

import pandas as pd

SPLITS = ("train", "later", "holdout")
UNASSIGNED = "unassigned"


def assign_split(df: pd.DataFrame, params: dict) -> pd.Series:
    """'train' (date <= train_end), 'later' (later_start..later_end), 'holdout' (holdout_start..holdout_end).

    Dates outside those ranges (a gap between splits, or after holdout_end) get 'unassigned'.
    """
    s = params["contract"]["split"]
    date = pd.to_datetime(df["date"]).dt.normalize()
    out = pd.Series(UNASSIGNED, index=df.index, dtype=object, name="split")
    out[date <= pd.Timestamp(s["train_end"])] = "train"
    out[(date >= pd.Timestamp(s["later_start"])) & (date <= pd.Timestamp(s["later_end"]))] = "later"
    out[(date >= pd.Timestamp(s["holdout_start"])) & (date <= pd.Timestamp(s["holdout_end"]))] = "holdout"
    return out


def later_fit_check(later_df: pd.DataFrame, fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cut the `later` rows in date order: the first `fraction` of ROWS (fit part), then the rest (eval part).

    Rows are ordered by (date, record_id), so ties on a date are broken deterministically; the cut may fall
    inside one date. The original index is kept; nothing overlaps; every row is in exactly one part.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    ordered = later_df.assign(_d=pd.to_datetime(later_df["date"])).sort_values(["_d", "record_id"], kind="stable")
    ordered = ordered.drop(columns="_d")
    n_fit = int(round(fraction * len(ordered)))
    return ordered.iloc[:n_fit], ordered.iloc[n_fit:]


def split_summary(df: pd.DataFrame, params: dict) -> dict:
    """Rows per split (plus any unassigned rows and the total)."""
    counts = assign_split(df, params).value_counts()
    out = {name: int(counts.get(name, 0)) for name in SPLITS}
    out[UNASSIGNED] = int(counts.get(UNASSIGNED, 0))
    out["total"] = int(len(df))
    return out
