"""Cleaning of the real Cinema-Tickets data, exactly as written in the data contract.

Every setting is read from `params["contract"]` (see params.yaml); nothing is hard-coded here
except the column names that are part of the dataset schema.

`clean(raw, params)` applies, in this order:
  1. drop exact duplicate rows (keep first)
  2. drop rows with a missing target
  3. drop rows where target == 0 AND capacity == the sentinel (-2)
  4. clip the target to `target_clip`, remember which rows were clipped in `target_clipped`
  5. rebuild `date` as datetime64 and drop the derivable columns (month, quarter, day)
  6. keep negative `ticket_use` (returns), only report them
then adds `record_id` and sorts by (date, cinema_code, film_code).
"""
from __future__ import annotations

import pandas as pd

DATE = "date"
CAPACITY = "capacity"
RETURNS = "ticket_use"
KEY = ["film_code", "cinema_code", DATE]
SORT = [DATE, "cinema_code", "film_code"]


def leak_columns(params: dict) -> list[str]:
    """Columns that must never be a model input (contract.leak_list)."""
    return list(params["contract"]["leak_list"])


def _record_id(df: pd.DataFrame, fmt: str) -> pd.Series:
    day = df[DATE].dt.strftime("%Y-%m-%d")
    ids = [fmt.format(film_code=f, cinema_code=c, date=d)
           for f, c, d in zip(df["film_code"], df["cinema_code"], day)]
    return pd.Series(ids, index=df.index, name="record_id")


def clean(raw: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, dict]:
    """Clean the raw frame. Returns (clean_df, report) where report counts rows removed per step."""
    c = params["contract"]
    cfg = c["cleaning"]
    target = c["target"]
    df = raw.copy()
    report: dict = {"rows_raw": int(len(df)), "steps": {}}

    def _step(name: str, before: int, after: int) -> None:
        report["steps"][name] = {"removed": int(before - after), "rows_after": int(after)}

    # 1. exact duplicates (keep first)
    n = len(df)
    if cfg["drop_exact_duplicates"]:
        df = df.drop_duplicates(keep="first")
    _step("drop_exact_duplicates", n, len(df))

    # 2. missing target
    n = len(df)
    if cfg["drop_missing_target"]:
        df = df[df[target].notna()]
    _step("drop_missing_target", n, len(df))

    # 3. target == 0 together with the capacity sentinel
    n = len(df)
    if cfg["drop_zero_target_with_sentinel_capacity"]:
        bad = (df[target] == 0) & (df[CAPACITY] == cfg["sentinel_capacity"])
        df = df[~bad]
    _step("drop_zero_target_with_sentinel_capacity", n, len(df))
    df = df.reset_index(drop=True)

    # 4. clip the target, flag the rows that were changed
    lo, hi = cfg["target_clip"]
    below, above = df[target] < lo, df[target] > hi
    df["target_clipped"] = (below | above).astype(bool)
    df[target] = df[target].clip(lower=lo, upper=hi)
    report["target_clipped"] = {"rows": int((below | above).sum()), "below_lo": int(below.sum()),
                                "above_hi": int(above.sum()), "clip": [lo, hi]}
    report["steps"]["clip_target"] = {"removed": 0, "rows_after": int(len(df))}

    # 5. date as datetime64, drop derivable columns
    df[DATE] = pd.to_datetime(df[DATE])
    df = df.drop(columns=[col for col in cfg["drop_columns"] if col in df.columns])
    report["steps"]["rebuild_date_drop_columns"] = {"removed": 0, "rows_after": int(len(df)),
                                                    "dropped_columns": list(cfg["drop_columns"])}

    # 6. negative ticket_use rows are kept; report only
    report["negative_ticket_use_kept"] = int((df[RETURNS] < 0).sum())

    # record_id, order
    df = df.sort_values(SORT, kind="stable").reset_index(drop=True)
    df.insert(0, "record_id", _record_id(df, c["record_id_format"]))

    report["rows_final"] = int(len(df))
    report["rows_removed_total"] = int(report["rows_raw"] - len(df))
    return df, report
