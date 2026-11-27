"""The seven data-problem checks. Every answer comes from looking at the file.

Each `check_*` function takes the raw train frame (as given, duplicates and
all) and returns a dict shaped like one block of `findings.yaml`.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def _numeric_features(df: pd.DataFrame, cols: dict) -> list[str]:
    return [c for c in cols["numeric"] if c in df.columns]


def check_leaking_column(train: pd.DataFrame, holdout: pd.DataFrame, cols: dict, params: dict) -> dict:
    """A column absent from the holdout file that almost equals the target."""
    target = cols["target"]
    only_in_train = [c for c in train.columns if c not in holdout.columns and c != target]
    best, best_corr = None, 0.0
    for c in only_in_train:
        if not pd.api.types.is_numeric_dtype(train[c]):
            continue
        corr = abs(train[c].corr(train[target]))
        if corr > best_corr:
            best, best_corr = c, corr
    present = best is not None and best_corr >= params["leak_corr_threshold"]
    return {"present": bool(present), "column": best if present else None, "corr_with_target": round(float(best_corr), 4)}


def check_unit_mixup(train: pd.DataFrame, cols: dict, params: dict) -> dict:
    """One group value whose column is ~10/12/60/100/1000 times bigger or smaller.

    Medians are used so sentinel values (9999) cannot hide or fake a mix-up.
    """
    group = cols["group"]
    best = None
    for c in _numeric_features(train, cols):
        x = train[c].replace(list(params["sentinel_candidates"]), np.nan)
        med = x.groupby(train[group]).median()
        med = med[med > 0]
        if len(med) < 2:
            continue
        for g in med.index:
            others = med.drop(g).median()
            ratio = med[g] / others
            spread = max(ratio, 1 / ratio)
            if spread >= params["unit_ratio_threshold"] and (best is None or spread > best["spread"]):
                factors = np.array(params["unit_factors"], dtype=float)
                # nearest candidate on the log scale = the exact unit conversion
                factor = float(factors[np.argmin(np.abs(np.log(factors) - np.log(spread)))])
                best = {"column": c, "group_value": g, "spread": spread,
                        "factor": factor if ratio > 1 else 1 / factor, "ratio": ratio}
    if best is None:
        return {"present": False, "column": None, "group_value": None, "factor": None}
    return {"present": True, "column": best["column"], "group_value": str(best["group_value"]),
            "factor": int(best["factor"]) if best["factor"] >= 1 else best["factor"],
            "observed_median_ratio": round(float(best["ratio"]), 2)}


def check_sentinel_value(train: pd.DataFrame, cols: dict, params: dict) -> dict:
    """A special impossible number typed many times instead of a blank."""
    best = None
    for c in _numeric_features(train, cols):
        for v in params["sentinel_candidates"]:
            n = int((train[c] == v).sum())
            if n >= params["sentinel_min_count"] and (best is None or n > best["count"]):
                best = {"column": c, "value": v, "count": n}
    if best is None:
        return {"present": False, "column": None, "value": None, "count": None}
    return {"present": True, **best}


def check_duplicate_rows(train: pd.DataFrame) -> dict:
    """Number of EXTRA copies (rows you would delete)."""
    n = int(train.duplicated().sum())
    return {"present": n > 0, "count": n if n > 0 else None}


def check_stuck_sensor(train: pd.DataFrame, cols: dict, params: dict) -> dict:
    """A column that repeats one value on every row for a long run of days."""
    df = train.drop_duplicates().copy()          # copies must not inflate a run
    df[cols["date"]] = pd.to_datetime(df[cols["date"]])
    df = df.sort_values(cols["date"], kind="stable").reset_index(drop=True)
    best = None
    for c in _numeric_features(df, cols):
        run_id = (df[c] != df[c].shift()).cumsum()
        runs = df.groupby(run_id).agg(n=(c, "size"), start=(cols["date"], "min"),
                                      end=(cols["date"], "max"), value=(c, "first"))
        top = runs.sort_values("n", ascending=False).iloc[0]
        if top["n"] >= params["stuck_min_run"] and (best is None or top["n"] > best["rows"]):
            best = {"column": c, "rows": int(top["n"]), "value": float(top["value"]),
                    "start_date": top["start"].strftime("%Y-%m-%d"),
                    "end_date": top["end"].strftime("%Y-%m-%d")}
    if best is None:
        return {"present": False, "column": None, "start_date": None, "end_date": None}
    return {"present": True, **best}


def check_target_typos(train: pd.DataFrame, cols: dict, params: dict, leak_column: str | None) -> dict:
    """Targets typed 10x too big.

    Two independent signals: a percentage above 100, or (when the leaking
    column exists) a target about 10 times its leaking twin.
    """
    y = train[cols["target"]]
    flagged = y > params["target_max_pct"]
    if leak_column and leak_column in train.columns:
        twin = train[leak_column].replace(0, np.nan)
        flagged |= (y / twin).between(8, 12)
    n = int(flagged.sum())
    # a big empty gap above the bulk is the visual signature; report it too
    s = np.sort(y.values)
    return {"present": n > 0, "count": n if n > 0 else None,
            "largest_gap_between_sorted_targets": round(float(np.diff(s).max()), 2)}


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z]", "", str(text).lower())


def check_spelling_variants(train: pd.DataFrame, later: pd.DataFrame, cols: dict) -> dict:
    """The same category written several ways in one text column.

    later.csv has the clean spellings, so any train level that is not in later
    (or that collapses with another level once case/spaces/punctuation go) is
    a variant.
    """
    for c in cols["categorical"]:
        raw_levels = set(train[c].dropna().astype(str))
        clean_levels = set(later[c].dropna().astype(str))
        collapsed = {_normalise(v) for v in raw_levels}
        if not raw_levels <= clean_levels or len(collapsed) < len(raw_levels):
            return {"present": True, "column": c, "true_levels": len(clean_levels),
                    "bad_spellings": sorted(raw_levels - clean_levels)}
    return {"present": False, "column": None, "true_levels": None}


def run_all_checks(train_raw: pd.DataFrame, later: pd.DataFrame, holdout: pd.DataFrame, params: dict) -> dict:
    """Run all seven checks and return the `data_issues` block for findings.yaml."""
    cols, dc = params["columns"], params["data_checks"]
    leak = check_leaking_column(train_raw, holdout, cols, dc)
    return {
        "leaking_column": leak,
        "unit_mixup": check_unit_mixup(train_raw, cols, dc),
        "sentinel_value": check_sentinel_value(train_raw, cols, dc),
        "duplicate_rows": check_duplicate_rows(train_raw),
        "stuck_sensor": check_stuck_sensor(train_raw, cols, dc),
        "target_typos": check_target_typos(train_raw, cols, dc, leak["column"]),
        "spelling_variants": check_spelling_variants(train_raw, later, cols),
    }


if __name__ == "__main__":
    import json

    from showtime.config import load_params, resolve

    p = load_params()
    issues = run_all_checks(pd.read_csv(resolve(p["paths"]["raw_train"])),
                            pd.read_csv(resolve(p["paths"]["raw_later"])),
                            pd.read_csv(resolve(p["paths"]["holdout"])), p)
    print(json.dumps(issues, indent=2, default=str))
