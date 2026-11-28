"""The seven data-problem checks, run on the RAW Cinema-Tickets frame (duplicates and all).

Each `check_*` function is pure (frame + params in, dict out) and returns a block shaped like one
issue of `findings.yaml` (`present` plus the keys listed in `showtime.report.ISSUE_KEYS`) with
extra evidence keys. Thresholds come from `params["contract"]["data_checks"]`.

Run `python -m showtime.data_checks` to print the JSON and write it to `contract.paths.data_issues`.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from showtime.eda import _collapse_cinema_day, capacity_agreement, find_constant_runs, jsonable


def _cfg(params: dict) -> tuple[dict, dict]:
    c = params["contract"]
    return c, c["data_checks"]


def _share(mask: pd.Series, ok: pd.Series) -> float | None:
    n = int(ok.sum())
    return None if n == 0 else round(float(mask[ok].mean()), 6)


# ----------------------------------------------------------------------------- 1 leaking column
def check_leaking_column(raw: pd.DataFrame, params: dict) -> dict:
    """Columns that are post-event or derived from the target, found by exact arithmetic identities.

    Identities: capacity == tickets_sold*100/occu_perc (derived from the target),
    ticket_price == total_sales/tickets_sold, total_sales == tickets_sold*ticket_price,
    ticket_use == tickets_sold - tickets_out.
    """
    c, dc = _cfg(params)
    target, rel, ab = c["target"], dc["leak_rel_tol"], dc["leak_abs_tol"]
    ts, sales, price = raw["tickets_sold"], raw["total_sales"], raw["ticket_price"]
    ok = ts > 0
    cap = capacity_agreement(ts, raw[target], raw["capacity"], rel, ab)
    evidence = {
        "capacity_eq_tickets_sold_x100_over_occu": cap["share_within_rel_tol"],
        "ticket_price_eq_total_sales_over_tickets_sold": _share(
            (price - sales / ts.where(ok)).abs() <= rel * price.abs(), ok),
        "total_sales_eq_tickets_sold_x_ticket_price": _share(
            (sales - ts * price).abs() <= rel * sales.abs().clip(lower=1), ok),
        "ticket_use_eq_tickets_sold_minus_tickets_out": _share(
            raw["ticket_use"] == ts - raw["tickets_out"], pd.Series(True, index=raw.index)),
    }
    holds = {k: (v is not None and v >= dc["leak_min_share"]) for k, v in evidence.items()}
    ids = {  # identity -> columns involved
        "capacity_eq_tickets_sold_x100_over_occu": ["capacity", "tickets_sold"],
        "ticket_price_eq_total_sales_over_tickets_sold": ["ticket_price", "total_sales", "tickets_sold"],
        "total_sales_eq_tickets_sold_x_ticket_price": ["total_sales", "tickets_sold", "ticket_price"],
        "ticket_use_eq_tickets_sold_minus_tickets_out": ["ticket_use", "tickets_sold", "tickets_out"],
    }
    present = holds["capacity_eq_tickets_sold_x100_over_occu"]
    if not present:
        return {"present": False, "column": None, "also": [], "evidence": evidence}
    order = [col for col in c["leak_list"]]
    also = {col for name, cols in ids.items() if holds[name] for col in cols} - {"capacity", target}
    also = sorted(also, key=lambda col: (col != "ticket_price", order.index(col) if col in order else 99))
    return {"present": True, "column": "capacity", "also": also, "evidence": evidence,
            "reason": "capacity is the target's own denominator (tickets_sold*100/occu_perc); the others are "
                      "same-day sales figures that only exist after the shows"}


# ----------------------------------------------------------------------------- 2 unit mix-up
def _cinema_stats(raw: pd.DataFrame, dc: dict) -> dict[str, pd.Series]:
    price = raw[raw["ticket_price"] > 0].groupby("cinema_code")["ticket_price"].median()
    d = raw[(raw["occu_perc"] >= dc["unit_min_occu_for_seats"]) & (raw["capacity"] > 0) & (raw["show_time"] > 0)]
    sps = (d["capacity"] / d["show_time"]).round().groupby(d["cinema_code"]).median()
    return {"ticket_price": price, "seats_per_show": sps}


def _unit_outliers(med: pd.Series, dc: dict) -> list[dict]:
    med = med[med > 0].dropna()
    if len(med) < 5:
        return []
    logm = np.log(med.to_numpy())
    center = np.median(logm)
    mad = max(1.4826 * np.median(np.abs(logm - center)), 1e-9)
    factors = np.asarray(dc["unit_factors"], dtype=float)
    out = []
    for i, (cinema, m) in enumerate(med.items()):
        rest = np.delete(logm, i)
        lr = float(logm[i] - np.median(rest))                # log ratio vs the rest of the cinemas
        z = float((logm[i] - center) / mad)
        if abs(lr) < np.log(dc["unit_min_ratio"]) or abs(z) < dc["unit_min_robust_z"]:
            continue
        rel_err = np.abs(abs(lr) / np.log(factors) - 1.0)
        j = int(np.argmin(rel_err))
        if rel_err[j] <= dc["unit_factor_tolerance"]:
            f = float(factors[j])
            out.append({"group_value": cinema, "factor": int(f) if lr > 0 else 1 / f,
                        "ratio": round(float(np.exp(lr)), 3), "robust_z": round(z, 2)})
    return out


def check_unit_mixup(raw: pd.DataFrame, params: dict) -> dict:
    """A cinema whose per-cinema median ticket_price or seats-per-show is a clean 10/12/60/100/1000 factor off."""
    _, dc = _cfg(params)
    hits, scanned = [], {}
    for col, med in _cinema_stats(raw, dc).items():
        m = med[med > 0]
        r = m / m.median()
        scanned[col] = {"n_cinemas": int(len(m)), "min_ratio_to_median": round(float(r.min()), 3),
                        "max_ratio_to_median": round(float(r.max()), 3)}
        hits += [{"column": col, **h} for h in _unit_outliers(med, dc)]
    if not hits:
        return {"present": False, "column": None, "group_value": None, "factor": None, "scanned": scanned}
    best = max(hits, key=lambda h: abs(h["robust_z"]))
    return {"present": True, "column": best["column"], "group_value": str(best["group_value"]),
            "factor": best["factor"], "observed_median_ratio": best["ratio"], "scanned": scanned}


# ----------------------------------------------------------------------------- 3 sentinel
def check_sentinel_value(raw: pd.DataFrame, params: dict) -> dict:
    """A special impossible number repeated in a numeric column. ticket_use negatives are returns, reported apart."""
    c, dc = _cfg(params)
    skip = set(dc["sentinel_skip_columns"])
    found = []
    for col in raw.select_dtypes("number").columns:
        if col in skip:
            continue
        for v in dc["sentinel_candidates"]:
            n = int((raw[col] == v).sum())
            if n >= dc["sentinel_min_count"]:
                found.append({"column": col, "value": int(v), "count": n})
    returns = {col: int((raw[col] < 0).sum()) for col in skip if col in raw.columns}
    base = {"negative_returns_not_sentinels": returns}
    if not found:
        return {"present": False, "column": None, "value": None, "count": None, **base}
    best = max(found, key=lambda f: f["count"])
    return {"present": True, **best, "all_candidates_found": found, **base}


# ----------------------------------------------------------------------------- 4 duplicates
def check_duplicate_rows(raw: pd.DataFrame, params: dict | None = None) -> dict:
    """Number of EXTRA exact copies (rows to delete when keeping the first)."""
    n = int(raw.duplicated().sum())
    return {"present": n > 0, "count": n if n > 0 else None}


# ----------------------------------------------------------------------------- 5 stuck sensor
def check_stuck_sensor(raw: pd.DataFrame, params: dict) -> dict:
    """Cinema-day level run of an identical value for >= stuck_min_run consecutive days.

    Fixed-price runs (ticket_price) are reported as benign: they are real price lists.
    """
    c, dc = _cfg(params)
    d = raw.drop_duplicates()
    d = d[d[c["target"]].notna()]
    min_len = int(dc["stuck_min_run"])
    runs = []
    for col in dc["stuck_columns"]:
        r = find_constant_runs(_collapse_cinema_day(d, col), col, ["cinema_code"], min_len=min_len)
        runs += [{"column": col, "cinema_code": int(x.cinema_code), "value": float(x.value), "start_date": x.start,
                  "end_date": x.end, "length": int(x.length)} for x in r.itertuples()]
    benign = {}
    for col in dc["stuck_benign_columns"]:
        r = find_constant_runs(d, col, ["cinema_code", "film_code"], min_len=min_len)
        benign[col] = {"n_runs": int(len(r)), "n_cinemas": int(r["cinema_code"].nunique()) if len(r) else 0,
                       "verdict": "benign: fixed price lists, not a sensor fault"}
    if not runs:
        return {"present": False, "column": None, "start_date": None, "end_date": None, "benign_runs": benign}
    runs.sort(key=lambda x: -x["length"])
    top = runs[0]
    return {"present": True, "column": top["column"], "cinema_code": top["cinema_code"], "value": top["value"],
            "start_date": top["start_date"].strftime("%Y-%m-%d"), "end_date": top["end_date"].strftime("%Y-%m-%d"),
            "length_days": top["length"], "n_runs": len(runs), "benign_runs": benign}


# ----------------------------------------------------------------------------- 6 target typos
def check_target_typos(raw: pd.DataFrame, params: dict) -> dict:
    """Targets typed 10x too big show up as a SEPARATED high cluster above the bulk.

    Present only when the sorted target values above the tail quantile have a gap >= target_gap_points.
    Values above 100 that form a continuous tail are genuine over-sales (handled by clipping).
    """
    c, dc = _cfg(params)
    y = raw[c["target"]].dropna().sort_values().to_numpy()
    thr = float(np.quantile(y, dc["target_tail_quantile"]))
    tail = y[y >= thr]
    gaps = np.diff(tail)
    max_gap = float(gaps.max()) if len(gaps) else 0.0
    n_over = int((y > dc["target_max_pct"]).sum())
    extra = {"n_over_100": n_over, "max_value": round(float(y.max()), 2), "tail_quantile": dc["target_tail_quantile"],
             "tail_start_value": round(thr, 2), "largest_gap_in_tail": round(max_gap, 2),
             "share_over_100_le_110": round(float(((y > 100) & (y <= 110)).sum() / n_over), 4) if n_over else None}
    if max_gap >= dc["target_gap_points"]:
        cut = int(np.argmax(gaps))
        return {"present": True, "count": int(len(tail) - cut - 1), **extra}
    return {"present": False, "count": None, **extra}


# ----------------------------------------------------------------------------- 7 spelling variants
def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def check_spelling_variants(raw: pd.DataFrame, params: dict) -> dict:
    """Text columns whose levels collapse once case, spaces and punctuation are removed."""
    _, dc = _cfg(params)
    ignore = set(dc["ignore_text_columns"])
    text_cols = [col for col in raw.columns
                 if col not in ignore and (pd.api.types.is_object_dtype(raw[col]) or pd.api.types.is_string_dtype(raw[col]))]
    for col in text_cols:
        levels = sorted(set(raw[col].dropna().astype(str)))
        groups: dict[str, list[str]] = {}
        for lv in levels:
            groups.setdefault(_normalise(lv), []).append(lv)
        bad = sorted(v for g in groups.values() if len(g) > 1 for v in g)
        if bad:
            return {"present": True, "column": col, "true_levels": len(groups), "bad_spellings": bad,
                    "text_columns_checked": text_cols}
    return {"present": False, "column": None, "true_levels": None, "text_columns_checked": text_cols}


# ----------------------------------------------------------------------------- orchestration
def run_all_checks(raw: pd.DataFrame, params: dict) -> dict:
    """Run all seven checks on the raw frame; keys match the `data_issues` block of findings.yaml."""
    return {
        "leaking_column": check_leaking_column(raw, params),
        "unit_mixup": check_unit_mixup(raw, params),
        "sentinel_value": check_sentinel_value(raw, params),
        "duplicate_rows": check_duplicate_rows(raw, params),
        "stuck_sensor": check_stuck_sensor(raw, params),
        "target_typos": check_target_typos(raw, params),
        "spelling_variants": check_spelling_variants(raw, params),
    }


def main() -> int:
    from showtime.config import load_params, resolve

    params = load_params()
    paths = params["contract"]["paths"]
    issues = jsonable(run_all_checks(pd.read_parquet(resolve(paths["raw"])), params))
    text = json.dumps(issues, indent=2)
    out = resolve(paths["data_issues"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
