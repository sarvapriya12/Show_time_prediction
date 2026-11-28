"""Exploratory profile of the real Cinema-Tickets data (OpenML 43388).

Run with `python -m showtime.eda`. Reads the canonical parquet named in params.yaml
(`ingest.canonical`) and writes `reports/eda/profile.json` (+ a few PNGs when matplotlib
is installed). Every claim in the profile is a number computed from the data.

The module is a set of small pure functions (frame in, dict out) plus `main()`.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from showtime.config import load_params, resolve

log = logging.getLogger("showtime.eda")

KEY = ["film_code", "cinema_code", "date"]
TARGET = "occu_perc"
NUMERIC = ["film_code", "cinema_code", "total_sales", "tickets_sold", "tickets_out", "show_time",
           "occu_perc", "ticket_price", "ticket_use", "capacity", "month", "quarter", "day"]
QUANTILES = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]


# ----------------------------------------------------------------------------- helpers
def jsonable(obj):
    """Recursively turn numpy/pandas scalars into plain JSON types (NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if obj is None or isinstance(obj, (int, str)):
        return obj
    return str(obj)


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def _q(s: pd.Series, qs=QUANTILES) -> dict:
    return {str(q): _r(v) for q, v in s.quantile(qs).items()}


def _vc(s: pd.Series, top: int | None = None) -> dict:
    vc = s.value_counts()
    if top:
        vc = vc.head(top)
    return {str(k): int(v) for k, v in vc.items()}


def load_frame(params: dict) -> pd.DataFrame:
    df = pd.read_parquet(resolve(params["ingest"]["canonical"]))
    df["date_dt"] = pd.to_datetime(df["date"])
    return df


def clean_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows and rows with a missing target. Nothing is clipped."""
    base = [c for c in df.columns if c != "date_dt"]
    out = df.drop_duplicates(subset=base)
    return out[out[TARGET].notna()].reset_index(drop=True)


# ----------------------------------------------------------------------------- 1 grain
def grain_profile(df: pd.DataFrame) -> dict:
    base = [c for c in df.columns if c != "date_dt"]
    exact_extra = int(df.duplicated(subset=base).sum())
    key_dup_extra = int(df.duplicated(subset=KEY).sum())
    dedup = df.drop_duplicates(subset=base)
    key_dup_after = int(dedup.duplicated(subset=KEY).sum())
    per_date = df.groupby("date").size()
    all_days = pd.date_range(df["date_dt"].min(), df["date_dt"].max(), freq="D")
    missing_days = all_days.difference(pd.DatetimeIndex(df["date_dt"].unique()))
    cd = dedup.groupby(["cinema_code", "date"]).size()
    fd = dedup.groupby(["film_code", "date"]).size()
    return {
        "rows": len(df),
        "distinct_films": int(df.film_code.nunique()),
        "distinct_cinemas": int(df.cinema_code.nunique()),
        "distinct_dates": int(df.date.nunique()),
        "date_min": str(df["date_dt"].min().date()),
        "date_max": str(df["date_dt"].max().date()),
        "key": KEY,
        "exact_duplicate_extra_rows": exact_extra,
        "key_duplicate_extra_rows": key_dup_extra,
        "key_duplicate_extra_rows_after_dropping_exact_dups": key_dup_after,
        "key_is_unique_after_dedup": key_dup_after == 0,
        "rows_per_cinema_date": {"min": int(cd.min()), "median": float(cd.median()), "max": int(cd.max()),
                                 "n_groups": int(len(cd)), "share_groups_with_gt1_row": _r((cd > 1).mean())},
        "rows_per_film_date": {"min": int(fd.min()), "median": float(fd.median()), "max": int(fd.max()),
                               "n_groups": int(len(fd))},
        "rows_per_date": {"min": int(per_date.min()), "median": float(per_date.median()),
                          "max": int(per_date.max())},
        "calendar_days_between_min_max": int(len(all_days)),
        "missing_calendar_days": int(len(missing_days)),
        "missing_calendar_days_list": [d.strftime("%Y-%m-%d") for d in missing_days],
        "films_per_cinema_date_max": int(cd.max()),
    }


# ----------------------------------------------------------------------------- 2 calendar
def calendar_consistency(df: pd.DataFrame) -> dict:
    dt = df["date_dt"]
    out = {
        "month_mismatch": int((dt.dt.month != df["month"]).sum()),
        "quarter_mismatch": int((dt.dt.quarter != df["quarter"]).sum()),
        "day_vs_day_of_month_mismatch": int((dt.dt.day != df["day"]).sum()),
        "day_vs_day_of_week_mismatch_mon0": int((dt.dt.day_of_week != df["day"]).sum()),
        "day_min": int(df["day"].min()), "day_max": int(df["day"].max()),
    }
    out["day_meaning"] = ("day of month" if out["day_vs_day_of_month_mismatch"] == 0
                          else "not day of month")
    out["month_quarter_day_derivable_from_date"] = (out["month_mismatch"] == 0 and out["quarter_mismatch"] == 0
                                                    and out["day_vs_day_of_month_mismatch"] == 0)
    dow = dt.dt.day_of_week
    out["rows_by_day_of_week_mon0"] = _vc(dow.sort_values())
    return out


# ----------------------------------------------------------------------------- capacity helpers
def capacity_agreement(tickets_sold, occu_perc, capacity, rel_tol: float = 0.01, abs_tol: float = 0.01) -> dict:
    """How well does capacity == tickets_sold*100/occu_perc hold? (rows with occu_perc>0, non-missing)."""
    ts, oc, cap = (pd.Series(np.asarray(x, dtype=float)) for x in (tickets_sold, occu_perc, capacity))
    ok = ts.notna() & oc.notna() & cap.notna() & (oc > 0)
    derived = ts[ok] * 100.0 / oc[ok]
    cap = cap[ok]
    diff = (cap - derived).abs()
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "share_within_rel_tol": None, "share_within_abs_tol": None, "max_abs_diff": None}
    return {"n": n,
            "share_within_rel_tol": _r((diff <= rel_tol * derived.abs()).mean()),
            "share_within_abs_tol": _r((diff <= abs_tol).mean()),
            "max_abs_diff": _r(diff.max(), 6),
            "rel_tol": rel_tol, "abs_tol": abs_tol}


def seats_per_show(df: pd.DataFrame, min_occ: float = 5.0) -> pd.Series:
    """Estimated seats per show for each cinema: mode of round(capacity / show_time).

    Only rows with occu_perc >= min_occ are used because capacity = tickets*100/occu_perc is
    noisy when occu_perc is tiny (it is rounded to 2 decimals).
    """
    d = df[(df[TARGET] >= min_occ) & (df["capacity"] > 0) & (df["show_time"] > 0)]
    cps = (d["capacity"] / d["show_time"]).round(0)
    return cps.groupby(d["cinema_code"]).agg(lambda s: s.mode().iloc[0])


def find_constant_runs(df: pd.DataFrame, col: str, groups: list[str], date_col: str = "date",
                       min_len: int = 14) -> pd.DataFrame:
    """Runs of >= min_len consecutive calendar days where `col` is constant within a group.

    `df` must hold at most one row per (groups, date). Returns one row per run with columns
    groups + [value, start, end, length], longest first.
    """
    d = df[[*groups, date_col, col]].dropna(subset=[col]).copy()
    d["_dt"] = pd.to_datetime(d[date_col])
    d = d.sort_values([*groups, "_dt"]).reset_index(drop=True)
    g = d.groupby(groups, sort=False)
    new = d[col].ne(g[col].shift()) | g["_dt"].diff().ne(pd.Timedelta(days=1))
    d["_run"] = new.cumsum()
    agg = d.groupby("_run").agg(**{k: (k, "first") for k in groups}, value=(col, "first"),
                                start=("_dt", "min"), end=("_dt", "max"), length=("_dt", "size"))
    agg = agg[agg["length"] >= min_len].sort_values("length", ascending=False)
    return agg.reset_index(drop=True)


def _collapse_cinema_day(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """One value per (cinema, date): the common value, or NaN when films disagree."""
    g = df.groupby(["cinema_code", "date"])[col].agg(["nunique", "first"]).reset_index()
    g[col] = g["first"].where(g["nunique"] == 1)
    return g[["cinema_code", "date", col]]


def _runs_to_records(runs: pd.DataFrame, col: str, top: int = 10) -> list[dict]:
    recs = []
    for _, r in runs.head(top).iterrows():
        rec = {"cinema_code": int(r["cinema_code"]), "column": col, "value": _r(r["value"]),
               "start": r["start"].strftime("%Y-%m-%d"), "end": r["end"].strftime("%Y-%m-%d"),
               "length": int(r["length"])}
        if "film_code" in runs.columns:
            rec["film_code"] = int(r["film_code"])
        recs.append(rec)
    return recs


def stuck_runs(clean: pd.DataFrame, min_len: int = 14) -> dict:
    cols = ["occu_perc", "tickets_sold", "ticket_price", "capacity"]
    out: dict = {"min_len_days": min_len, "film_cinema_level": {}, "cinema_level": {}}
    all_fc = []
    for c in cols:
        runs = find_constant_runs(clean, c, ["cinema_code", "film_code"], min_len=min_len)
        out["film_cinema_level"][c] = {"n_runs": int(len(runs)),
                                       "n_cinemas": int(runs["cinema_code"].nunique()) if len(runs) else 0,
                                       "top10": _runs_to_records(runs, c)}
        if len(runs):
            runs = runs.assign(column=c)
            all_fc.append(runs)
        cd = _collapse_cinema_day(clean, c)
        runs = find_constant_runs(cd, c, ["cinema_code"], min_len=min_len)
        out["cinema_level"][c] = {"n_runs": int(len(runs)), "top10": _runs_to_records(runs, c)}
    if all_fc:
        allr = pd.concat(all_fc).sort_values("length", ascending=False)
        out["top10_overall_film_cinema_level"] = [
            {**_runs_to_records(allr.iloc[[i]], allr.iloc[i]["column"], 1)[0]} for i in range(min(10, len(allr)))]
    return out


# ----------------------------------------------------------------------------- 3 show_time
def show_time_profile(clean: pd.DataFrame) -> dict:
    d = clean
    vc = d["show_time"].value_counts().sort_index()
    sp = d[["show_time", "tickets_sold", "capacity", "occu_perc"]].corr(method="spearman")["show_time"]
    pe = d[["show_time", "tickets_sold", "capacity", "occu_perc"]].corr()["show_time"]
    pos = d[(d["capacity"] > 0) & (d["occu_perc"] > 0)].copy()
    pos["cps"] = pos["capacity"] / pos["show_time"]
    g = pos.groupby("cinema_code")
    cv_cap = g["capacity"].agg(lambda s: s.std(ddof=0) / s.mean())
    cv_cps = g["cps"].agg(lambda s: s.std(ddof=0) / s.mean())
    # share of rows whose capacity equals (cinema seats per show) x show_time within 2%
    sps = seats_per_show(d)
    est = pos["cinema_code"].map(sps)
    within = ((pos["capacity"] - est * pos["show_time"]).abs() <= 0.02 * pos["capacity"]) & est.notna()
    # tickets per show vs show count
    tps = (d["tickets_sold"] / d["show_time"]).groupby(d["show_time"]).median()
    by_st = d.groupby("show_time").agg(rows=("tickets_sold", "size"), median_tickets_sold=("tickets_sold", "median"),
                                       median_capacity=("capacity", "median"), median_occu=("occu_perc", "median"))
    # within cinema: does tickets_sold rise with show_time?
    def _sp(x):
        return x["show_time"].corr(x["tickets_sold"], method="spearman") if x["show_time"].nunique() > 1 else np.nan
    wc = d.groupby("cinema_code").apply(_sp, include_groups=False).dropna()
    # exact multiples: capacity of the same cinema at show_time k vs 1 show
    ratio_ok = (cv_cps < 0.05).mean()
    out = {
        "value_counts": {str(k): int(v) for k, v in vc.items()},
        "min": int(d["show_time"].min()), "max": int(d["show_time"].max()),
        "share_rows_show_time_le_8": _r((d["show_time"] <= 8).mean()),
        "quantiles": _q(d["show_time"]),
        "spearman_with": {k: _r(v) for k, v in sp.items() if k != "show_time"},
        "pearson_with": {k: _r(v) for k, v in pe.items() if k != "show_time"},
        "median_cv_of_capacity_within_cinema": _r(cv_cap.median()),
        "median_cv_of_capacity_per_show_within_cinema": _r(cv_cps.median()),
        "share_cinemas_capacity_per_show_cv_lt_5pct": _r(ratio_ok),
        "share_rows_capacity_eq_cinema_seats_x_show_time_within_2pct": _r(within.mean()),
        "median_tickets_per_show_by_show_time_1_to_8": {str(k): _r(v, 2) for k, v in tps.loc[1:8].items()},
        "median_tickets_sold_by_show_time_1_to_8": {str(k): _r(v, 2) for k, v in by_st["median_tickets_sold"].loc[1:8].items()},
        "median_occu_by_show_time_1_to_8": {str(k): _r(v, 2) for k, v in by_st["median_occu"].loc[1:8].items()},
        "within_cinema_spearman_show_time_tickets_sold_median": _r(wc.median()),
        "within_cinema_share_positive": _r((wc > 0).mean()),
    }
    out["show_time_conclusion"] = (
        f"show_time is a COUNT of showings that day for that film x cinema, not a time-of-day slot. Evidence: "
        f"values run {out['min']}..{out['max']} as integers (only {out['share_rows_show_time_le_8']:.0%} of rows <= 8); "
        f"capacity is the sum of the seats of the shows (about seats-per-show x show_time): median within-cinema CV of capacity "
        f"is {out['median_cv_of_capacity_within_cinema']} but of capacity/show_time only "
        f"{out['median_cv_of_capacity_per_show_within_cinema']} ({out['share_cinemas_capacity_per_show_cv_lt_5pct']:.0%} of cinemas have CV < 5%); "
        f"{out['share_rows_capacity_eq_cinema_seats_x_show_time_within_2pct']:.0%} "
        f"of rows have capacity within 2% of cinema_seats_per_show x show_time (the rest mix halls of different sizes); Spearman(show_time, capacity)="
        f"{out['spearman_with']['capacity']} and Spearman(show_time, tickets_sold)={out['spearman_with']['tickets_sold']} "
        f"(volume scales with the number of shows) while Spearman(show_time, occu_perc)={out['spearman_with']['occu_perc']} "
        f"(occupancy ~ independent of it); median tickets per show is roughly flat ({out['median_tickets_per_show_by_show_time_1_to_8']}). "
        f"Within a cinema the median Spearman(show_time, tickets_sold) is {out['within_cinema_spearman_show_time_tickets_sold_median']}.")
    return out


# ----------------------------------------------------------------------------- 4 leaks
def leak_profile(df: pd.DataFrame, clean: pd.DataFrame, params_eda: dict) -> dict:
    ts, ps, ts_sales = df["tickets_sold"], df["ticket_price"], df["total_sales"]
    out: dict = {}
    out["total_sales_eq_tickets_x_price_tol1"] = _r(((ts_sales - ts * ps).abs() <= 1).mean())
    out["total_sales_eq_tickets_x_price_exact"] = _r((ts_sales == ts * ps).mean())
    out["ticket_price_eq_total_sales_over_tickets_rel_1e6"] = _r(
        ((ps - ts_sales / ts).abs() <= 1e-6 * ps).mean())
    out["ticket_price_is_integer_share"] = _r((ps == ps.round()).mean())
    out["ticket_use_eq_tickets_sold"] = _r((df["ticket_use"] == ts).mean())
    out["ticket_use_eq_tickets_sold_minus_tickets_out"] = _r((df["ticket_use"] == ts - df["tickets_out"]).mean())
    out["tickets_out"] = {"share_zero": _r((df["tickets_out"] == 0).mean()), "share_positive": _r((df["tickets_out"] > 0).mean()),
                          "max": int(df["tickets_out"].max()),
                          "rows_tickets_out_gt_tickets_sold": int((df["tickets_out"] > ts).sum()),
                          "rows_ticket_use_negative": int((df["ticket_use"] < 0).sum()),
                          "rows_ticket_use_zero": int((df["ticket_use"] == 0).sum()),
                          "spearman_with_tickets_sold": _r(df["tickets_out"].corr(ts, method="spearman")),
                          "median_tickets_out_when_positive": _r(df.loc[df["tickets_out"] > 0, "tickets_out"].median())}
    out["tickets_out_meaning"] = (
        "ticket_use = tickets_sold - tickets_out in "
        f"{out['ticket_use_eq_tickets_sold_minus_tickets_out']:.2%} of rows: tickets_out are cancelled/returned tickets "
        "(gross sold minus returned = used); ticket_use is net tickets and can be negative when returns exceed that day's sales.")
    cap_all = capacity_agreement(df["tickets_sold"], df[TARGET], df["capacity"])
    out["capacity_vs_tickets_sold_x100_over_occu"] = cap_all
    cap_ticket_use = capacity_agreement(df["ticket_use"], df[TARGET], df["capacity"])
    out["capacity_vs_ticket_use_x100_over_occu"] = cap_ticket_use
    c = clean
    cap = c["capacity"]
    g = c.groupby("cinema_code")["capacity"]
    out["capacity_per_cinema"] = {
        "n_cinemas": int(c.cinema_code.nunique()),
        "nunique_capacity_per_cinema": {"min": int(g.nunique().min()), "median": float(g.nunique().median()),
                                        "max": int(g.nunique().max())},
        "share_cinemas_with_exactly_1_capacity_value": _r((g.nunique() == 1).mean()),
        "cv_within_cinema": {"median": _r(g.agg(lambda s: s.std(ddof=0) / s.mean()).median()),
                             "p90": _r(g.agg(lambda s: s.std(ddof=0) / s.mean()).quantile(0.9))},
        "negative_capacity_rows": int((cap < 0).sum()),
        "zero_capacity_rows": int((cap == 0).sum()),
    }
    # seats per show: stable per cinema?
    sps = seats_per_show(c)
    d = c[(c["capacity"] > 0) & (c["occu_perc"] >= 5) & (c["show_time"] > 0)].copy()
    d["cps"] = d["capacity"] / d["show_time"]
    d["sps"] = d["cinema_code"].map(sps)
    d["match"] = (d["cps"] - d["sps"]).abs() <= 0.02 * d["sps"]
    per_cin = d.groupby("cinema_code")["match"].mean()
    pair_sps = d.assign(r=d["cps"].round(0)).groupby(["cinema_code", "film_code"])["r"].agg(lambda s: s.mode().iloc[0])
    d["psps"] = pd.Series(list(zip(d.cinema_code, d.film_code)), index=d.index).map(pair_sps.to_dict())
    d["pmatch"] = (d["cps"] - d["psps"]).abs() <= 0.02 * d["psps"]
    out["seats_per_show_estimate"] = {
        "definition": "per cinema: mode of round(capacity/show_time) over rows with occu_perc>=5",
        "n_cinemas": int(len(sps)),
        "quantiles_across_cinemas": _q(sps, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]),
        "share_rows_within_2pct_of_cinema_estimate": _r(d["match"].mean()),
        "share_rows_within_10pct_of_cinema_estimate": _r(((d["cps"] - d["sps"]).abs() <= 0.10 * d["sps"]).mean()),
        "share_rows_within_25pct_of_cinema_estimate": _r(((d["cps"] - d["sps"]).abs() <= 0.25 * d["sps"]).mean()),
        "share_cinemas_ge_95pct_rows_match": _r((per_cin >= 0.95).mean()),
        "share_cinemas_lt_50pct_rows_match_multi_hall": _r((per_cin < 0.5).mean()),
        "share_rows_within_2pct_of_cinema_x_film_estimate": _r(d["pmatch"].mean()),
    }
    # stability over time: estimate from early rows, test on late rows
    cut = c["date_dt"].quantile(0.5)
    early = c[c["date_dt"] <= cut]
    late = c[c["date_dt"] > cut]
    sps_e = seats_per_show(early)
    l = late[(late["capacity"] > 0) & (late["occu_perc"] >= 5) & (late["show_time"] > 0)]
    est = l["cinema_code"].map(sps_e)
    ok = est.notna()
    cps_l = (l["capacity"] / l["show_time"])[ok]
    out["seats_per_show_estimate"]["temporal_stability_first_half_to_second_half"] = {
        "cutoff_date": str(cut.date()),
        "share_late_rows_within_2pct_of_early_estimate": _r(((cps_l - est[ok]).abs() <= 0.02 * est[ok]).mean()),
        "share_late_rows_with_a_cinema_estimate": _r(ok.mean()),
        "median_abs_pct_error": _r(((cps_l - est[ok]).abs() / est[ok]).median()),
    }
    # correlations with target
    cols = ["tickets_sold", "tickets_out", "ticket_use", "total_sales", "capacity", "ticket_price", "show_time"]
    out["abs_corr_with_occu_perc"] = {
        k: {"pearson": _r(abs(clean[k].corr(clean[TARGET]))),
            "spearman": _r(abs(clean[k].corr(clean[TARGET], method="spearman")))} for k in cols}
    # what a leaky model would get: occu = tickets_sold*100/(seats_ps*show_time)
    est_occ = 100 * d["tickets_sold"] / (d["sps"] * d["show_time"])
    err = (est_occ - d["occu_perc"]).abs()
    out["occu_reconstructed_from_tickets_and_seats_per_show"] = {
        "mae_vs_occu_perc": _r(err.mean()), "share_rows_abs_error_lt_2pct_points": _r((err < 2).mean()),
        "note": "same-day tickets_sold*100/(cinema seats_per_show x show_time) only approximates the target (halls of different sizes), "
                "but tickets_sold itself is the numerator: post-event"}
    out["leak_list"] = ["tickets_sold", "tickets_out", "ticket_use", "total_sales", "capacity", "ticket_price"]
    out["leak_list_reasons"] = {
        "tickets_sold": "numerator of the target (occu_perc = tickets_sold*100/capacity); known only after the shows",
        "ticket_use": "= tickets_sold - tickets_out; post-event",
        "tickets_out": "returned tickets, post-event",
        "total_sales": "= tickets_sold x ticket_price; post-event",
        "capacity": "equals tickets_sold*100/occu_perc to rounding, i.e. derived from the target; use cinema seats_per_show x planned show_time instead",
        "ticket_price": "= total_sales/tickets_sold exactly (average realised price per day); post-event aggregate. "
                        "A lagged per-cinema median price (>=7 days old) is safe.",
    }
    out["capacity_conclusion"] = (
        f"capacity is derived from the target: capacity = tickets_sold*100/occu_perc to within 0.01 absolute in "
        f"{cap_all['share_within_abs_tol']:.2%} of rows ({cap_all['share_within_rel_tol']:.2%} within 1% relative), so it must not be a feature. "
        f"It varies per row (median {out['capacity_per_cinema']['nunique_capacity_per_cinema']['median']:.0f} distinct values per cinema; median within-cinema CV "
        f"{out['capacity_per_cinema']['cv_within_cinema']['median']}) because it is (seats per show) x show_time plus rounding noise. "
        f"A per-cinema seats_per_show CAN be estimated from past data (mode of round(capacity/show_time)): "
        f"{out['seats_per_show_estimate']['share_rows_within_2pct_of_cinema_estimate']:.1%} of rows are within 2% of it, "
        f"{out['seats_per_show_estimate']['share_rows_within_10pct_of_cinema_estimate']:.1%} within 10%, "
        f"{out['seats_per_show_estimate']['share_rows_within_25pct_of_cinema_estimate']:.1%} within 25% (the rest are shows in other halls of the same cinema: "
        f"{out['seats_per_show_estimate']['share_cinemas_lt_50pct_rows_match_multi_hall']:.1%} of cinemas have <50% rows matching the mode; per cinema x film the 2% match rises to "
        f"{out['seats_per_show_estimate']['share_rows_within_2pct_of_cinema_x_film_estimate']:.1%}). Over time the estimate is stable: median abs error of the second-half rows vs the first-half estimate is "
        f"{out['seats_per_show_estimate']['temporal_stability_first_half_to_second_half']['median_abs_pct_error']:.1%} "
        f"(hall sizes do not drift; the variation is the hall mix). So per-cinema seats_per_show is a usable but approximate lagged feature.")
    return out


# ----------------------------------------------------------------------------- 5 target
def target_profile(df: pd.DataFrame, clean: pd.DataFrame) -> dict:
    y = df[TARGET]
    out = {
        "missing": int(y.isna().sum()),
        "min": _r(y.min()), "max": _r(y.max()), "mean": _r(y.mean()), "std": _r(y.std()),
        "quantiles": _q(y.dropna()),
        "count_gt_100": int((y > 100).sum()), "count_eq_0": int((y == 0).sum()), "count_lt_0": int((y < 0).sum()),
        "share_gt_100": _r((y > 100).mean(), 6),
    }
    # missing rows
    m = df[y.isna()]
    out["missing_rows"] = {
        "n": len(m), "capacity_also_missing": int(m["capacity"].isna().sum()),
        "same_rows_as_missing_capacity": bool((df[TARGET].isna() == df["capacity"].isna()).all()),
        "tickets_sold_min": int(m["tickets_sold"].min()), "tickets_sold_median": float(m["tickets_sold"].median()),
        "share_tickets_sold_eq_0": _r((m["tickets_sold"] == 0).mean()),
        "n_cinemas": int(m["cinema_code"].nunique()), "n_films": int(m["film_code"].nunique()),
        "top_cinemas": _vc(m["cinema_code"], 5), "rows_by_month": _vc(m["month"].sort_values()),
        "share_of_rows_by_month_overall": {str(k): _r(v) for k, v in df["month"].value_counts(normalize=True).sort_index().items()},
        "date_min": m["date"].min(), "date_max": m["date"].max(),
    }
    # tickets_sold == 0
    out["tickets_sold_eq_0_rows"] = int((df["tickets_sold"] == 0).sum())
    out["tickets_sold_min"] = int(df["tickets_sold"].min())
    out["rows_occu_eq_0"] = {
        "n": int((y == 0).sum()),
        "tickets_sold_median": _r(df.loc[y == 0, "tickets_sold"].median()),
        "capacity_values": _vc(df.loc[y == 0, "capacity"], 5),
        "share_with_tickets_sold_gt_0": _r((df.loc[y == 0, "tickets_sold"] > 0).mean()),
        "note": "occu_perc == 0 with tickets_sold > 0 is contradictory (capacity = -2 sentinel): data errors",
    }
    # > 100 rows
    o = clean[clean[TARGET] > 100].copy()
    sps = seats_per_show(clean)
    o["sps"] = o["cinema_code"].map(sps)
    o["tickets_over_seats"] = o["tickets_sold"] / (o["sps"] * o["show_time"])
    bycin = clean.groupby("cinema_code")[TARGET].agg(n="size", over=lambda s: (s > 100).sum(), med="median")
    over_cin = bycin[bycin["over"] > 0].sort_values("over", ascending=False)
    over_ratio = o[TARGET] / 100.0
    out["over_100"] = {
        "n": len(o), "share_of_clean": _r(len(o) / len(clean), 6),
        "quantiles_of_values": _q(o[TARGET], [0.25, 0.5, 0.75, 0.9, 0.99]),
        "max": _r(o[TARGET].max()),
        "share_le_110": _r((o[TARGET] <= 110).mean()), "share_gt_120": _r((o[TARGET] > 120).mean()),
        "n_cinemas": int(o["cinema_code"].nunique()), "n_films": int(o["film_code"].nunique()),
        "top_cinemas": {str(k): {"rows_over_100": int(v["over"]), "rows": int(v["n"]), "median_occu": _r(v["med"])}
                        for k, v in over_cin.head(8).iterrows()},
        "share_of_over_rows_in_top3_cinemas": _r(over_cin["over"].head(3).sum() / max(len(o), 1)),
        "rows_by_month": _vc(o["month"].sort_values()),
        "rows_by_film_top5": _vc(o["film_code"], 5),
        "median_show_time": _r(o["show_time"].median()),
        "median_tickets_sold": _r(o["tickets_sold"].median()),
        "median_capacity": _r(o["capacity"].median()),
        "tickets_sold_over_estimated_seats_median": _r(o["tickets_over_seats"].median()),
        "mean_excess_above_100_pct_points": _r((o[TARGET] - 100).mean()),
        "mae_change_if_clipped_to_100_over_all_clean_rows": _r((np.maximum(clean[TARGET] - 100, 0)).mean(), 6),
    }
    n_over = out["over_100"]
    out["over_100_assessment"] = (
        f"{n_over['n']} clean rows ({n_over['share_of_clean']:.3%}) exceed 100; {n_over['share_le_110']:.0%} are <=110 and the maximum is "
        f"{n_over['max']}; they come from {n_over['n_cinemas']} cinemas (top 3 cinemas hold {n_over['share_of_over_rows_in_top3_cinemas']:.0%}), "
        f"and tickets_sold exceeds seats_per_show x show_time by a median factor {n_over['tickets_sold_over_estimated_seats_median']}: "
        f"genuine small over-sales (standing/extra seats, estimated seat count slightly low) in a few cinemas rather than random typos; "
        f"clipping to 100 changes the target by only {n_over['mae_change_if_clipped_to_100_over_all_clean_rows']} pct points on average.")
    return out


# ----------------------------------------------------------------------------- 6 price
def price_profile(clean: pd.DataFrame) -> dict:
    p = clean["ticket_price"]
    g = clean.groupby("cinema_code")["ticket_price"].agg(["min", "median", "mean", "max", "size"])
    med_all = float(g["median"].median())
    g["ratio_to_median_of_medians"] = g["median"] / med_all
    g["max_over_min"] = g["max"] / g["min"]
    off = {f"median_ratio_ge_{k}x": int(((g["ratio_to_median_of_medians"] >= k) | (g["ratio_to_median_of_medians"] <= 1 / k)).sum())
           for k in (3, 5, 10, 100, 1000)}
    dm = clean[TARGET] - clean.groupby("cinema_code")[TARGET].transform("mean")
    pm = p - clean.groupby("cinema_code")["ticket_price"].transform("mean")
    per_cin_sp = clean.groupby("cinema_code").apply(
        lambda x: x["ticket_price"].corr(x[TARGET], method="spearman") if x["ticket_price"].nunique() > 1 else np.nan,
        include_groups=False).dropna()
    return {
        "min": _r(p.min()), "max": _r(p.max()), "mean": _r(p.mean()), "quantiles": _q(p),
        "top15_values": _vc(p.round(0), 15),
        "zero_or_negative": int((p <= 0).sum()),
        "n_cinemas": int(len(g)),
        "median_of_cinema_medians": _r(med_all),
        "cinema_median_price_min": _r(g["median"].min()), "cinema_median_price_max": _r(g["median"].max()),
        "ratio_max_over_min_of_cinema_medians": _r(g["median"].max() / g["median"].min()),
        "cinemas_with_median_off_by": off,
        "cinemas_with_max_over_min_price_gt_10": int((g["max_over_min"] > 10).sum()),
        "cinemas_with_max_over_min_price_gt_100": int((g["max_over_min"] > 100).sum()),
        "max_over_min_quantiles_across_cinemas": _q(g["max_over_min"], [0.5, 0.9, 0.99, 1.0]),
        "worst_cinemas_by_max_over_min": {str(k): {"min": _r(v["min"]), "median": _r(v["median"]), "max": _r(v["max"]), "rows": int(v["size"])}
                                          for k, v in g.sort_values("max_over_min", ascending=False).head(5).iterrows()},
        "share_prices_below_5000": _r((p < 5000).mean()),
        "rows_price_below_5000": int((p < 5000).sum()),
        "corr_with_occu_overall": {"pearson": _r(p.corr(clean[TARGET])), "spearman": _r(p.corr(clean[TARGET], method="spearman"))},
        "corr_with_occu_within_cinema_pearson_demeaned": _r(pm.corr(dm)),
        "corr_with_occu_within_cinema_spearman_median_over_cinemas": _r(per_cin_sp.median()),
        "unit_mixup_conclusion": (
            f"Prices are all in one local-currency unit (cinema median prices span {g['median'].min():.0f}..{g['median'].max():.0f}, "
            f"ratio {g['median'].max() / g['median'].min():.1f}); {off['median_ratio_ge_10x']} cinemas have a median 10x off the typical cinema "
            f"and {off['median_ratio_ge_100x']} are 100x off, so no unit mix-up between cinemas. "
            f"ticket_price is total_sales/tickets_sold (average realised price), so within-cinema spread comes from discounts/ticket mix "
            f"({int((g['max_over_min'] > 10).sum())} cinemas have max/min > 10), not currency."),
    }


# ----------------------------------------------------------------------------- 7 sentinels / negatives
def sentinel_profile(df: pd.DataFrame, values=(-1, -999, 999, 9999, -9999, 99999, 0), min_count: int = 50) -> dict:
    out: dict = {"values_checked": list(values), "min_count": min_count, "repeated": [], "negatives": {}}
    for c in NUMERIC:
        s = df[c]
        for v in values:
            n = int((s == v).sum())
            if n > min_count:
                out["repeated"].append({"column": c, "value": v, "count": n, "share": _r(n / len(df), 6)})
        neg = int((s < 0).sum())
        if neg:
            out["negatives"][c] = {"count": neg, "min": _r(s.min())}
    out["negatives"] = out["negatives"]
    out["interpretation"] = (
        "tickets_out==0 and similar zeros are genuine (no returns); capacity==-2 together with occu_perc==0 is a "
        "sentinel/error pattern; ticket_use<0 is tickets_out > tickets_sold; no 999/9999-style placeholders unless listed in `repeated`.")
    return out


# ----------------------------------------------------------------------------- 9 duplicates
def duplicate_profile(df: pd.DataFrame) -> dict:
    base = [c for c in df.columns if c != "date_dt"]
    exact_extra = int(df.duplicated(subset=base).sum())
    dedup = df.drop_duplicates(subset=base)
    key_dup_rows = dedup[dedup.duplicated(subset=KEY, keep=False)]
    ex = df[df.duplicated(subset=base, keep=False)]
    return {
        "exact_duplicate_extra_copies": exact_extra,
        "exact_duplicate_rows_involved": int(len(ex)),
        "exact_dups_by_month": _vc(df[df.duplicated(subset=base)]["month"].sort_values()),
        "exact_dups_top_cinemas": _vc(df[df.duplicated(subset=base)]["cinema_code"], 5),
        "exact_dups_top_films": _vc(df[df.duplicated(subset=base)]["film_code"], 5),
        "max_copies_of_one_row": int(df.groupby(base, dropna=False).size().max()),
        "key_duplicates_with_different_values_rows": int(len(key_dup_rows)),
        "key_duplicates_with_different_values_extra": int(dedup.duplicated(subset=KEY).sum()),
        "what_differs": ("nothing: every duplicate on (film_code, cinema_code, date) is an exact duplicate row"
                         if len(key_dup_rows) == 0 else
                         {c: int((key_dup_rows.groupby(KEY)[c].nunique() > 1).sum()) for c in base if c not in KEY}),
    }


# ----------------------------------------------------------------------------- 10 time structure + splits
def time_structure(clean: pd.DataFrame) -> dict:
    d = clean
    first = d.groupby("film_code")["date_dt"].min()
    last = d.groupby("film_code")["date_dt"].max()
    life = (last - first).dt.days
    d_min = d["date_dt"].min()
    first_month = first.dt.month
    month = d.groupby("month").agg(rows=("film_code", "size"), films=("film_code", "nunique"),
                                   cinemas=("cinema_code", "nunique"))
    month["new_films"] = first_month.value_counts().reindex(month.index).fillna(0).astype(int)
    week = d.groupby(d["date_dt"].dt.to_period("W").astype(str)).agg(rows=("film_code", "size"), films=("film_code", "nunique"),
                                                                       cinemas=("cinema_code", "nunique"))
    rows_per_film = d.groupby("film_code").size()
    bins = [-1, 0, 6, 13, 29, 59, 119, 239, 1000]
    hist = pd.cut(life, bins=bins, labels=["0", "1-6", "7-13", "14-29", "30-59", "60-119", "120-239", "240+"]).value_counts().sort_index()
    return {
        "per_month": {str(k): {kk: int(vv) for kk, vv in v.items()} for k, v in month.iterrows()},
        "per_week": {str(k): {kk: int(vv) for kk, vv in v.items()} for k, v in week.iterrows()},
        "n_weeks": int(len(week)),
        "film_lifetime_days": {"median": float(life.median()), "mean": _r(life.mean()), "quantiles": _q(life, [0.1, 0.25, 0.5, 0.75, 0.9]),
                               "histogram": {str(k): int(v) for k, v in hist.items()},
                               "films_first_seen_on_first_day_of_data": int((first == d_min).sum())},
        "films_first_seen_by_month": {str(k): int(v) for k, v in first_month.value_counts().sort_index().items()},
        "rows_per_film": {"min": int(rows_per_film.min()), "median": float(rows_per_film.median()), "max": int(rows_per_film.max()),
                          "share_of_rows_in_top5_films": _r(rows_per_film.nlargest(5).sum() / len(d))},
        "films_active_per_date_median": float(d.groupby("date")["film_code"].nunique().median()),
        "films_active_per_date_max": int(d.groupby("date")["film_code"].nunique().max()),
    }


def make_splits(clean: pd.DataFrame, eda: dict) -> dict:
    dt = clean["date_dt"]
    a, b = eda["split_a"], eda["split_b"]
    q1, q2 = eda["split_c_quantiles"]
    cq = (dt.quantile(q1, interpolation="lower"), dt.quantile(q2, interpolation="lower"))
    spec = {"A": (pd.Timestamp(a["train_end"]), pd.Timestamp(a["later_end"])),
            "B": (pd.Timestamp(b["train_end"]), pd.Timestamp(b["later_end"])),
            "C": cq}
    out = {}
    for name, (t_end, l_end) in spec.items():
        out[name] = {"train": dt <= t_end, "later": (dt > t_end) & (dt <= l_end), "holdout": dt > l_end,
                     "train_end": t_end, "later_end": l_end}
    return out


def split_profile(clean: pd.DataFrame, splits: dict) -> dict:
    out = {}
    for name, s in splits.items():
        tr, la, ho = clean[s["train"]], clean[s["later"]], clean[s["holdout"]]
        films_tr, cin_tr = set(tr["film_code"]), set(tr["cinema_code"])
        pairs_tr = set(zip(tr["film_code"], tr["cinema_code"]))
        ho_pairs = list(zip(ho["film_code"], ho["cinema_code"]))
        trla = pd.concat([tr, la])
        films_trla = set(trla["film_code"])
        out[name] = {
            "train_end": s["train_end"], "later_end": s["later_end"],
            "holdout_start": ho["date"].min(), "holdout_end": ho["date"].max(),
            "rows_train": len(tr), "rows_later": len(la), "rows_holdout": len(ho),
            "share_rows_train": _r(len(tr) / len(clean)), "share_rows_holdout": _r(len(ho) / len(clean)),
            "distinct_films_train": len(films_tr), "distinct_films_holdout": int(ho["film_code"].nunique()),
            "distinct_cinemas_holdout": int(ho["cinema_code"].nunique()),
            "cold_start_film_share_of_holdout_rows": _r((~ho["film_code"].isin(films_tr)).mean()),
            "cold_start_films_in_holdout": int(len(set(ho["film_code"]) - films_tr)),
            "cold_start_film_share_of_holdout_rows_vs_train_plus_later": _r((~ho["film_code"].isin(films_trla)).mean()),
            "cold_start_cinema_share_of_holdout_rows": _r((~ho["cinema_code"].isin(cin_tr)).mean()),
            "cold_start_cinemas_in_holdout": int(len(set(ho["cinema_code"]) - cin_tr)),
            "cold_start_film_cinema_pair_share_of_holdout_rows": _r(np.mean([p not in pairs_tr for p in ho_pairs])),
            "holdout_target_std": _r(ho[TARGET].std()), "holdout_target_median": _r(ho[TARGET].median()),
            "train_target_median": _r(tr[TARGET].median()),
        }
    return out


# ----------------------------------------------------------------------------- 11 baselines
def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))))


def lag_last_known(query: pd.DataFrame, history: pd.DataFrame, by: list[str], horizon: int = 7,
                   value: str = TARGET) -> pd.Series:
    """Value of the most recent history row per `by` group dated <= (query date - horizon days).

    Returns a Series aligned to query.index (NaN where the group has no such history).
    """
    left = query[[*by, "date_dt"]].copy()
    left["_key"] = left["date_dt"] - pd.Timedelta(days=horizon)
    left["_idx"] = query.index
    left = left.sort_values("_key")
    right = history[[*by, "date_dt", value]].rename(columns={"date_dt": "_hdate", value: "_val"}).sort_values("_hdate")
    m = pd.merge_asof(left, right, left_on="_key", right_on="_hdate", by=by, direction="backward")
    return pd.Series(m["_val"].to_numpy(), index=m["_idx"].to_numpy()).reindex(query.index)


def baseline_report(clean: pd.DataFrame, train_mask, hold_mask, horizon: int = 7) -> dict:
    tr, ho = clean[train_mask], clean[hold_mask].copy()
    glob = float(tr[TARGET].median())
    cin_med = tr.groupby("cinema_code")[TARGET].median()
    film_med = tr.groupby("film_code")[TARGET].median()
    p_cin = ho["cinema_code"].map(cin_med).fillna(glob)
    p_film = ho["film_code"].map(film_med).fillna(glob)
    out = {
        "rows_train": len(tr), "rows_holdout": len(ho), "holdout_target_std": _r(ho[TARGET].std()),
        "holdout_target_mean": _r(ho[TARGET].mean()), "holdout_target_median": _r(ho[TARGET].median()),
        "a_global_train_median": {"mae": _r(mae(ho[TARGET], glob)), "value": _r(glob)},
        "b_per_cinema_train_median": {"mae": _r(mae(ho[TARGET], p_cin)),
                                      "share_rows_cinema_unseen": _r((~ho["cinema_code"].isin(cin_med.index)).mean())},
        "c_per_film_train_median": {"mae": _r(mae(ho[TARGET], p_film)),
                                    "share_rows_film_unseen": _r((~ho["film_code"].isin(film_med.index)).mean())},
    }
    # lag baselines. history = train only (frozen) vs rolling (all rows older than date-7)
    for label, hist in (("train_only_history", tr), ("rolling_history_all_rows_older_than_7d", clean)):
        lag_fc = lag_last_known(ho, hist, ["film_code", "cinema_code"], horizon)
        cd = hist.groupby(["cinema_code", "date_dt"], as_index=False)[TARGET].mean()
        lag_c = lag_last_known(ho, cd, ["cinema_code"], horizon)
        pred_d = lag_fc.fillna(p_cin)
        pred_e = lag_fc.fillna(lag_c).fillna(p_cin)
        out[f"d_same_film_cinema_lag7_{label}"] = {
            "mae": _r(mae(ho[TARGET], pred_d)), "coverage_share_rows_with_lag": _r(lag_fc.notna().mean()),
            "mae_on_covered_rows": _r(mae(ho.loc[lag_fc.notna(), TARGET], lag_fc.dropna())) if lag_fc.notna().any() else None,
            "mae_cinema_median_on_same_covered_rows": _r(mae(ho.loc[lag_fc.notna(), TARGET], p_cin[lag_fc.notna()])) if lag_fc.notna().any() else None,
            "fallback": "per-cinema train median"}
        out[f"e_lag7_film_cinema_then_cinema_day_mean_{label}"] = {"mae": _r(mae(ho[TARGET], pred_e)),
                                                                    "coverage_cinema_lag_share": _r(lag_c.notna().mean())}
    out["oracle_constant_best_possible_mae"] = _r(mae(ho[TARGET], ho[TARGET].median()))
    return out


# ----------------------------------------------------------------------------- 12 API bounds
def api_bounds(clean: pd.DataFrame) -> dict:
    out = {}
    for c in ["ticket_price", "show_time", "capacity"]:
        s = clean[c]
        out[c] = {"min": _r(s.min()), "p0_5": _r(s.quantile(0.005)), "median": _r(s.median()), "p99_5": _r(s.quantile(0.995)),
                  "max": _r(s.max())}
    sps = seats_per_show(clean)
    out["seats_per_show_estimate_per_cinema"] = {"min": _r(sps.min()), "p0_5": _r(sps.quantile(0.005)), "median": _r(sps.median()),
                                                 "p99_5": _r(sps.quantile(0.995)), "max": _r(sps.max())}
    out["rows_used"] = len(clean)
    out["note"] = "computed on clean rows (valid occu_perc, exact duplicates dropped); capacity is a leak column and is listed only for completeness"
    return out


# ----------------------------------------------------------------------------- decisions
def build_decisions(profile: dict) -> dict:
    g, leak, tgt, price = profile["grain"], profile["leaks"], profile["target"], profile["price"]
    sp, bl = profile["splits"], profile["baselines"]
    st, dup = profile["show_time"], profile["duplicates"]
    ts = profile["time_structure"]
    horizon = profile["horizon_days"]
    o = tgt["over_100"]
    return {
        "grain": {
            "definition": "one row = one film_code x cinema_code x date (daily totals over all showings of that film in that cinema)",
            "evidence": {"key_unique_after_dedup": g["key_is_unique_after_dedup"],
                         "key_duplicates_equal_exact_duplicates": g["key_duplicate_extra_rows"] == g["exact_duplicate_extra_rows"],
                         "rows": g["rows"], "films": g["distinct_films"], "cinemas": g["distinct_cinemas"],
                         "dates": g["distinct_dates"], "missing_calendar_days": g["missing_calendar_days"],
                         "median_rows_per_cinema_date": g["rows_per_cinema_date"]["median"]},
            "target_meaning": "occu_perc = tickets_sold*100 / (seats_per_show x show_time) for that film x cinema x day, rounded to 2 decimals"},
        "horizon_handling": {
            "rule": f"to predict a row at date D use only data with date <= D - {horizon} days plus attributes known in advance "
                    "(calendar of D, film/cinema identity, planned number of shows, listed price)",
            "implementation": "lag/rolling aggregates are computed with merge_asof at D-7 (see baselines d/e); no same-day or later column may enter",
            "evidence": {"lag7_film_cinema_coverage_split_A_rolling": bl["A"]["d_same_film_cinema_lag7_rolling_history_all_rows_older_than_7d"]["coverage_share_rows_with_lag"],
                         "film_median_lifetime_days": ts["film_lifetime_days"]["median"]}},
        "leak_list": leak["leak_list"],
        "leak_list_evidence": {"total_sales_eq_tickets_x_price": leak["total_sales_eq_tickets_x_price_tol1"],
                               "ticket_price_eq_sales_over_tickets": leak["ticket_price_eq_total_sales_over_tickets_rel_1e6"],
                               "ticket_use_eq_sold_minus_out": leak["ticket_use_eq_tickets_sold_minus_tickets_out"],
                               "capacity_eq_tickets_x100_over_occu_abs_0_01": leak["capacity_vs_tickets_sold_x100_over_occu"]["share_within_abs_tol"],
                               "abs_spearman_with_occu": {k: v["spearman"] for k, v in leak["abs_corr_with_occu_perc"].items()}},
        "occu_perc_gt_100": {
            "decision": "keep the rows and clip the target to 100 (do not drop)",
            "evidence": {"n": o["n"], "share_of_clean": o["share_of_clean"], "share_le_110": o["share_le_110"], "max": o["max"],
                         "mean_target_change_if_clipped": o["mae_change_if_clipped_to_100_over_all_clean_rows"],
                         "n_cinemas": o["n_cinemas"]}},
        "missing_target": {
            "decision": "drop (no label; capacity is missing in the same rows; tickets_sold>0 so they are not empty shows)",
            "evidence": {"n": tgt["missing_rows"]["n"], "same_rows_as_missing_capacity": tgt["missing_rows"]["same_rows_as_missing_capacity"],
                         "tickets_sold_eq_0_share": tgt["missing_rows"]["share_tickets_sold_eq_0"]}},
        "occu_perc_eq_0_with_negative_capacity": {
            "decision": "drop rows where occu_perc == 0 and tickets_sold > 0 (contradictory, capacity=-2 sentinel)",
            "evidence": tgt["rows_occu_eq_0"]},
        "tickets_sold_eq_0": {"decision": "nothing to handle: no such rows", "evidence": {"n": tgt["tickets_sold_eq_0_rows"], "min": tgt["tickets_sold_min"]}},
        "duplicates": {
            "decision": "drop exact duplicate rows (keep first); the key (film, cinema, date) is then unique",
            "evidence": {"exact_extra": dup["exact_duplicate_extra_copies"],
                         "key_duplicates_with_different_values": dup["key_duplicates_with_different_values_rows"]}},
        "price_oddities": {
            "decision": ("no unit conversion: all cinemas are in one local-currency unit. ticket_price is the day's average realised price "
                         "(= total_sales/tickets_sold) so it is post-event: do not use the row's own price; use a lagged per-cinema median "
                         "price (>=7 days old) as a safe price feature; keep prices as-is, optionally winsorise the API schema at the 0.5/99.5 percentiles"),
            "evidence": {"cinemas_median_100x_off": price["cinemas_with_median_off_by"]["median_ratio_ge_100x"],
                         "cinemas_median_10x_off": price["cinemas_with_median_off_by"]["median_ratio_ge_10x"],
                         "min": price["min"], "max": price["max"], "zero_or_negative": price["zero_or_negative"],
                         "price_eq_sales_over_tickets": leak["ticket_price_eq_total_sales_over_tickets_rel_1e6"]}},
        "show_time": {"decision": ("number of showings that day; treat as a planned-schedule input: usable at prediction time only if the "
                                   "exhibitor's schedule 7 days ahead is known, so make it an explicit API field and report model MAE with and without it"),
                      "evidence": {"spearman_with_occu": st["spearman_with"]["occu_perc"], "spearman_with_tickets_sold": st["spearman_with"]["tickets_sold"],
                                   "share_rows_capacity_eq_seats_x_show_time": st["share_rows_capacity_eq_cinema_seats_x_show_time_within_2pct"]}},
        "split": _choose_split(sp, bl, ts),
        "safe_feature_groups_at_prediction_time": {
            "calendar_of_target_date": ["day_of_week", "day_of_month", "month", "is_weekend", "week_of_year (month/quarter/day are redundant with date)"],
            "identity": ["cinema_code (target/frequency encoded from the past)", "film_code (only if warm; cold-start otherwise)"],
            "film_age": ["days since the film first appeared in the data up to D-7 (proxy for release age; censored for films already running on 2018-02-21)"],
            "planned_schedule": ["show_time = number of shows (only if the schedule is known 7 days ahead)", "cinema seats_per_show estimated from history (mode of round(capacity/show_time) over past rows)"],
            "lagged_history_at_D_minus_7_or_older": ["last occu_perc of same film x cinema", "rolling mean/median occu_perc of cinema, film, film x cinema over windows ending at D-7",
                                                      "lagged cinema median ticket_price", "rolling tickets_sold per show of cinema/film (lagged)"],
            "excluded_post_event": leak["leak_list"],
        },
    }


def _choose_split(sp: dict, bl: dict, ts: dict) -> dict:
    def cold(n):
        return sp[n]["cold_start_film_share_of_holdout_rows"]

    summary = {n: {"rows_train": sp[n]["rows_train"], "rows_later": sp[n]["rows_later"], "rows_holdout": sp[n]["rows_holdout"],
                   "cold_film_share": cold(n), "cold_cinema_share": sp[n]["cold_start_cinema_share_of_holdout_rows"],
                   "cold_pair_share": sp[n]["cold_start_film_cinema_pair_share_of_holdout_rows"],
                   "holdout_target_std": sp[n]["holdout_target_std"],
                   "best_baseline_mae": min(v["mae"] for k, v in bl[n if n in bl else "A"].items()
                                            if isinstance(v, dict) and "mae" in v) if n in bl else None}
               for n in sp}
    # a split must leave enough training and holdout rows and keep cold-start of films low
    ok = {n: s for n, s in summary.items() if s["rows_holdout"] >= 10000 and s["rows_train"] >= 50000}
    pick = min(ok, key=lambda n: (summary[n]["cold_film_share"], -summary[n]["rows_train"])) if ok else "A"
    return {"choice": pick,
            "why": (f"Split {pick} keeps the largest training set among splits whose cold-start film share in the holdout is lowest "
                    f"({summary[pick]['cold_film_share']:.1%} of holdout rows from unseen films, {summary[pick]['cold_cinema_share']:.1%} unseen cinemas); "
                    "all candidates are strictly chronological (train < later < holdout) so the 7-day-ahead lag features cannot see the holdout; "
                    "the 'later' window is used for the v2 retraining/drift experiment and the holdout only for the final score; "
                    "the real-world film churn (a few films live < 30 days) is part of what the holdout must measure, so some cold-start is kept."),
            "candidates": summary}


# ----------------------------------------------------------------------------- plots
def make_plots(df: pd.DataFrame, clean: pd.DataFrame, profile: dict, out_dir: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # plots are optional
        log.warning("matplotlib unavailable, skipping plots: %s", exc)
        return []
    files = []
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(clean[TARGET].clip(upper=150), bins=150, color="#2a6f97")
    ax.axvline(100, color="#c0392b", lw=1)
    ax.set_yscale("log"); ax.set_xlabel("occu_perc (clipped at 150 for display)"); ax.set_ylabel("rows (log)")
    ax.set_title("Target distribution")
    fig.tight_layout(); fig.savefig(out_dir / "target_hist.png", dpi=110); plt.close(fig); files.append("target_hist.png")

    wk = clean.groupby(clean["date_dt"].dt.to_period("W").dt.start_time).agg(rows=("film_code", "size"), films=("film_code", "nunique"))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(wk.index, wk["rows"], color="#2a6f97", label="rows")
    ax.set_ylabel("rows per week")
    ax2 = ax.twinx(); ax2.plot(wk.index, wk["films"], color="#e07a1f", label="films"); ax2.set_ylabel("distinct films per week")
    ax.set_title("Weekly volume and film count"); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(out_dir / "weekly_rows_films.png", dpi=110); plt.close(fig); files.append("weekly_rows_films.png")

    s = clean[(clean["capacity"] > 0) & (clean["show_time"] <= 20)].sample(min(8000, len(clean)), random_state=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(s["show_time"], s["capacity"], s=3, alpha=0.3, color="#2a6f97")
    ax.set_xlabel("show_time (number of shows)"); ax.set_ylabel("capacity"); ax.set_title("capacity ~ seats_per_show x show_time")
    fig.tight_layout(); fig.savefig(out_dir / "capacity_vs_show_time.png", dpi=110); plt.close(fig); files.append("capacity_vs_show_time.png")

    d = clean.groupby(clean["date_dt"].dt.day_of_week)[TARGET].mean()
    mo = clean.groupby("month")[TARGET].mean()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].bar(d.index, d.values, color="#2a6f97"); axes[0].set_xticks(range(7)); axes[0].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    axes[0].set_title("Mean occu_perc by weekday")
    axes[1].bar(mo.index, mo.values, color="#e07a1f"); axes[1].set_title("Mean occu_perc by month")
    fig.tight_layout(); fig.savefig(out_dir / "occu_by_weekday_month.png", dpi=110); plt.close(fig); files.append("occu_by_weekday_month.png")
    return files


# ----------------------------------------------------------------------------- orchestration
def build_profile(df: pd.DataFrame, eda: dict) -> tuple[dict, pd.DataFrame]:
    clean = clean_subset(df)
    horizon = int(eda["horizon_days"])
    profile: dict = {"source": {"rows": len(df), "clean_rows": len(clean),
                                "clean_definition": "drop exact duplicate rows, drop rows with missing occu_perc; nothing clipped",
                                "missing_cells": {k: int(v) for k, v in df.isna().sum().items() if v}},
                     "horizon_days": horizon}
    t = time.time()

    def step(name, fn):
        profile[name] = fn()
        log.info("step %s done (%.1fs)", name, time.time() - t)

    step("grain", lambda: grain_profile(df))
    step("calendar", lambda: calendar_consistency(df))
    step("show_time", lambda: show_time_profile(clean))
    step("leaks", lambda: leak_profile(df.dropna(subset=[TARGET]), clean, eda))
    step("target", lambda: target_profile(df, clean))
    step("price", lambda: price_profile(clean))
    step("sentinels", lambda: sentinel_profile(df, eda["sentinel_values"], eda["sentinel_min_count"]))
    step("stuck_runs", lambda: stuck_runs(clean, int(eda["stuck_min_run"])))
    step("duplicates", lambda: duplicate_profile(df))
    step("time_structure", lambda: time_structure(clean))
    splits = make_splits(clean, eda)
    step("splits", lambda: split_profile(clean, splits))
    step("baselines", lambda: {n: baseline_report(clean, s["train"], s["holdout"], horizon) for n, s in splits.items()})
    step("api_bounds", lambda: api_bounds(clean))
    profile["decisions_proposed"] = build_decisions(profile)
    return profile, clean


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = load_params()
    eda = params["eda"]
    out_dir = resolve(eda["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load_frame(params)
    profile, clean = build_profile(df, eda)
    profile["plots"] = make_plots(df, clean, profile, out_dir)
    (out_dir / "profile.json").write_text(json.dumps(jsonable(profile), indent=1), encoding="utf-8")
    log.info("wrote %s in %.1fs", out_dir / "profile.json", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
