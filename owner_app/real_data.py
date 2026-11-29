"""Helpers for the 'A real hall from the data' tab (pure functions, no Streamlit).

The history is the repo's snapshot of real 2018 rows (film x cinema x date). Forecast and backtest both go through
model_access.predict_queries, i.e. the same path as the API.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

import metrics as K
import model_access as M

MIN_CINEMA_ROWS = 50
FORECAST_DAYS = 28
MIN_BACKTEST_OFFSET_DAYS = 8       # the range must start at least 8 days after the first day of the data
MAX_BACKTEST_DAYS = 120
HOLDOUT_START = pd.Timestamp("2018-10-01")      # the project's holdout: 1 Oct - 4 Nov 2018 (22,125 shows)


def cinema_table(history: pd.DataFrame, min_rows: int = MIN_CINEMA_ROWS) -> pd.DataFrame:
    """Cinemas with at least `min_rows` rows: rows, first and last day, usual shows per film-day."""
    g = history.groupby("cinema_code")
    t = pd.DataFrame({"rows": g.size(), "first_day": g["date"].min(), "last_day": g["date"].max(),
                      "usual_shows": g["show_time"].median()})
    return t[t["rows"] >= min_rows].sort_index()


def films_for_cinema(history: pd.DataFrame, cinema: int) -> pd.DataFrame:
    """Films shown at the cinema: days on screen and last day, most recently shown first."""
    h = history[history["cinema_code"] == cinema]
    g = h.groupby("film_code")
    t = pd.DataFrame({"days": g["date"].nunique(), "last_day": g["date"].max()})
    return t.sort_values(["last_day", "days"], ascending=False)


def seats_per_show(history: pd.DataFrame, cinema: int, asof: pd.Timestamp, days: int = 56) -> float:
    """Median capacity / show_time over the cinema's last `days` days (an estimate of seats per show)."""
    h = history[(history["cinema_code"] == cinema) & (history["date"] > asof - pd.Timedelta(days=days))]
    spp = (h["capacity"] / h["show_time"]).replace([np.inf, -np.inf], np.nan).dropna()
    spp = spp[spp > 0]
    return float(spp.median()) if len(spp) else float("nan")


def usual_shows(history: pd.DataFrame, cinema: int, film, asof: pd.Timestamp, days: int = 28) -> int:
    """Median shows per day of the pair (or of the cinema when the film is None / unseen) over the last `days` days."""
    h = history[(history["cinema_code"] == cinema) & (history["date"] > asof - pd.Timedelta(days=days))]
    if film is not None:
        pair = h[h["film_code"] == film]
        if len(pair):
            h = pair
    if len(h) == 0:
        h = history[history["cinema_code"] == cinema]
    return int(min(60, max(1, round(float(h["show_time"].median()))))) if len(h) else 1


def forecast_frame(cinema: int, film, planned: pd.DataFrame) -> pd.DataFrame:
    """Model queries for a real cinema/film on the dates and planned shows given (film None = cold start)."""
    return pd.DataFrame({"cinema_code": int(cinema), "film_code": np.nan if film is None else float(film),
                         "date": pd.to_datetime(planned["date"]).to_numpy(),
                         "planned_shows": planned["planned_shows"].astype(int).to_numpy()})


def validate_range(start, end, data_first: pd.Timestamp, asof: pd.Timestamp) -> list[str]:
    """Problems with a backtest date range (empty list = fine)."""
    problems = []
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start:
        problems.append("The end date is before the start date.")
    if end > asof:
        problems.append(f"The range must end on or before {asof:%Y-%m-%d} (the last day of the data).")
    earliest = data_first + pd.Timedelta(days=MIN_BACKTEST_OFFSET_DAYS)
    if start < earliest:
        problems.append(f"The range must start on or after {earliest:%Y-%m-%d} (8 days after the data begins), "
                        "otherwise the model has no history at all.")
    if (end - start).days + 1 > MAX_BACKTEST_DAYS:
        problems.append(f"Please pick at most {MAX_BACKTEST_DAYS} days.")
    return problems


def backtest(history: pd.DataFrame, cinema: int, start, end, model_name: str) -> pd.DataFrame:
    """Predict every real (film, cinema, date) row of `cinema` in [start, end] from rows dated <= D-7 only.

    Returns the rows with columns actual, prediction, abs_err, hist_segment, planned_shows (the real show count).
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows = history[(history["cinema_code"] == cinema) & (history["date"] >= start) & (history["date"] <= end)]
    rows = rows.sort_values(["date", "film_code"]).reset_index(drop=True)
    if rows.empty:
        return rows.assign(actual=pd.Series(dtype=float), prediction=pd.Series(dtype=float),
                           abs_err=pd.Series(dtype=float), hist_segment=pd.Series(dtype=object))
    q = pd.DataFrame({"cinema_code": rows["cinema_code"].astype(int), "film_code": rows["film_code"].astype(float),
                      "date": rows["date"], "planned_shows": rows["show_time"].astype(int)})
    pred = M.predict_queries(history, q, model_name, extra_features=("pair_last_age",))
    out = rows[["film_code", "cinema_code", "date", "show_time"]].copy()
    out["actual"] = rows["occu_perc"].to_numpy(dtype=float)
    out["prediction"] = pred["prediction"].to_numpy()
    out["abs_err"] = (out["prediction"] - out["actual"]).abs()
    out["hist_segment"] = pred["hist_segment"].to_numpy()
    out["pair_last_age"] = pred["pair_last_age"].to_numpy()
    return out


def panel_frame(bt: pd.DataFrame) -> pd.DataFrame:
    """A backtest / holdout frame in the shape the metrics panel reads (actual, predicted, hist_segment, pair_last_age, ...)."""
    out = bt.rename(columns={"prediction": "predicted"}).copy()
    out["error"] = out["predicted"] - out["actual"]
    out["abs_error"] = out["error"].abs()
    out["planned_shows"] = out["show_time"]
    out["record_id"] = (out["film_code"].astype(int).astype(str) + "_" + out["cinema_code"].astype(int).astype(str) + "_"
                        + out["date"].dt.strftime("%Y-%m-%d"))
    out["evidence"] = K.evidence_strength(out).astype(str)
    return out.reset_index(drop=True)


def holdout_rows(history: pd.DataFrame, start=HOLDOUT_START) -> pd.DataFrame:
    return history[history["date"] >= pd.Timestamp(start)].sort_values(["date", "cinema_code", "film_code"]).reset_index(drop=True)


def holdout_queries(history: pd.DataFrame, start=HOLDOUT_START) -> pd.DataFrame:
    rows = holdout_rows(history, start)
    return pd.DataFrame({"cinema_code": rows["cinema_code"].astype(int), "film_code": rows["film_code"].astype(float),
                         "date": rows["date"], "planned_shows": rows["show_time"].astype(int)})


def holdout_eval(history: pd.DataFrame, model_name: str, start=HOLDOUT_START) -> pd.DataFrame:
    """Predict EVERY real (film, cinema, date) row dated >= start (default 1 Oct 2018, to the end of the data), in one
    vectorised call, each from history dated <= D-7 only. Returns the panel frame (actual, predicted, ...).
    With model v1 this reproduces the project's holdout: 22,125 shows, MAE 8.9478."""
    rows = holdout_rows(history, start)
    pred = M.predict_queries(history, holdout_queries(history, start), model_name, extra_features=("pair_last_age",))
    bt = rows[["film_code", "cinema_code", "date", "show_time"]].copy()
    bt["actual"] = rows["occu_perc"].to_numpy(dtype=float)
    bt["prediction"] = pred["prediction"].to_numpy()
    bt["abs_err"] = (bt["prediction"] - bt["actual"]).abs()
    bt["hist_segment"] = pred["hist_segment"].to_numpy()
    bt["pair_last_age"] = pred["pair_last_age"].to_numpy()
    return panel_frame(bt)


@lru_cache(maxsize=4)
def _holdout_cached(model_name: str) -> pd.DataFrame:
    return holdout_eval(M.get_snapshot()[0], model_name)


def holdout_eval_cached(model_name: str) -> pd.DataFrame:
    """holdout_eval on the app's snapshot, computed once per model per process (about 20-40 seconds the first time)."""
    return _holdout_cached(model_name).copy()


def summarize(bt: pd.DataFrame) -> dict:
    """MAE, share within 5 and 10 points, number of shows."""
    if bt.empty:
        return {"n": 0, "mae": float("nan"), "within5": float("nan"), "within10": float("nan")}
    e = bt["abs_err"].to_numpy()
    return {"n": int(len(bt)), "mae": float(e.mean()), "within5": float((e <= 5).mean()), "within10": float((e <= 10).mean())}


def daily_average(bt: pd.DataFrame) -> pd.DataFrame:
    """Per-day average (over the cinema's film rows) of actual and predicted occupancy."""
    return bt.groupby("date", as_index=False)[["actual", "prediction"]].mean()
