"""Random cinema datasets for the 'Random dataset lab' (pure functions, deterministic per seed, no Streamlit).

`generate_random_dataset(spec)` invents cinemas, films and days from the parameters in `RandomDatasetSpec` and returns a
frame with exactly the cleaned real schema (record_id, film_code, cinema_code, total_sales, tickets_sold, tickets_out,
show_time, occu_perc, ticket_price, ticket_use, capacity, date, target_clipped). No real row is read, copied or
resampled; the only thing taken from the real data (and only when the optional "match the real occupancy distribution"
switch is ON) is the list of occupancy quantiles, used to re-shape the histogram while keeping the generated ranking.

How a dataset is made
---------------------
* Ids: cinema_code = 3000 + i, film_code = 5000 + j (the real ones stop at 566 and 1589, so they never collide; both fit int16).
* Films get a release day (some before day 0, so the window starts with films already in decline). A cinema books a film
  for one unbroken run that starts 0-7 days after release and lasts at least a week (mean about 3 half-lives). The booking
  probability is calibrated so the average number of films per cinema per day is close to the request (it cannot exceed
  the number of films). Every (film, cinema, date) therefore occurs at most once.
* Shows per day: each film-cinema pair has its own usual count (1 + Poisson(mean - 1)); on 12% of days it differs by one.
* Seats per show: one value per cinema (lognormal around the median) with a small day-to-day wobble on 15% of rows.
  capacity = seats per show x shows (a float, as in the real data). Price: one value per cinema (lognormal) with 2% noise.
* Occupancy: latent = cinema effect x film effect x pair effect (sd 0.25) x lifecycle(age) x weekend factor x lognormal noise,
  lifecycle = 0.5 ** (age / half_life). The whole thing is scaled (bisection) so the final mean, after clipping to [0, 100]
  and sell-outs, is the requested mean level; sell-outs replace a day by Uniform(85, 100). One decimal.
* Optional: rank-preserving quantile mapping onto the real occupancy marginal. The mean level and sell-out probability then
  only affect who is ranked high or low; the shape of the histogram is the real one.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date

import numpy as np
import pandas as pd

CINEMA_BASE = 3000
FILM_BASE = 5000
MAX_ROWS = 400_000
CLEAN_COLUMNS = ["record_id", "film_code", "cinema_code", "total_sales", "tickets_sold", "tickets_out", "show_time",
                 "occu_perc", "ticket_price", "ticket_use", "capacity", "date", "target_clipped"]
CLEAN_DTYPES = {"film_code": "int64", "cinema_code": "int64", "total_sales": "int64", "tickets_sold": "int64",
                "tickets_out": "int64", "show_time": "int64", "occu_perc": "float64", "ticket_price": "float64",
                "ticket_use": "int64", "capacity": "float64", "date": "datetime64[us]", "target_clipped": "bool"}
HISTORY_COLUMNS = ["film_code", "cinema_code", "date", "occu_perc", "show_time", "capacity", "ticket_price"]
HISTORY_DTYPES = {"film_code": "int16", "cinema_code": "int16", "show_time": "int16", "date": "datetime64[us]",
                  "occu_perc": "float64", "capacity": "float64", "ticket_price": "float64"}

# name -> (min, max): the control ranges of the UI. Also used to clip values filled from real statistics.
RANGES: dict[str, tuple[float, float]] = {
    "n_cinemas": (1, 300), "n_films": (1, 60), "n_days": (30, 300), "films_per_cinema_day": (0.5, 30.0),
    "shows_mean": (1.0, 60.0), "seats_median": (20.0, 1000.0), "seats_spread": (0.0, 1.5),
    "price_median": (100.0, 1_000_000.0), "price_spread": (0.0, 1.5), "mean_occupancy": (1.0, 80.0),
    "cinema_spread": (0.0, 2.0), "film_spread": (0.0, 2.0), "half_life": (3.0, 365.0), "weekend_uplift": (0.5, 3.0),
    "noise": (0.0, 1.5), "sellout_prob": (0.0, 0.5),
}
INT_FIELDS = ("n_cinemas", "n_films", "n_days")


@dataclass(frozen=True)
class RandomDatasetSpec:
    n_cinemas: int = 40
    n_films: int = 12
    n_days: int = 120
    start_date: date = date(2018, 3, 1)
    films_per_cinema_day: float = 3.0       # average films showing per cinema per day (capped by n_films)
    shows_mean: float = 3.0                 # mean shows per day per film-cinema (integer counts, >= 1)
    seats_median: float = 190.0             # median seats per show over cinemas
    seats_spread: float = 0.5               # lognormal sigma of seats between cinemas
    price_median: float = 80_000.0          # median ticket price over cinemas (local currency)
    price_spread: float = 0.3               # lognormal sigma of price between cinemas
    mean_occupancy: float = 20.0            # requested mean occupancy in percent
    cinema_spread: float = 0.5              # lognormal sigma of cinema popularity
    film_spread: float = 0.8                # lognormal sigma of film popularity
    half_life: float = 30.0                 # days for a film's audience to halve
    weekend_uplift: float = 1.3             # Saturday/Sunday multiplier
    noise: float = 0.35                     # day-to-day lognormal sigma
    sellout_prob: float = 0.02              # chance that a show-day jumps to 85-100%
    match_real: bool = False                # quantile-map occupancy onto the real marginal
    seed: int = 7


def validate_spec(spec: RandomDatasetSpec) -> list[str]:
    """Plain-language problems with a spec (empty list = fine)."""
    problems = []
    for name, (lo, hi) in RANGES.items():
        v = getattr(spec, name)
        try:
            ok = lo <= float(v) <= hi and np.isfinite(float(v))
        except (TypeError, ValueError):
            ok = False
        if not ok:
            problems.append(f"{name.replace('_', ' ')} must be between {lo:g} and {hi:g} (got {v!r}).")
    for name in INT_FIELDS:
        v = getattr(spec, name)
        if not (isinstance(v, (int, np.integer)) or (isinstance(v, float) and float(v).is_integer())):
            problems.append(f"{name.replace('_', ' ')} must be a whole number (got {v!r}).")
    if not isinstance(spec.seed, (int, np.integer)) or not 0 <= int(spec.seed) < 2 ** 32:
        problems.append("seed must be a whole number from 0 to 4294967295.")
    try:
        pd.Timestamp(spec.start_date)
    except Exception:
        problems.append("start date is not a valid date.")
    if not problems:
        est = int(spec.n_cinemas) * int(spec.n_days) * min(float(spec.films_per_cinema_day), int(spec.n_films))
        if est > MAX_ROWS:
            problems.append(f"That would make about {est:,.0f} rows; the lab limit is {MAX_ROWS:,}. Use fewer cinemas, days or films per day.")
    return problems


def spec_from_dict(d: dict) -> RandomDatasetSpec:
    names = {f.name for f in fields(RandomDatasetSpec)}
    return RandomDatasetSpec(**{k: v for k, v in d.items() if k in names})


# ------------------------------------------------------------------------------------------------ real statistics
def real_statistics(history: pd.DataFrame) -> dict:
    """Quantities estimated from the real snapshot (used to fill the controls). `history` = snapshot frame.

    Keys: n_cinemas, n_films, films_per_cinema_day (mean distinct films per cinema-day), shows_mean (MEDIAN shows per
    film-cinema-day), seats_median (median over cinemas of their median seats per show), seats_spread (sd of log seats
    between cinemas), price_median / price_spread (same for price), mean_occupancy, cinema_spread / film_spread (sd of log of
    cinema / film mean occupancy), half_life (median over film-cinema pairs of the slope of log occupancy against time), weekend_uplift (Sat-Sun mean / Mon-Fri mean), noise (sd of log occupancy around the pair's median),
    sellout_prob (share of rows >= 85%).
    """
    h = history
    occ = h["occu_perc"].astype(float)
    spp = (h["capacity"] / h["show_time"]).where(lambda s: np.isfinite(s) & (s > 0))
    per_cin = pd.DataFrame({"cinema": h["cinema_code"], "spp": spp, "price": h["ticket_price"], "occ": occ})
    g = per_cin.groupby("cinema")
    cin_spp, cin_price, cin_occ = g["spp"].median().dropna(), g["price"].median().dropna(), g["occ"].mean()
    films_per_day = h.groupby(["cinema_code", "date"])["film_code"].nunique()
    film_occ = h.assign(occ=occ).groupby("film_code")["occ"].agg(["mean", "size"])
    film_occ = film_occ[film_occ["size"] >= 50]["mean"].clip(lower=0.1)
    dow = pd.to_datetime(h["date"]).dt.dayofweek
    wk = occ[dow >= 5].mean() / max(occ[dow < 5].mean(), 1e-9)

    # half-life: median over film-cinema pairs (>= 14 rows) of the slope of log occupancy against time
    lo = np.log(occ.clip(lower=0.5))
    day = (pd.to_datetime(h["date"]) - pd.to_datetime(h["date"]).min()).dt.days.astype(float)
    tmp = pd.DataFrame({"f": h["film_code"], "c": h["cinema_code"], "lo": lo, "t": day})
    tmp = tmp[tmp.groupby(["f", "c"])["lo"].transform("size") >= 14]
    half = float("nan")
    if len(tmp):
        tmp = tmp.assign(tc=tmp["t"] - tmp.groupby(["f", "c"])["t"].transform("mean"), lc=tmp["lo"] - tmp.groupby(["f", "c"])["lo"].transform("mean"))
        tmp = tmp.assign(tt=tmp["tc"] ** 2, tl=tmp["tc"] * tmp["lc"])
        agg = tmp.groupby(["f", "c"])[["tt", "tl"]].sum()
        slope = float((agg["tl"] / agg["tt"].where(agg["tt"] > 0)).median())
        half = float(np.log(2) / -slope) if slope < 0 else RANGES["half_life"][1]
    pair = h.assign(lo=np.log(occ.clip(lower=0.5))).groupby(["film_code", "cinema_code"])["lo"]
    cnt, med = pair.transform("size"), pair.transform("median")
    resid = (np.log(occ.clip(lower=0.5)) - med)[cnt >= 10]
    return {"n_cinemas": int(h["cinema_code"].nunique()), "n_films": int(h["film_code"].nunique()),
            "n_days": int(pd.to_datetime(h["date"]).nunique()),
            "films_per_cinema_day": float(films_per_day.mean()), "shows_mean": float(h["show_time"].median()),
            "shows_mean_arith": float(h["show_time"].mean()),
            "seats_median": float(cin_spp.median()), "seats_spread": float(np.log(cin_spp).std()),
            "price_median": float(cin_price.median()), "price_spread": float(np.log(cin_price.clip(lower=1)).std()),
            "mean_occupancy": float(occ.mean()),
            "cinema_spread": float(np.log(cin_occ.clip(lower=0.1)).std()), "film_spread": float(np.log(film_occ).std()),
            "half_life": half, "weekend_uplift": float(wk), "noise": float(resid.std()) if len(resid) else float("nan"),
            "sellout_prob": float((occ >= 85).mean())}


def fill_values_from_real(stats: dict) -> dict:
    """Control values (inside RANGES) for the spec fields, from `real_statistics`. Fields that cannot be estimated are left out.

    The size parameters n_cinemas / n_films / n_days are NOT filled (the real data's 246 cinemas x 257 days would be a huge
    random dataset); the dataset keeps the real data's per-hall behaviour at a size you choose.
    """
    out = {}
    for name in ("films_per_cinema_day", "shows_mean", "seats_median", "seats_spread", "price_median", "price_spread",
                 "mean_occupancy", "cinema_spread", "film_spread", "half_life", "weekend_uplift", "noise", "sellout_prob"):
        v = stats.get(name)
        if v is None or not np.isfinite(v):
            continue
        lo, hi = RANGES[name]
        out[name] = float(np.clip(v, lo, hi))
    if "shows_mean" in out:
        out["shows_mean"] = float(np.clip(round(out["shows_mean"]), *RANGES["shows_mean"]))
    for k in ("seats_median", "price_median"):
        if k in out:
            out[k] = float(round(out[k]))
    return out


def real_quantile_reference(history_occ, n: int = 4001) -> np.ndarray:
    """Quantiles (n points from 0 to 1) of the real occupancy: all that the optional quantile mapping takes from the real data."""
    return np.quantile(np.asarray(history_occ, dtype=float), np.linspace(0.0, 1.0, n))


def quantile_map(values: np.ndarray, reference_quantiles: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rank-preserving map of `values` onto the distribution described by `reference_quantiles` (ties broken at random)."""
    n = len(values)
    order = np.lexsort((rng.random(n), values))
    ranks = np.empty(n)
    ranks[order] = np.arange(n)
    u = (ranks + 0.5) / n
    grid = np.linspace(0.0, 1.0, len(reference_quantiles))
    return np.interp(u, grid, reference_quantiles)


# ------------------------------------------------------------------------------------------------ the generator
def _runs(rng, spec: RandomDatasetSpec):
    """Pairs (cinema index, film index, first day, last day + 1) of the booked film runs, and each film's release day."""
    C, F, D = int(spec.n_cinemas), int(spec.n_films), int(spec.n_days)
    run_mean = max(14.0, 3.0 * spec.half_life)
    release = np.floor(rng.uniform(-0.7 * run_mean, D - 1, F)).astype(np.int64)
    lag = rng.integers(0, 8, (C, F))
    length = 7 + np.ceil(rng.exponential(run_mean - 7.0, (C, F))).astype(np.int64)
    first = release[None, :] + lag
    last = first + length
    overlap = np.clip(np.minimum(last, D) - np.maximum(first, 0), 0, None)
    per_day = overlap.sum() / (C * D)                           # films per cinema-day if every cinema booked every film
    p = 1.0 if per_day <= 0 else min(1.0, float(spec.films_per_cinema_day) / per_day)
    booked = (rng.random((C, F)) < p) & (overlap > 0)
    if not booked.any():                                         # never return an empty dataset
        c, f = np.unravel_index(np.argmax(overlap), overlap.shape)
        booked[c, f] = True
    ci, fi = np.nonzero(booked)
    return ci, fi, np.maximum(first[ci, fi], 0), np.minimum(last[ci, fi], D), release


def _scale_to_mean(latent, sell_mask, sell_vals, target):
    """Scale s so that mean(where(sell, sell_vals, clip(s * latent, 0, 100))) = target (bisection; clamped when unreachable)."""
    def mean_at(s):
        return float(np.where(sell_mask, sell_vals, np.clip(s * latent, 0.0, 100.0)).mean())
    lo, hi = 1e-9, 1e9
    if mean_at(hi) <= target:
        return hi
    if mean_at(lo) >= target:
        return lo
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if mean_at(mid) < target else (lo, mid)
    return float(np.sqrt(lo * hi))


def generate_random_dataset(spec: RandomDatasetSpec, real_occ_quantiles: np.ndarray | None = None) -> pd.DataFrame:
    """The random dataset for `spec` (cleaned real schema). Same spec -> identical frame. Raises ValueError for bad specs.

    `real_occ_quantiles` (from `real_quantile_reference`) is needed only when spec.match_real is True; when it is None the
    snapshot of the repo is read (occu_perc quantiles only).
    """
    problems = validate_spec(spec)
    if problems:
        raise ValueError(" ".join(problems))
    rng = np.random.default_rng(int(spec.seed))
    C, F, D = int(spec.n_cinemas), int(spec.n_films), int(spec.n_days)
    seats = np.clip(np.round(spec.seats_median * np.exp(spec.seats_spread * rng.standard_normal(C))), 10, 1200)
    price = spec.price_median * np.exp(spec.price_spread * rng.standard_normal(C))
    cin_eff = np.exp(spec.cinema_spread * rng.standard_normal(C))
    film_eff = np.exp(spec.film_spread * rng.standard_normal(F))
    pair_eff_mat = np.exp(0.25 * rng.standard_normal((C, F)))
    shows_pair = 1 + rng.poisson(max(float(spec.shows_mean) - 1.0, 0.0), (C, F))

    ci, fi, d0, d1, release = _runs(rng, spec)
    n_days_pair = d1 - d0
    pair_of_row = np.repeat(np.arange(len(ci)), n_days_pair)
    start_of_row = np.repeat(np.cumsum(n_days_pair) - n_days_pair, n_days_pair)
    day = d0[pair_of_row] + (np.arange(len(pair_of_row)) - start_of_row)
    c, f = ci[pair_of_row], fi[pair_of_row]
    n = len(day)

    dates = pd.Timestamp(spec.start_date).normalize() + pd.to_timedelta(day, unit="D")
    weekend = np.asarray(dates.dayofweek >= 5)
    age = (day - release[f]).astype(float)
    life = 0.5 ** (age / float(spec.half_life))
    noise = np.exp(spec.noise * rng.standard_normal(n) - 0.5 * spec.noise ** 2)
    latent = cin_eff[c] * film_eff[f] * pair_eff_mat[c, f] * life * np.where(weekend, spec.weekend_uplift, 1.0) * noise
    sell_mask = rng.random(n) < spec.sellout_prob
    sell_vals = rng.uniform(85.0, 100.0, n)
    if spec.match_real:
        ref = real_occ_quantiles
        if ref is None:
            import model_access as M                                          # lazy: the generator itself stays pure
            ref = real_quantile_reference(M.get_snapshot()[0]["occu_perc"].to_numpy())
        # rank by the latent level, with sell-out days placed above every normal day (they are the 85-100% days)
        key = np.where(sell_mask, 1e6 + sell_vals, latent)
        occ = np.round(quantile_map(key, np.asarray(ref, dtype=float), rng), 1)
    else:
        s = _scale_to_mean(latent, sell_mask, sell_vals, float(spec.mean_occupancy))
        occ = np.round(np.where(sell_mask, sell_vals, np.clip(s * latent, 0.0, 100.0)), 1)

    show_time = np.clip(shows_pair[c, f] + np.where(rng.random(n) < 0.12, rng.choice([-1, 1], n), 0), 1, 60).astype(np.int64)
    seats_row = np.where(rng.random(n) < 0.15, seats[c] * (1.0 + 0.03 * rng.standard_normal(n)), seats[c])
    capacity = seats_row * show_time
    ticket_price = np.round(price[c] * (1.0 + 0.02 * rng.standard_normal(n)), 2)
    tickets_sold = np.round(occ * capacity / 100.0).astype(np.int64)
    out_raw = np.where(rng.random(n) < 0.05, rng.poisson(3, n), 0)
    tickets_out = np.minimum(out_raw, tickets_sold).astype(np.int64)
    film_code, cinema_code = FILM_BASE + f, CINEMA_BASE + c
    rid = [f"{a}_{b}_{t}" for a, b, t in zip(film_code.tolist(), cinema_code.tolist(), dates.strftime("%Y-%m-%d").tolist())]
    df = pd.DataFrame({
        "record_id": rid, "film_code": film_code.astype("int64"), "cinema_code": cinema_code.astype("int64"),
        "total_sales": np.round(tickets_sold * ticket_price).astype(np.int64), "tickets_sold": tickets_sold,
        "tickets_out": tickets_out, "show_time": show_time, "occu_perc": occ.astype("float64"),
        "ticket_price": ticket_price, "ticket_use": (tickets_sold - tickets_out).astype(np.int64),
        "capacity": capacity.astype("float64"), "date": pd.DatetimeIndex(dates).astype("datetime64[us]"),
        "target_clipped": np.zeros(n, dtype=bool)})
    df = df.sort_values(["date", "cinema_code", "film_code"], kind="stable").reset_index(drop=True)
    return df[CLEAN_COLUMNS]


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """UTF-8 CSV of a frame, dates as YYYY-MM-DD."""
    out = df.copy()
    for col in out.columns:
        if str(out[col].dtype).startswith("datetime64"):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    return out.to_csv(index=False).encode("utf-8")


def summarize_dataset(df: pd.DataFrame) -> dict:
    return {"rows": int(len(df)), "cinemas": int(df["cinema_code"].nunique()), "films": int(df["film_code"].nunique()),
            "days": int(df["date"].nunique()), "mean_occupancy": float(df["occu_perc"].mean()),
            "median_occupancy": float(df["occu_perc"].median()), "sellout_share": float((df["occu_perc"] >= 85).mean()),
            "first_date": df["date"].min(), "last_date": df["date"].max()}


# ------------------------------------------------------------------------------------------------ run the model
def history_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The columns the model's feature builder reads, in the snapshot's dtypes (int16 ids)."""
    h = df[HISTORY_COLUMNS].copy()
    for col, dt in HISTORY_DTYPES.items():
        h[col] = h[col].astype(dt)
    return h


def eligible_mask(df: pd.DataFrame, warmup_days: int = 14) -> np.ndarray:
    """Rows dated at least `warmup_days` after the first date of the dataset."""
    first = pd.Timestamp(df["date"].min())
    return (pd.to_datetime(df["date"]) >= first + pd.Timedelta(days=int(warmup_days))).to_numpy()


def run_model_on_random(df: pd.DataFrame, model_name: str, warmup_days: int = 14, max_rows: int = 30_000, seed: int = 0,
                        sure_max: float = 5.0, unsure_max: float = 10.0) -> pd.DataFrame:
    """Predict the generated rows from the generated rows only (never mixed with real rows).

    Queries: every generated row dated >= first date + warmup_days (planned_shows = its show_time), at most `max_rows` of
    them (a random sample, by `seed`, when there are more). One vectorised call of model_access.predict_queries, i.e. the
    API's maths: build_features on history dated <= D-7 only, assert_no_leak, model.predict, clip to [0, 100].
    Returns record_id, date, cinema_code, film_code, planned_shows, actual, predicted, error (predicted - actual),
    abs_error, hist_segment, pair_last_age, evidence, category. `.attrs` holds n_eligible, n_evaluated and capped.
    """
    import metrics as K
    import model_access as M
    elig = df[eligible_mask(df, warmup_days)]
    if len(elig) == 0:
        raise ValueError(f"no rows are dated {warmup_days} days or more after the first date; use more days or a shorter warm-up")
    n_elig = len(elig)
    if n_elig > max_rows:
        elig = elig.sample(n=int(max_rows), random_state=int(seed)).sort_values(["date", "cinema_code", "film_code"])
    history = history_frame(df)
    q = pd.DataFrame({"cinema_code": elig["cinema_code"].astype("int64").to_numpy(), "film_code": elig["film_code"].astype(float).to_numpy(),
                      "date": elig["date"].to_numpy(), "planned_shows": elig["show_time"].astype("int64").to_numpy()})
    pred = M.predict_queries(history, q, model_name, extra_features=("pair_last_age",))
    res = pd.DataFrame({
        "record_id": elig["record_id"].to_numpy(), "date": elig["date"].to_numpy(), "cinema_code": q["cinema_code"].to_numpy(),
        "film_code": elig["film_code"].to_numpy(), "planned_shows": q["planned_shows"].to_numpy(),
        "actual": elig["occu_perc"].to_numpy(dtype=float), "predicted": pred["prediction"].to_numpy()})
    res["error"] = res["predicted"] - res["actual"]
    res["abs_error"] = res["error"].abs()
    res["hist_segment"] = pred["hist_segment"].to_numpy()
    res["pair_last_age"] = pred["pair_last_age"].to_numpy()
    res["evidence"] = K.evidence_strength(res).astype(str).to_numpy()
    res["category"] = K.certainty_categories(res["actual"].to_numpy(), res["predicted"].to_numpy(), sure_max, unsure_max).astype(str).to_numpy()
    res.attrs.update(n_eligible=int(n_elig), n_evaluated=int(len(res)), capped=bool(n_elig > max_rows), model=model_name)
    return res
