"""Point-in-time features: ONE function used offline (training) and online (API).

Rule (contract): for a query dated D the cutoff is c = D - horizon_days (7). ONLY history rows dated <= c are used.
Windows are in whole days, "(c-6, c]" means the 7 dates c-6 .. c inclusive.

    build_features(history, queries, params)            vectorised, used everywhere
    build_features_reference(history, queries, params)  slow per-query filtering, used only in tests

History = cleaned rows (needs film_code, cinema_code, date, occu_perc, show_time, capacity, ticket_price).
History rows with a missing film, cinema, date or occu_perc are ignored. When several history rows share
(film, cinema, date) the "latest row" values (pair_last, cin_day_last) are the mean over that date.
Queries need cinema_code, film_code (NaN / None = unknown film), date and planned_shows; a `record_id` column
is passed through. Missing -> NaN, except film_breadth_7d / pair_ndays_7d / cin_nfilms_7d which are 0.

How it stays fast: per-entity daily sums/counts are sorted by (group, day) and turned into cumulative sums;
each window is then two `searchsorted` calls on the composite key group*stride + day. Distinct counts use a
small (day x film x cinema) presence cube; the 28-day median uses one sort of the window rows; the seats
mode uses a weekly as-of table (Sunday boundaries, so it never depends on how much history is loaded).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "dow", "planned_shows", "film_age_days", "film_is_new", "film_breadth_7d", "film_occ_7d", "film_trend",
    "pair_last", "pair_last_age", "pair_mean_7d", "pair_ndays_7d", "cin_day_last", "cin_occ_28d",
    "cin_dow_56d", "cin_seats_per_show", "cin_price_med_28d", "cin_nfilms_7d",
]
SEGMENT_COLUMN = "hist_segment"
SEGMENTS = ("cold_film", "warm_film_cold_pair", "warm_pair")

HISTORY_COLUMNS = ["film_code", "cinema_code", "date", "occu_perc", "show_time", "capacity", "ticket_price"]
QUERY_COLUMNS = ["cinema_code", "film_code", "date", "planned_shows"]

# Window lengths in days (feature definitions, not tunables).
W_FILM = 7        # film_occ_7d, film_breadth_7d, pair_mean_7d, cin_nfilms_7d
W_CIN = 28        # cin_occ_28d, cin_price_med_28d
W_DOW = 56        # cin_dow_56d
SUNDAY_DAY_NUMBER = 3     # day 3 since 1970-01-01 is a Sunday: the weekly seats table is rebuilt every Sunday


# ----------------------------------------------------------------------------- small helpers
def _day_numbers(dates) -> np.ndarray:
    """Whole days since 1970-01-01 as int64 (time of day dropped)."""
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    if idx.hasnans:
        raise ValueError("date must not contain missing values")
    return idx.normalize().to_numpy().astype("datetime64[D]").astype(np.int64)


def _horizon(params: dict) -> int:
    return int(params["contract"]["horizon_days"])


def _min_occ_for_seats(params: dict) -> float:
    return float(params["contract"]["data_checks"]["unit_min_occu_for_seats"])


def seat_rows_mask(df: pd.DataFrame, min_occ: float) -> pd.Series:
    """Rows usable for the seats-per-show estimate: occu >= min_occ and a positive finite capacity / show_time."""
    spp = df["capacity"] / df["show_time"]
    return (df["occu_perc"] >= min_occ) & np.isfinite(spp) & (spp > 0) & (df["show_time"] > 0)


def seats_per_show_rows(df: pd.DataFrame) -> pd.Series:
    """round(capacity / show_time) per row (NaN where undefined)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.round(df["capacity"] / df["show_time"])


def _lookup(sorted_codes: np.ndarray, codes) -> np.ndarray:
    """Position of each code in `sorted_codes`, -1 where missing / NaN."""
    q = np.asarray(pd.to_numeric(pd.Series(codes), errors="coerce"), dtype=float)
    if len(sorted_codes) == 0:
        return np.full(len(q), -1, dtype=np.int64)
    ok = ~np.isnan(q)
    pos = np.minimum(np.searchsorted(sorted_codes, np.where(ok, q, 0.0)), len(sorted_codes) - 1)
    return np.where(ok & (sorted_codes[pos] == q), pos, -1).astype(np.int64)


def _daily(group: np.ndarray, day: np.ndarray, value: np.ndarray, stride: int):
    """Sum and row count of `value` per (group, day), sorted by (group, day)."""
    key = group * stride + day
    uk, inv = np.unique(key, return_inverse=True)
    return uk // stride, uk % stride, np.bincount(inv, weights=value), np.bincount(inv).astype(float)


class _Table:
    """Rows sorted by (group, day) with cumulative sums: window sums via two searchsorted calls."""

    def __init__(self, group, day, stride, **values):
        self.stride = stride
        key = group * stride + day
        order = np.argsort(key, kind="stable")
        self.key, self.group, self.day = key[order], group[order], day[order]
        self.values = {k: np.asarray(v, dtype=float)[order] for k, v in values.items()}
        self.cum = {k: np.concatenate([[0.0], np.cumsum(v)]) for k, v in self.values.items()}

    def window(self, qgroup, lo, hi) -> dict:
        """Sum of every value over rows with group == qgroup and lo <= day <= hi (group -1 matches nothing)."""
        left = np.searchsorted(self.key, qgroup * self.stride + lo, side="left")
        right = np.searchsorted(self.key, qgroup * self.stride + hi, side="right")
        return {k: c[right] - c[left] for k, c in self.cum.items()}

    def last_at_or_before(self, qgroup, hi):
        """(found, index of the latest row of qgroup with day <= hi)."""
        idx = np.searchsorted(self.key, qgroup * self.stride + hi, side="right") - 1
        safe = np.maximum(idx, 0)
        found = (idx >= 0) & (qgroup >= 0) & (self.group[safe] == qgroup) if len(self.key) else np.zeros(len(qgroup), bool)
        return found, safe


def _mean(total, count):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(count > 0, total / np.where(count > 0, count, 1.0), np.nan)


def _distinct_in_window(cum, q_axis_idx, c, width, day0, by_film: bool) -> np.ndarray:
    """Distinct cinemas (by_film) or films per query over days c-width+1..c, from a cumulative presence cube."""
    n = len(c)
    out = np.zeros(n, dtype=np.int64)
    valid = q_axis_idx >= 0
    if not valid.any():
        return out
    t_max = cum.shape[0] - 1
    combo, inv = np.unique(q_axis_idx[valid] * (int(c.max()) + 2) + c[valid], return_inverse=True)
    stride = int(c.max()) + 2
    a, cc = combo // stride, combo % stride
    ilo = np.clip(cc - width + 1 - day0, 0, t_max)
    ihi = np.clip(cc + 1 - day0, 0, t_max)
    res = np.zeros(len(combo), dtype=np.int64)
    for s in range(0, len(combo), 20000):
        sl = slice(s, s + 20000)
        if by_film:
            diff = cum[ihi[sl], a[sl], :] - cum[ilo[sl], a[sl], :]
        else:
            diff = cum[ihi[sl], :, a[sl]] - cum[ilo[sl], :, a[sl]]
        res[sl] = (diff > 0).sum(axis=1)
    out[valid] = res[inv]
    return out


def _window_median(group, day, values, stride, qgroup, qhi, width) -> np.ndarray:
    """Median of `values` over rows of qgroup with qhi-width+1 <= day <= qhi (NaN if none); one sort, no row loop."""
    key = group * stride + day
    order = np.argsort(key, kind="stable")
    key, values = key[order], values[order]
    combo, inv = np.unique(qgroup * stride + qhi, return_inverse=True)
    g = combo // stride
    hi = combo - g * stride
    left = np.searchsorted(key, g * stride + hi - width + 1, side="left")
    right = np.searchsorted(key, g * stride + hi, side="right")
    cnt = np.where(g >= 0, right - left, 0)
    start = np.cumsum(cnt) - cnt
    total = int(cnt.sum())
    combo_id = np.repeat(np.arange(len(combo)), cnt)
    pos = np.repeat(left, cnt) + (np.arange(total) - np.repeat(start, cnt))
    v = values[pos]
    v = v[np.lexsort((v, combo_id))]
    med = np.full(len(combo), np.nan)
    m = cnt > 0
    med[m] = (v[start[m] + (cnt[m] - 1) // 2] + v[start[m] + cnt[m] // 2]) / 2.0
    return med[inv]


def _seats_table(h_cin, h_day_abs, spp, n_cin):
    """Weekly as-of mode table: table[cin, week] = mode of spp over the cinema's rows with week_of(row) <= week.

    A row dated d belongs to week (d+3)//7, whose boundary Sunday is day 3 + 7*week; ties -> smallest value.
    Returns (table, first_week).
    """
    week = (h_day_abs + SUNDAY_DAY_NUMBER) // 7
    if len(week) == 0:
        return np.full((n_cin, 1), np.nan), 0
    w0 = int(week.min())
    n_weeks = int(week.max()) - w0 + 1
    sval, sinv = np.unique(spp, return_inverse=True)
    combo, inv = np.unique(h_cin * len(sval) + sinv, return_inverse=True)
    counts = np.zeros((len(combo), n_weeks))
    np.add.at(counts, (inv, week - w0), 1.0)
    counts = np.cumsum(counts, axis=1)
    ccin = combo // len(sval)
    cval = sval[combo % len(sval)].astype(float)
    table = np.full((n_cin, n_weeks), np.nan)
    bounds = np.flatnonzero(np.diff(ccin)) + 1
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(combo)]):
        block = counts[lo:hi]
        best = block.argmax(axis=0)           # first max = smallest value, as combos are sorted by value
        table[ccin[lo]] = np.where(block.max(axis=0) > 0, cval[lo:hi][best], np.nan)
    return table, w0


# ----------------------------------------------------------------------------- the vectorised builder
def build_features(history: pd.DataFrame, queries: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Features for `queries` from `history` rows dated <= date - horizon. Aligned to queries.index."""
    horizon = _horizon(params)
    min_occ = _min_occ_for_seats(params)
    n = len(queries)

    h = history[HISTORY_COLUMNS].copy()
    for col in ("film_code", "cinema_code", "occu_perc", "show_time", "capacity", "ticket_price"):
        h[col] = pd.to_numeric(h[col], errors="coerce")
    h = h[h["film_code"].notna() & h["cinema_code"].notna() & h["date"].notna() & h["occu_perc"].notna()]

    out = pd.DataFrame(index=queries.index)
    if "record_id" in queries.columns:
        out["record_id"] = queries["record_id"]
    D_abs = _day_numbers(queries["date"]) if n else np.zeros(0, dtype=np.int64)
    c_abs = D_abs - horizon

    cols = {name: np.full(n, np.nan) for name in FEATURE_COLUMNS}
    cols["dow"] = ((D_abs + 3) % 7).astype(float)         # 1970-01-01 was a Thursday (= 3 with Monday = 0)
    cols["planned_shows"] = pd.to_numeric(queries["planned_shows"], errors="coerce").to_numpy(dtype=float)
    cols["film_is_new"] = np.ones(n)
    for name in ("film_breadth_7d", "pair_ndays_7d", "cin_nfilms_7d"):
        cols[name] = np.zeros(n)
    segment = np.full(n, "cold_film", dtype=object)

    if n and len(h):
        h_day_abs = _day_numbers(h["date"])
        base = int(min(h_day_abs.min(), c_abs.min())) - (W_DOW + 14)
        stride = int(max(h_day_abs.max(), c_abs.max())) - base + 2
        hd = h_day_abs - base                               # offset days, all >= 0
        c = c_abs - base
        D = D_abs - base

        film_codes = np.unique(h["film_code"].to_numpy(dtype=float))
        cin_codes = np.unique(h["cinema_code"].to_numpy(dtype=float))
        nF, nC = len(film_codes), len(cin_codes)
        hf = _lookup(film_codes, h["film_code"])
        hc = _lookup(cin_codes, h["cinema_code"])
        occ = h["occu_perc"].to_numpy(dtype=float)
        qf = _lookup(film_codes, queries["film_code"])
        qc = _lookup(cin_codes, queries["cinema_code"])
        qp = np.where((qf >= 0) & (qc >= 0), qf * nC + qc, -1)
        hp = hf * nC + hc

        # ---- film
        f_first = np.full(nF, np.iinfo(np.int64).max)
        np.minimum.at(f_first, hf, hd)
        seen = (qf >= 0) & (f_first[np.maximum(qf, 0)] <= c)
        cols["film_is_new"] = (~seen).astype(float)
        cols["film_age_days"] = np.where(seen, D - f_first[np.maximum(qf, 0)], np.nan)

        gf, df_, sf, nf = _daily(hf, hd, occ, stride)
        film_t = _Table(gf, df_, stride, s=sf, n=nf)
        w = film_t.window(qf, c - (W_FILM - 1), c)
        prev = film_t.window(qf, c - (2 * W_FILM - 1), c - W_FILM)
        cols["film_occ_7d"] = _mean(w["s"], w["n"])
        cols["film_trend"] = cols["film_occ_7d"] - _mean(prev["s"], prev["n"])

        # ---- pair
        gp, dp, sp, np_ = _daily(hp, hd, occ, stride)
        pair_t = _Table(gp, dp, stride, s=sp, n=np_)
        found, idx = pair_t.last_at_or_before(qp, c)
        cols["pair_last"] = np.where(found, _mean(pair_t.values["s"][idx], pair_t.values["n"][idx]), np.nan)
        cols["pair_last_age"] = np.where(found, c - pair_t.day[idx], np.nan)
        w = pair_t.window(qp, c - (W_FILM - 1), c)
        cols["pair_mean_7d"] = _mean(w["s"], w["n"])
        cols["pair_ndays_7d"] = w["n"]

        # ---- cinema
        gc, dc, sc, nc = _daily(hc, hd, occ, stride)
        cin_t = _Table(gc, dc, stride, s=sc, n=nc)
        found, idx = cin_t.last_at_or_before(qc, c)
        cols["cin_day_last"] = np.where(found, _mean(cin_t.values["s"][idx], cin_t.values["n"][idx]), np.nan)
        w = cin_t.window(qc, c - (W_CIN - 1), c)
        cols["cin_occ_28d"] = _mean(w["s"], w["n"])

        h_dow = (h_day_abs + 3) % 7
        gd, dd, sd, nd = _daily(np.where(hc >= 0, hc * 7 + h_dow, -1), hd, occ, stride)
        dow_t = _Table(gd, dd, stride, s=sd, n=nd)
        q_dow = np.where(qc >= 0, qc * 7 + ((D_abs + 3) % 7), -1)
        w = dow_t.window(q_dow, c - (W_DOW - 1), c)
        cols["cin_dow_56d"] = _mean(w["s"], w["n"])

        price = h["ticket_price"].to_numpy(dtype=float)
        okp = np.isfinite(price)
        cols["cin_price_med_28d"] = _window_median(hc[okp], hd[okp], price[okp], stride, qc, c, W_CIN)

        # ---- distinct counts from a cumulative presence cube
        day0 = int(hd.min())
        span = int(hd.max()) - day0 + 1
        cube = np.zeros((span, nF, nC), dtype=bool)
        cube[hd - day0, hf, hc] = True
        cum = np.zeros((span + 1, nF, nC), dtype=np.int32)
        cum[1:] = np.cumsum(cube, axis=0, dtype=np.int32)
        cols["film_breadth_7d"] = _distinct_in_window(cum, qf, c, W_FILM, day0, by_film=True).astype(float)
        cols["cin_nfilms_7d"] = _distinct_in_window(cum, qc, c, W_FILM, day0, by_film=False).astype(float)

        # ---- seats per show: weekly as-of mode table
        ok = seat_rows_mask(h, min_occ).to_numpy()
        spp = seats_per_show_rows(h).to_numpy()
        table, w0 = _seats_table(hc[ok], h_day_abs[ok], spp[ok], nC)
        j = (c_abs - SUNDAY_DAY_NUMBER) // 7 - w0
        has = (qc >= 0) & (j >= 0)
        vals = table[np.maximum(qc, 0), np.clip(j, 0, table.shape[1] - 1)]
        cols["cin_seats_per_show"] = np.where(has, vals, np.nan)

        segment = np.where(~seen, "cold_film", np.where(np.isnan(cols["pair_last"]), "warm_film_cold_pair", "warm_pair"))

    for name in FEATURE_COLUMNS:
        out[name] = np.asarray(cols[name], dtype=float)
    out[SEGMENT_COLUMN] = np.asarray(segment, dtype=object)
    return out


# ----------------------------------------------------------------------------- slow reference (tests only)
def build_features_reference(history: pd.DataFrame, queries: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Obviously-correct per-query version of `build_features`. Slow: only for tests."""
    horizon = _horizon(params)
    min_occ = _min_occ_for_seats(params)
    h = history[HISTORY_COLUMNS].copy()
    for col in ("film_code", "cinema_code", "occu_perc", "show_time", "capacity", "ticket_price"):
        h[col] = pd.to_numeric(h[col], errors="coerce")
    h = h[h["film_code"].notna() & h["cinema_code"].notna() & h["date"].notna() & h["occu_perc"].notna()].copy()
    h["date"] = pd.to_datetime(h["date"]).dt.normalize()
    day = pd.Timedelta(days=1)

    def window(df, c, first_back, last_back):
        """Rows dated c-first_back .. c-last_back (inclusive)."""
        return df[(df["date"] >= c - first_back * day) & (df["date"] <= c - last_back * day)]

    def mean_or_nan(s):
        return float(s.mean()) if len(s) else np.nan

    records = []
    for _, q in queries.iterrows():
        D = pd.Timestamp(q["date"]).normalize()
        c = D - horizon * day
        film = pd.to_numeric(pd.Series([q["film_code"]]), errors="coerce").iloc[0]
        cin = q["cinema_code"]
        hc_ = h[h["date"] <= c]
        r = {name: np.nan for name in FEATURE_COLUMNS}
        r["dow"] = float(D.dayofweek)
        r["planned_shows"] = float(q["planned_shows"])
        r["film_breadth_7d"] = r["pair_ndays_7d"] = r["cin_nfilms_7d"] = 0.0
        r["film_is_new"] = 1.0

        fr = hc_[hc_["film_code"] == film] if pd.notna(film) else hc_.iloc[0:0]
        pr = fr[fr["cinema_code"] == cin]
        cr = hc_[hc_["cinema_code"] == cin]
        if len(fr):
            r["film_is_new"] = 0.0
            r["film_age_days"] = float((D - fr["date"].min()).days)
            w7 = window(fr, c, 6, 0)
            r["film_breadth_7d"] = float(w7["cinema_code"].nunique())
            r["film_occ_7d"] = mean_or_nan(w7["occu_perc"])
            r["film_trend"] = r["film_occ_7d"] - mean_or_nan(window(fr, c, 13, 7)["occu_perc"])
        if len(pr):
            last = pr["date"].max()
            r["pair_last"] = float(pr.loc[pr["date"] == last, "occu_perc"].mean())
            r["pair_last_age"] = float((c - last).days)
        p7 = window(pr, c, 6, 0)
        r["pair_mean_7d"] = mean_or_nan(p7["occu_perc"])
        r["pair_ndays_7d"] = float(len(p7))
        if len(cr):
            r["cin_day_last"] = float(cr.loc[cr["date"] == cr["date"].max(), "occu_perc"].mean())
        w28 = window(cr, c, 27, 0)
        r["cin_occ_28d"] = mean_or_nan(w28["occu_perc"])
        r["cin_price_med_28d"] = float(w28["ticket_price"].median()) if w28["ticket_price"].notna().any() else np.nan
        w56 = window(cr, c, 55, 0)
        r["cin_dow_56d"] = mean_or_nan(w56.loc[w56["date"].dt.dayofweek == D.dayofweek, "occu_perc"])
        r["cin_nfilms_7d"] = float(window(cr, c, 6, 0)["film_code"].nunique())
        # seats per show: weekly table rebuilt every Sunday; use the latest Sunday <= c
        sunday = c - ((c.dayofweek + 1) % 7) * day
        sr = cr[cr["date"] <= sunday]
        sr = sr[seat_rows_mask(sr, min_occ)]
        if len(sr):
            counts = seats_per_show_rows(sr).value_counts()
            r["cin_seats_per_show"] = float(counts[counts == counts.max()].index.min())

        if r["film_is_new"] == 1.0:
            seg = "cold_film"
        else:
            seg = "warm_pair" if len(pr) else "warm_film_cold_pair"
        r[SEGMENT_COLUMN] = seg
        records.append(r)

    out = pd.DataFrame(records, index=queries.index, columns=FEATURE_COLUMNS + [SEGMENT_COLUMN])
    if "record_id" in queries.columns:
        out.insert(0, "record_id", queries["record_id"])
    return out


# ----------------------------------------------------------------------------- leak guard
def assert_no_leak(X, params: dict, y=None) -> None:
    """Raise ValueError when X contains a leak-list column, the target, a raw id, or a copy of y."""
    c = params["contract"]
    forbidden = set(c["leak_list"]) | {c["target"], "record_id", "target_clipped", "tickets_sold"}
    cols = list(X.columns) if hasattr(X, "columns") else list(X)
    bad = [col for col in cols if col in forbidden]
    if bad:
        raise ValueError(f"leaking columns in X: {bad}")
    if y is not None and hasattr(X, "columns"):
        yv = np.asarray(y, dtype=float)
        same = [col for col in X.columns
                if pd.api.types.is_numeric_dtype(X[col]) and np.array_equal(X[col].to_numpy(dtype=float), yv, equal_nan=True)]
        if same:
            raise ValueError(f"columns identical to the target: {same}")
