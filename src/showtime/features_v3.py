"""V3 point-in-time features: richer pair / cinema history (G1), film lifecycle (G2), cold-start prior (G4).

    build_features_v3(history, queries, params)            vectorised (G0 from features.build_features + the new groups)
    build_features_v3_reference(history, queries, params)  slow per-query filtering, used only in tests

Rule (same as v1): for a query dated D the cutoff is c = D - horizon_days (7); ONLY history rows dated <= c are used.
A window of k days means the dates c-k+1 .. c inclusive.

API-parity constraint: every new feature is built from one of three row sets: the cinema's rows, the film's rows or
the (film, cinema) pair's rows (a subset of both). So `snapshot.history_for_query` (cinema UNION film) gives the same
numbers as the full history. No other-film-at-other-cinema row and no global aggregate is used (T_HIT and
GLOBAL_PRIOR are constants from params, fitted on the train split only).

Definitions (rows = history rows with a known occu_perc; several rows may share a (film, cinema, date) key):
  G1  pair_last2        mean occu on the SECOND-latest distinct date of the pair (<= c), NaN if < 2 dates
      pair_last2_age    c - that date
      pair_mean_14d / pair_max_14d / pair_std_14d (ddof=0, NaN if < 2 rows) / pair_ndays_14d (row count, 0 if none)
      pair_delta        pair_last - pair_mean_14d
      cin_p90_28d       90th percentile (linear) of the cinema's row occupancies in 28 days; cin_std_28d (ddof=0);
      cin_hit_rate_28d  share of those rows with occu >= T_HIT; cin_max_7d  max over 7 days
  G2  film_occ_3d, film_max_7d (rows of ALL cinemas of the film), film_slope_14d (least-squares slope of the film's
      daily mean occupancy on the day number, >= 3 distinct dates), film_breadth_trend (distinct cinemas in the last 7
      days minus the 7 days before; NaN if the film has no row <= c), film_first7_occ (mean occu of rows dated within
      the film's first 7 days since its first appearance, and <= c)
  G4  hier_prior        shrinkage cinema(56d) -> film(14d) -> pair(14d), see `_hier_prior`
      cin_newfilm_occ_56d / cin_newfilm_n_56d  mean occu / row count over the cinema's last 56 days of rows of films
                        in their first NEWFILM_DAYS days AT this cinema (guard: first appearance at the cinema at
                        least HISTORY_GUARD days after the cinema's earliest history date)
Missing -> NaN, except the counts (pair_ndays_14d, cin_newfilm_n_56d) which are 0. All columns are float64.

Implementation: row tables sorted by (group, day); each window is two `searchsorted` calls, the rows of all windows
are expanded once (ragged) and reduced with bincount / reduceat. Every statistic is computed per window from its own
rows (no global cumulative sums), so a smaller history subset gives the same numbers up to summation order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from showtime.features import (FEATURE_COLUMNS, HISTORY_COLUMNS, SEGMENT_COLUMN, _daily, _day_numbers,
                               _distinct_in_window, _horizon, _lookup, _Table, build_features)

G1_COLUMNS = ["pair_last2", "pair_last2_age", "pair_mean_14d", "pair_max_14d", "pair_std_14d", "pair_ndays_14d",
              "pair_delta", "cin_p90_28d", "cin_std_28d", "cin_hit_rate_28d", "cin_max_7d"]
G2_COLUMNS = ["film_occ_3d", "film_max_7d", "film_slope_14d", "film_breadth_trend", "film_first7_occ"]
G4_COLUMNS = ["hier_prior", "cin_newfilm_occ_56d", "cin_newfilm_n_56d"]
FEATURE_GROUPS = {"G0": list(FEATURE_COLUMNS), "G1": G1_COLUMNS, "G2": G2_COLUMNS, "G4": G4_COLUMNS}
FEATURE_COLUMNS_V3 = FEATURE_GROUPS["G0"] + G1_COLUMNS + G2_COLUMNS + G4_COLUMNS
NEW_COLUMNS = G1_COLUMNS + G2_COLUMNS + G4_COLUMNS
COUNT_COLUMNS = ("pair_ndays_14d", "cin_newfilm_n_56d")

# Window lengths in days (feature definitions, not tunables).
W3, W7, W14, W28, W56 = 3, 7, 14, 28, 56
MARGIN = W56 + 14            # offset days kept below the earliest date so that lo = hi - width + 1 never goes negative
P90 = 0.9


# ----------------------------------------------------------------------------- shared helpers
def _constants(params: dict) -> dict:
    v = params["v3"]
    return {"T_HIT": float(v["T_HIT"]), "GLOBAL_PRIOR": float(v["GLOBAL_PRIOR"]), "K_FILM": float(v["K_FILM"]),
            "K_PAIR": float(v["K_PAIR"]), "NEWFILM_DAYS": int(v["NEWFILM_DAYS"]),
            "HISTORY_GUARD": int(v["HISTORY_GUARD"])}


def _clean_history(history: pd.DataFrame) -> pd.DataFrame:
    """Same row filter as features.build_features: known film, cinema, date and occu_perc."""
    h = history[["film_code", "cinema_code", "date", "occu_perc"]].copy()
    for col in ("film_code", "cinema_code", "occu_perc"):
        h[col] = pd.to_numeric(h[col], errors="coerce")
    return h[h["film_code"].notna() & h["cinema_code"].notna() & h["date"].notna() & h["occu_perc"].notna()]


def _hier_prior(level3, film_mean, n_f, pair_mean, n_p, k_film, k_pair):
    """level2 = (n_f*film_mean + K_FILM*level3)/(n_f+K_FILM); level1 = (n_p*pair_mean + K_PAIR*level2)/(n_p+K_PAIR)."""
    with np.errstate(invalid="ignore"):
        level2 = np.where(n_f > 0, (n_f * film_mean + k_film * level3) / (n_f + k_film), level3)
        level1 = np.where(n_p > 0, (n_p * pair_mean + k_pair * level2) / (n_p + k_pair), level2)
    return level1


class _Rows:
    """Rows sorted by key = group*stride + day (stable), carrying their values."""

    def __init__(self, group, day, stride, **values):
        key = group * stride + day
        order = np.argsort(key, kind="stable")
        self.stride, self.key, self.day = stride, key[order], day[order]
        self.values = {k: np.asarray(v, dtype=float)[order] for k, v in values.items()}


class _Windows:
    """The rows of every query window, expanded once.

    For a query with group g and last day hi the window holds the rows of group g with lo <= day <= hi, where
    lo = hi - width + 1 or lo = lo_by_group[g]. Identical (g, hi) windows are shared (`inv` maps queries to them).
    Group -1 (unknown code) matches nothing. All reductions return one value per QUERY.
    """

    def __init__(self, rows: _Rows, qgroup, qhi, width=None, lo_by_group=None):
        stride = rows.stride
        combo, self.inv = np.unique(qgroup * stride + qhi, return_inverse=True)
        g = combo // stride
        hi = combo - g * stride
        lo = hi - width + 1 if width is not None else lo_by_group[np.maximum(g, 0)]
        left = np.searchsorted(rows.key, g * stride + lo, side="left")
        right = np.searchsorted(rows.key, g * stride + hi, side="right")
        self.cnt = np.where((g >= 0) & (right > left), right - left, 0)
        self.start = np.cumsum(self.cnt) - self.cnt
        total = int(self.cnt.sum())
        self.cid = np.repeat(np.arange(len(combo)), self.cnt)
        self.pos = np.repeat(left, self.cnt) + (np.arange(total) - np.repeat(self.start, self.cnt))
        self.rows = rows

    def _vals(self, name):
        return self.rows.values[name][self.pos]

    def count(self) -> np.ndarray:
        return self.cnt[self.inv].astype(float)

    def _sum(self, v) -> np.ndarray:
        return np.bincount(self.cid, weights=v, minlength=len(self.cnt))

    def _mean_combo(self, name):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.cnt > 0, self._sum(self._vals(name)) / np.where(self.cnt > 0, self.cnt, 1), np.nan)

    def mean(self, name) -> np.ndarray:
        return self._mean_combo(name)[self.inv]

    def max(self, name) -> np.ndarray:
        out = np.full(len(self.cnt), np.nan)
        m = self.cnt > 0
        if m.any():
            out[m] = np.maximum.reduceat(self._vals(name), self.start[m])
        return out[self.inv]

    def std(self, name, min_rows=1) -> np.ndarray:
        """Population std (ddof=0), two-pass; NaN where fewer than `min_rows` rows."""
        v = self._vals(name)
        dev = v - self._mean_combo(name)[self.cid]
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.sqrt(self._sum(dev * dev) / np.where(self.cnt > 0, self.cnt, 1))
        return np.where(self.cnt >= min_rows, out, np.nan)[self.inv]

    def share_at_least(self, name, threshold) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(self.cnt > 0, self._sum((self._vals(name) >= threshold).astype(float))
                           / np.where(self.cnt > 0, self.cnt, 1), np.nan)
        return out[self.inv]

    def percentile(self, name, q) -> np.ndarray:
        """numpy 'linear' percentile (q in [0, 1]) of each window."""
        v = self._vals(name)
        v = v[np.lexsort((v, self.cid))]
        out = np.full(len(self.cnt), np.nan)
        m = self.cnt > 0
        if m.any():
            p = q * (self.cnt[m] - 1)
            lo = np.floor(p).astype(np.int64)
            hi = np.minimum(lo + 1, self.cnt[m] - 1)
            a, b = v[self.start[m] + lo], v[self.start[m] + hi]
            out[m] = a + (b - a) * (p - lo)
        return out[self.inv]

    def slope(self, xname, yname, min_rows=3) -> np.ndarray:
        """Least-squares slope of y on x (centred, two-pass); NaN where fewer than `min_rows` rows."""
        x, y = self._vals(xname), self._vals(yname)
        with np.errstate(divide="ignore", invalid="ignore"):
            n = np.where(self.cnt > 0, self.cnt, 1)
            dx = x - (self._sum(x) / n)[self.cid]
            dy = y - (self._sum(y) / n)[self.cid]
            out = self._sum(dx * dy) / self._sum(dx * dx)
        return np.where(self.cnt >= min_rows, out, np.nan)[self.inv]


# ----------------------------------------------------------------------------- the vectorised builder
def build_features_v3(history: pd.DataFrame, queries: pd.DataFrame, params: dict) -> pd.DataFrame:
    """G0 (features.build_features) + G1 + G2 + G4 for `queries`. Aligned to queries.index; record_id passed through."""
    k = _constants(params)
    horizon = _horizon(params)
    n = len(queries)
    base = build_features(history, queries, params)
    h = _clean_history(history)

    cols = {name: np.full(n, np.nan) for name in NEW_COLUMNS}
    for name in COUNT_COLUMNS:
        cols[name] = np.zeros(n)
    cols["hier_prior"] = np.full(n, k["GLOBAL_PRIOR"])

    if n and len(h):
        D_abs = _day_numbers(queries["date"])
        c_abs = D_abs - horizon
        h_day_abs = _day_numbers(h["date"])
        base_day = int(min(h_day_abs.min(), c_abs.min())) - MARGIN
        stride = int(max(h_day_abs.max(), c_abs.max())) - base_day + 2
        hd = h_day_abs - base_day
        c = c_abs - base_day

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
        seen = base["film_is_new"].to_numpy(dtype=float) == 0

        # ---- pair rows
        pair_rows = _Rows(hp, hd, stride, occ=occ)
        w14 = _Windows(pair_rows, qp, c, width=W14)
        pair_mean = w14.mean("occ")
        cols["pair_mean_14d"] = pair_mean
        cols["pair_max_14d"] = w14.max("occ")
        cols["pair_std_14d"] = w14.std("occ", min_rows=2)
        n_p = w14.count()
        cols["pair_ndays_14d"] = n_p
        cols["pair_delta"] = base["pair_last"].to_numpy(dtype=float) - pair_mean

        # ---- second-latest distinct date of the pair (daily means, like pair_last)
        gp, dp, sp, np_ = _daily(hp, hd, occ, stride)
        pair_daily = _Table(gp, dp, stride, s=sp, n=np_)
        found, idx = pair_daily.last_at_or_before(qp, c)
        prev = np.maximum(idx - 1, 0)
        found2 = found & (idx >= 1) & (pair_daily.group[prev] == qp)
        with np.errstate(divide="ignore", invalid="ignore"):
            second = pair_daily.values["s"][prev] / pair_daily.values["n"][prev]
        cols["pair_last2"] = np.where(found2, second, np.nan)
        cols["pair_last2_age"] = np.where(found2, c - pair_daily.day[prev], np.nan)

        # ---- cinema rows
        cin_rows = _Rows(hc, hd, stride, occ=occ)
        w28 = _Windows(cin_rows, qc, c, width=W28)
        cols["cin_p90_28d"] = w28.percentile("occ", P90)
        cols["cin_std_28d"] = w28.std("occ")
        cols["cin_hit_rate_28d"] = w28.share_at_least("occ", k["T_HIT"])
        cols["cin_max_7d"] = _Windows(cin_rows, qc, c, width=W7).max("occ")
        w56 = _Windows(cin_rows, qc, c, width=W56)
        level3 = np.where(w56.count() > 0, w56.mean("occ"), k["GLOBAL_PRIOR"])

        # ---- film rows (all cinemas of the film)
        film_rows = _Rows(hf, hd, stride, occ=occ)
        cols["film_occ_3d"] = _Windows(film_rows, qf, c, width=W3).mean("occ")
        cols["film_max_7d"] = _Windows(film_rows, qf, c, width=W7).max("occ")
        wf14 = _Windows(film_rows, qf, c, width=W14)
        film_mean, n_f = wf14.mean("occ"), wf14.count()

        gf, df_, sf, nf = _daily(hf, hd, occ, stride)               # daily mean per film, x = day number
        with np.errstate(divide="ignore", invalid="ignore"):
            film_daily = _Rows(gf, df_, stride, x=df_.astype(float), y=sf / nf)
        cols["film_slope_14d"] = _Windows(film_daily, qf, c, width=W14).slope("x", "y", min_rows=3)

        f_first = np.full(nF, np.iinfo(np.int64).max)
        np.minimum.at(f_first, hf, hd)
        hi_first = np.minimum(f_first[np.maximum(qf, 0)] + 6, c)     # first week of the film, cut at the cutoff
        cols["film_first7_occ"] = _Windows(film_rows, qf, hi_first, lo_by_group=f_first).mean("occ")

        # film breadth trend: distinct cinemas in the last 7 days minus the 7 days before (presence cube)
        day0 = int(hd.min())
        span = int(hd.max()) - day0 + 1
        cube = np.zeros((span, nF, nC), dtype=bool)
        cube[hd - day0, hf, hc] = True
        cum = np.zeros((span + 1, nF, nC), dtype=np.int32)
        cum[1:] = np.cumsum(cube, axis=0, dtype=np.int32)
        now = _distinct_in_window(cum, qf, c, W7, day0, by_film=True)
        before = _distinct_in_window(cum, qf, c - W7, W7, day0, by_film=True)
        cols["film_breadth_trend"] = np.where(seen, (now - before).astype(float), np.nan)

        # ---- cold-start prior (cinema -> film -> pair)
        cols["hier_prior"] = _hier_prior(level3, film_mean, n_f, pair_mean, n_p, k["K_FILM"], k["K_PAIR"])

        # ---- how new films do at this cinema: rows within their first NEWFILM_DAYS days at the cinema
        uniq_pair, inv_pair = np.unique(hp, return_inverse=True)
        pair_first = np.full(len(uniq_pair), np.iinfo(np.int64).max)
        np.minimum.at(pair_first, inv_pair, hd)
        cin_first = np.full(nC, np.iinfo(np.int64).max)
        np.minimum.at(cin_first, hc, hd)
        row_first = pair_first[inv_pair]
        newfilm = (hd - row_first < k["NEWFILM_DAYS"]) & (row_first - cin_first[hc] >= k["HISTORY_GUARD"])
        nf_rows = _Rows(hc[newfilm], hd[newfilm], stride, occ=occ[newfilm])
        wn = _Windows(nf_rows, qc, c, width=W56)
        cols["cin_newfilm_occ_56d"] = wn.mean("occ")
        cols["cin_newfilm_n_56d"] = wn.count()

    out = pd.DataFrame(index=queries.index)
    if "record_id" in base.columns:
        out["record_id"] = base["record_id"]
    for name in FEATURE_COLUMNS:
        out[name] = base[name].to_numpy(dtype=float)
    for name in NEW_COLUMNS:
        out[name] = np.asarray(cols[name], dtype=float)
    out[SEGMENT_COLUMN] = base[SEGMENT_COLUMN].to_numpy(dtype=object)
    return out


# ----------------------------------------------------------------------------- slow reference (tests only)
def build_features_v3_reference(history: pd.DataFrame, queries: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Obviously-correct per-query version of `build_features_v3`. Slow: only for tests."""
    from showtime.features import build_features_reference
    k = _constants(params)
    horizon = _horizon(params)
    base = build_features_reference(history, queries, params)
    h = _clean_history(history).copy()
    h["date"] = pd.to_datetime(h["date"]).dt.normalize()
    day = pd.Timedelta(days=1)

    def window(df, c, width):
        """Rows dated c-width+1 .. c."""
        return df[(df["date"] >= c - (width - 1) * day) & (df["date"] <= c)]

    def mean_or_nan(s):
        return float(s.mean()) if len(s) else np.nan

    records = []
    for pos, (_, q) in enumerate(queries.iterrows()):
        D = pd.Timestamp(q["date"]).normalize()
        c = D - horizon * day
        film = pd.to_numeric(pd.Series([q["film_code"]]), errors="coerce").iloc[0]
        cin = q["cinema_code"]
        hc_ = h[h["date"] <= c]
        fr = hc_[hc_["film_code"] == film] if pd.notna(film) else hc_.iloc[0:0]
        cr = hc_[hc_["cinema_code"] == cin]
        pr = fr[fr["cinema_code"] == cin]
        r = {name: np.nan for name in NEW_COLUMNS}
        r["pair_ndays_14d"] = 0.0
        r["cin_newfilm_n_56d"] = 0.0

        # G1: pair
        daily = pr.groupby("date")["occu_perc"].mean().sort_index()
        if len(daily) >= 2:
            r["pair_last2"] = float(daily.iloc[-2])
            r["pair_last2_age"] = float((c - daily.index[-2]).days)
        p14 = window(pr, c, W14)["occu_perc"].to_numpy()
        r["pair_ndays_14d"] = float(len(p14))
        if len(p14):
            r["pair_mean_14d"] = float(np.mean(p14))
            r["pair_max_14d"] = float(np.max(p14))
        if len(p14) >= 2:
            r["pair_std_14d"] = float(np.std(p14, ddof=0))
        r["pair_delta"] = base["pair_last"].iloc[pos] - r["pair_mean_14d"]
        # G1: cinema
        c28 = window(cr, c, W28)["occu_perc"].to_numpy()
        if len(c28):
            r["cin_p90_28d"] = float(np.percentile(c28, 90))
            r["cin_std_28d"] = float(np.std(c28, ddof=0))
            r["cin_hit_rate_28d"] = float(np.mean(c28 >= k["T_HIT"]))
        c7 = window(cr, c, W7)["occu_perc"].to_numpy()
        if len(c7):
            r["cin_max_7d"] = float(np.max(c7))

        # G2: film
        r["film_occ_3d"] = mean_or_nan(window(fr, c, W3)["occu_perc"])
        f7 = window(fr, c, W7)["occu_perc"]
        r["film_max_7d"] = float(f7.max()) if len(f7) else np.nan
        fdaily = window(fr, c, W14).groupby("date")["occu_perc"].mean()
        if len(fdaily) >= 3:
            x = np.array([(d - c).days for d in fdaily.index], dtype=float)
            r["film_slope_14d"] = float(np.polyfit(x, fdaily.to_numpy(), 1)[0])
        if len(fr):
            now = window(fr, c, W7)["cinema_code"].nunique()
            before = fr[(fr["date"] >= c - 13 * day) & (fr["date"] <= c - 7 * day)]["cinema_code"].nunique()
            r["film_breadth_trend"] = float(now - before)
            first = fr["date"].min()
            r["film_first7_occ"] = mean_or_nan(fr[fr["date"] <= first + 6 * day]["occu_perc"])

        # G4: hierarchical prior
        c56 = window(cr, c, W56)["occu_perc"]
        level3 = float(c56.mean()) if len(c56) else k["GLOBAL_PRIOR"]
        f14 = window(fr, c, W14)["occu_perc"]
        n_f = len(f14)
        level2 = (n_f * f14.mean() + k["K_FILM"] * level3) / (n_f + k["K_FILM"]) if n_f else level3
        n_p = len(p14)
        level1 = (n_p * np.mean(p14) + k["K_PAIR"] * level2) / (n_p + k["K_PAIR"]) if n_p else level2
        r["hier_prior"] = float(level1)

        # G4: films newly shown at this cinema
        if len(cr):
            cin_first = cr["date"].min()
            picked = []
            for f_code, grp in cr.groupby("film_code"):
                first_here = grp["date"].min()
                if (first_here - cin_first).days < k["HISTORY_GUARD"]:
                    continue
                young = grp[grp["date"] <= first_here + (k["NEWFILM_DAYS"] - 1) * day]
                picked.append(window(young, c, W56))
            if picked:
                rows = pd.concat(picked)
                r["cin_newfilm_n_56d"] = float(len(rows))
                r["cin_newfilm_occ_56d"] = mean_or_nan(rows["occu_perc"])
        records.append(r)

    out = pd.DataFrame(records, index=queries.index, columns=NEW_COLUMNS)
    full = pd.concat([base[FEATURE_COLUMNS], out, base[[SEGMENT_COLUMN]]], axis=1)
    if "record_id" in queries.columns:
        full.insert(0, "record_id", queries["record_id"])
    return full
