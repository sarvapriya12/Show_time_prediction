"""Point-in-time features: equivalence with a slow reference, perturbation of future rows, leak guard, cold start.
Synthetic data only (no real parquet)."""
import copy

import numpy as np
import pandas as pd
import pytest

from showtime.config import load_params
from showtime.features import (FEATURE_COLUMNS, SEGMENT_COLUMN, assert_no_leak, build_features,
                               build_features_reference)

PARAMS = load_params()
HORIZON = PARAMS["contract"]["horizon_days"]
DAY = pd.Timedelta(days=1)
CHECK = dict(check_dtype=False, rtol=1e-9, atol=1e-9)     # NaN == NaN in assert_frame_equal


def make_history(seed=0, n_films=6, n_cins=8, n_days=75, start="2018-05-01") -> pd.DataFrame:
    """Random cleaned-like history with gaps, cinemas that open late, NaNs, equal dates and duplicate keys."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=n_days)
    d_i, f_i, c_i = np.meshgrid(np.arange(n_days), np.arange(n_films), np.arange(n_cins), indexing="ij")
    film_start = rng.integers(0, n_days // 2, n_films)
    cin_start = rng.integers(0, n_days // 3, n_cins)
    active = (d_i >= film_start[f_i]) & (d_i >= cin_start[c_i]) & (rng.random(d_i.shape) < 0.3)
    active &= ~np.isin(d_i, rng.integers(0, n_days, 6))                     # whole calendar days with no rows
    d, f, c = d_i[active], f_i[active], c_i[active]
    n = len(d)
    show = rng.integers(1, 7, n)
    seats = 80 + 15 * c
    noisy = rng.random(n) < 0.25
    capacity = (seats + noisy * rng.integers(-9, 10, n)) * show.astype(float)
    occu = rng.uniform(5, 100, n).round(2)
    low = rng.random(n) < 0.1                                                # rows below the seats threshold
    occu[low] = rng.uniform(0, 4.9, low.sum()).round(2)
    price = rng.choice([60000.0, 65000.0, 70000.0, 80000.0, 100000.0], n)
    df = pd.DataFrame({"film_code": 100 + f, "cinema_code": 10 + c, "date": days[d], "occu_perc": occu,
                       "show_time": show, "capacity": capacity, "ticket_price": price})
    df.loc[rng.random(n) < 0.03, "occu_perc"] = np.nan
    df.loc[rng.random(n) < 0.03, "capacity"] = np.nan
    df.loc[rng.random(n) < 0.03, "ticket_price"] = np.nan
    dup = df.sample(frac=0.03, random_state=seed).copy()                    # same (film, cinema, date), other value
    dup["occu_perc"] = rng.uniform(0, 100, len(dup)).round(2)
    return pd.concat([df, dup], ignore_index=True)


def add_boundary_rows(history: pd.DataFrame, n_anchor=12, seed=1):
    """Queries dated anchor+7 (cutoff == anchor date) plus extra history rows exactly on c-6, c-7 and c+1."""
    rng = np.random.default_rng(seed)
    anchors = history.dropna(subset=["occu_perc"]).sample(n_anchor, random_state=seed)
    extra, queries = [], []
    for _, a in anchors.iterrows():
        for shift in (-6, -7, +1, 0):
            r = a.copy()
            r["date"] = a["date"] + shift * DAY
            r["occu_perc"] = float(rng.uniform(0, 100))
            extra.append(r)
        queries.append({"film_code": a["film_code"], "cinema_code": a["cinema_code"],
                        "date": a["date"] + HORIZON * DAY, "planned_shows": 3})
    return pd.concat([history, pd.DataFrame(extra)], ignore_index=True), pd.DataFrame(queries)


def make_queries(history, n=120, seed=2) -> pd.DataFrame:
    """Random queries: unseen films (and None), unseen cinemas, dates before, inside and after the history."""
    rng = np.random.default_rng(seed)
    lo, hi = history["date"].min() - 12 * DAY, history["date"].max() + 20 * DAY
    span = (hi - lo).days
    films = rng.choice(list(history["film_code"].unique()) + [990, 991], n).astype(object)
    films[rng.random(n) < 0.1] = None
    cins = rng.choice(list(history["cinema_code"].unique()) + [777], n)
    return pd.DataFrame({"film_code": films, "cinema_code": cins,
                         "date": lo + pd.to_timedelta(rng.integers(0, span, n), unit="D"),
                         "planned_shows": rng.integers(1, 9, n),
                         "record_id": [f"q{i}" for i in range(n)]})


def full_case(seed):
    hist = make_history(seed)
    hist, bq = add_boundary_rows(hist, seed=seed)
    q = pd.concat([make_queries(hist, seed=seed + 100), bq.assign(record_id="b")], ignore_index=True)
    q["record_id"] = [f"r{i}" for i in range(len(q))]
    return hist, q


# ----------------------------------------------------------------------------- (a) equivalence
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vectorised_equals_reference(seed):
    hist, q = full_case(seed)
    fast = build_features(hist, q, PARAMS)
    ref = build_features_reference(hist, q, PARAMS)
    pd.testing.assert_frame_equal(fast, ref, **CHECK)
    assert list(fast.columns) == ["record_id"] + FEATURE_COLUMNS + [SEGMENT_COLUMN]
    # the synthetic data really exercises every branch
    assert set(fast[SEGMENT_COLUMN]) == {"cold_film", "warm_film_cold_pair", "warm_pair"}
    assert fast["cin_seats_per_show"].isna().any() and fast["cin_seats_per_show"].notna().any()
    assert fast["film_trend"].notna().any() and fast["cin_price_med_28d"].notna().any()
    assert (fast["pair_ndays_7d"] > 1).any()                                # duplicate keys / several days


def test_equivalence_with_other_horizon():
    p = copy.deepcopy(PARAMS)
    p["contract"]["horizon_days"] = 3
    hist, q = full_case(5)
    pd.testing.assert_frame_equal(build_features(hist, q, p), build_features_reference(hist, q, p), **CHECK)
    assert not build_features(hist, q, p)["pair_last"].equals(build_features(hist, q, PARAMS)["pair_last"])


def test_exact_boundary_dates_by_hand():
    """History rows exactly on c, c-6, c-7 and c+1 (c = D - 7): hand-computed values."""
    D = pd.Timestamp("2018-06-20")
    c = D - 7 * DAY

    def row(offset, occ, cinema=1, film=5, price=70000.0, show=2, cap=400.0):
        return {"film_code": film, "cinema_code": cinema, "date": c + offset * DAY, "occu_perc": occ,
                "show_time": show, "capacity": cap, "ticket_price": price}

    hist = pd.DataFrame([row(0, 10.0), row(-6, 20.0), row(-7, 30.0), row(+1, 99.0), row(-13, 50.0), row(-14, 77.0),
                         row(-6, 40.0, cinema=2, price=50000.0)])
    q = pd.DataFrame({"film_code": [5], "cinema_code": [1], "date": [D], "planned_shows": [2]})
    f = build_features(hist, q, PARAMS).iloc[0]
    assert f["pair_last"] == 10.0 and f["pair_last_age"] == 0 and f["cin_day_last"] == 10.0
    assert f["pair_mean_7d"] == 15.0 and f["pair_ndays_7d"] == 2            # c and c-6, not c-7, not c+1
    assert f["film_breadth_7d"] == 2                                         # cinema 1 and cinema 2 (c-6)
    assert f["film_occ_7d"] == pytest.approx((10 + 20 + 40) / 3)
    assert f["film_trend"] == pytest.approx((10 + 20 + 40) / 3 - (30 + 50) / 2)   # previous window c-13..c-7
    assert f["film_age_days"] == (D - (c - 14 * DAY)).days and f["film_is_new"] == 0
    assert f["cin_occ_28d"] == pytest.approx((10 + 20 + 30 + 50 + 77) / 5)   # c-14 is inside c-27..c
    assert f["cin_nfilms_7d"] == 1 and f["cin_price_med_28d"] == 70000.0
    assert f["cin_dow_56d"] == pytest.approx(np.mean([10, 30, 77]))          # D is a Wednesday: c, c-7, c-14
    assert f["dow"] == D.dayofweek and f["planned_shows"] == 2
    assert f[SEGMENT_COLUMN] == "warm_pair"


def test_seats_per_show_uses_weekly_asof_table():
    """Table rebuilt every Sunday: a Monday row is not used until the next Sunday boundary has passed."""
    sunday = pd.Timestamp("2018-06-03")
    assert sunday.dayofweek == 6

    def row(date, spp):
        return {"film_code": 1, "cinema_code": 1, "date": date, "occu_perc": 50.0, "show_time": 2,
                "capacity": 2.0 * spp, "ticket_price": 1.0}

    hist = pd.DataFrame([row(sunday - 2 * DAY, 100), row(sunday, 100), row(sunday + DAY, 200),
                         row(sunday + 2 * DAY, 200), row(sunday + 3 * DAY, 200)])
    cases = [(sunday + 7 * DAY, 100.0),        # c = the first Sunday itself: its table (rows <= Sunday)
             (sunday + 13 * DAY, 100.0),       # c = Saturday: still the Sunday table, Monday-Wednesday rows not yet in
             (sunday + 14 * DAY, 200.0),       # c = next Sunday: Monday-Wednesday rows are in, 200 is the mode
             (sunday + 6 * DAY, np.nan)]       # c = Saturday before any row: no table yet
    for dq, want in cases:
        q = pd.DataFrame({"film_code": [1], "cinema_code": [1], "date": [dq], "planned_shows": [1]})
        got = build_features(hist, q, PARAMS)["cin_seats_per_show"].iloc[0]
        ref = build_features_reference(hist, q, PARAMS)["cin_seats_per_show"].iloc[0]
        for value in (got, ref):
            assert np.isnan(value) if np.isnan(want) else value == want


def test_nan_history_values_are_ignored():
    hist = make_history(3)
    hist.loc[hist.index[:60], "occu_perc"] = np.nan
    hist.loc[hist.index[60:120], "ticket_price"] = np.nan
    hist.loc[hist.index[120:180], ["capacity", "show_time"]] = [np.nan, 0]
    q = make_queries(hist, seed=7)
    pd.testing.assert_frame_equal(build_features(hist, q, PARAMS), build_features_reference(hist, q, PARAMS), **CHECK)


def test_index_alignment_and_record_id_passthrough():
    hist, q = full_case(4)
    q = q.sample(frac=1, random_state=0)
    q.index = q.index + 1000
    out = build_features(hist, q, PARAMS)
    assert out.index.equals(q.index) and out["record_id"].equals(q["record_id"])
    shuffled_back = build_features(hist, q.sort_index(), PARAMS)
    pd.testing.assert_frame_equal(out.sort_index(), shuffled_back, **CHECK)


def test_empty_inputs():
    hist, q = full_case(0)
    assert len(build_features(hist, q.iloc[0:0], PARAMS)) == 0
    out = build_features(hist.iloc[0:0], q.iloc[:5], PARAMS)
    assert (out[SEGMENT_COLUMN] == "cold_film").all() and (out["film_is_new"] == 1).all()
    assert out["pair_last"].isna().all() and (out["cin_nfilms_7d"] == 0).all() and out["dow"].notna().all()


# ----------------------------------------------------------------------------- (b) perturbation
def _perturb_future(hist, c, rng):
    """Change / remove / add history rows dated > c (this includes rows exactly on c+1)."""
    h = hist.copy()
    fut = h["date"] > c
    h.loc[fut, "occu_perc"] = rng.uniform(0, 100, fut.sum())
    h.loc[fut, "ticket_price"] = rng.uniform(1, 1e6, fut.sum())
    h.loc[fut, "capacity"] = rng.uniform(10, 5000, fut.sum())
    h = h.drop(h.index[fut & (rng.random(len(h)) < 0.4)])
    pool = h.iloc[:30]
    new = pd.DataFrame({"film_code": rng.choice(list(pool["film_code"]) + [555], 40),
                        "cinema_code": rng.choice(list(pool["cinema_code"]) + [888], 40),
                        "date": c + pd.to_timedelta(rng.integers(1, 40, 40), unit="D"),
                        "occu_perc": rng.uniform(0, 100, 40), "show_time": 2, "capacity": 300.0,
                        "ticket_price": 12345.0})
    return pd.concat([h, new], ignore_index=True)


def test_perturbing_rows_after_cutoff_leaves_features_unchanged():
    hist, q = full_case(11)
    rng = np.random.default_rng(0)
    base = build_features(hist, q, PARAMS)
    checked = 0
    for i in rng.choice(len(q), 40, replace=False):
        qi = q.iloc[[i]]
        c = pd.Timestamp(qi["date"].iloc[0]) - HORIZON * DAY
        # exactly c+1 gets a row of the very pair/cinema of the query too
        film = qi["film_code"].iloc[0]
        extra = pd.DataFrame({"film_code": [100 if pd.isna(film) else film],
                              "cinema_code": [qi["cinema_code"].iloc[0]], "date": [c + DAY], "occu_perc": [99.0],
                              "show_time": [1], "capacity": [1.0], "ticket_price": [1.0]})
        h2 = _perturb_future(pd.concat([hist, extra], ignore_index=True), c, rng)
        got = build_features(h2, qi, PARAMS)
        pd.testing.assert_frame_equal(got, base.iloc[[i]], **CHECK)
        # the oracle: dropping every row dated > c gives the same answer
        pd.testing.assert_frame_equal(build_features(hist[hist["date"] <= c], qi, PARAMS), base.iloc[[i]], **CHECK)
        checked += 1
    assert checked == 40


def test_changing_rows_at_or_before_cutoff_changes_features():
    hist, q = full_case(12)
    base = build_features(hist, q, PARAMS)
    changed = tested = 0
    for i in range(0, len(q), 3):
        qi = q.iloc[[i]]
        c = pd.Timestamp(qi["date"].iloc[0]) - HORIZON * DAY
        related = (hist["cinema_code"] == qi["cinema_code"].iloc[0]) | (hist["film_code"] == qi["film_code"].iloc[0])
        window = (hist["date"] <= c) & (hist["date"] >= c - 6 * DAY) & hist["occu_perc"].notna() & related
        if not window.any():
            continue
        h2 = hist.copy()
        h2.loc[window, "occu_perc"] = (h2.loc[window, "occu_perc"] + 17.0)
        tested += 1
        got = build_features(h2, qi, PARAMS)[FEATURE_COLUMNS].iloc[0]
        want = base[FEATURE_COLUMNS].iloc[i]
        diff = ~np.isclose(got.to_numpy(float), want.to_numpy(float), equal_nan=True, rtol=1e-9, atol=1e-9)
        changed += bool(diff.any())
        assert diff.any(), f"row {i}: changing rows inside the window changed nothing"
    assert tested >= 10 and changed == tested


def test_changing_the_row_on_the_cutoff_date_moves_pair_last():
    hist, _ = full_case(13)
    r = hist[hist["occu_perc"] > 10].iloc[200]
    D = r["date"] + HORIZON * DAY                                              # so c == the row's date
    q = pd.DataFrame({"film_code": [r["film_code"]], "cinema_code": [r["cinema_code"]], "date": [D], "planned_shows": [1]})
    on_c = (hist["film_code"] == r["film_code"]) & (hist["cinema_code"] == r["cinema_code"]) & (hist["date"] == r["date"])
    before = build_features(hist, q, PARAMS)["pair_last"].iloc[0]
    changed = hist.copy()
    changed.loc[on_c, "occu_perc"] = 1.0
    assert build_features(changed, q, PARAMS)["pair_last"].iloc[0] == 1.0 != before
    moved = hist.copy()
    moved.loc[on_c, "date"] = D - 6 * DAY                                      # c+1: invisible
    assert build_features(moved, q, PARAMS)["pair_last_age"].iloc[0] != 0


# ----------------------------------------------------------------------------- (c) leak guard
def test_assert_no_leak_passes_on_feature_columns_and_catches_injected_columns():
    hist, q = full_case(0)
    X = build_features(hist, q, PARAMS)[FEATURE_COLUMNS]
    assert_no_leak(X, PARAMS)
    leaks = PARAMS["contract"]["leak_list"] + ["occu_perc", "record_id", "target_clipped"]
    for col in leaks:
        with pytest.raises(ValueError, match="leak"):
            assert_no_leak(X.assign(**{col: 1.0}), PARAMS)
    y = pd.Series(np.arange(len(X), dtype=float), index=X.index)
    with pytest.raises(ValueError, match="identical"):
        assert_no_leak(X.assign(sneaky=y), PARAMS, y=y)
    assert_no_leak(X, PARAMS, y=y)


def test_feature_columns_are_exactly_the_contract_list():
    assert FEATURE_COLUMNS == ["dow", "planned_shows", "film_age_days", "film_is_new", "film_breadth_7d", "film_occ_7d",
                               "film_trend", "pair_last", "pair_last_age", "pair_mean_7d", "pair_ndays_7d",
                               "cin_day_last", "cin_occ_28d", "cin_dow_56d", "cin_seats_per_show",
                               "cin_price_med_28d", "cin_nfilms_7d"]
    assert not set(FEATURE_COLUMNS) & set(PARAMS["contract"]["leak_list"])


# ----------------------------------------------------------------------------- (d) API single-row == batch row
def test_single_query_equals_batch_row():
    hist, q = full_case(21)
    batch = build_features(hist, q, PARAMS)
    pick = list(range(0, len(q), 7)) + [int(i) for i in np.flatnonzero(q["film_code"].isna())[:3]]
    for i in pick:
        single = build_features(hist, q.iloc[[i]], PARAMS)
        pd.testing.assert_frame_equal(single, batch.iloc[[i]], **CHECK)


def test_single_query_with_film_none_and_plain_python_values():
    hist, _ = full_case(22)
    cin = int(hist["cinema_code"].iloc[0])
    q = pd.DataFrame([{"cinema_code": cin, "film_code": None, "date": "2018-07-10", "planned_shows": 3}])
    one = build_features(hist, q, PARAMS)
    assert one[SEGMENT_COLUMN].iloc[0] == "cold_film" and one["film_is_new"].iloc[0] == 1
    assert one["film_age_days"].isna().iloc[0] and one["film_breadth_7d"].iloc[0] == 0
    assert one["cin_occ_28d"].notna().iloc[0] and one["cin_nfilms_7d"].iloc[0] >= 0
    big = pd.concat([q, q.assign(film_code=int(hist["film_code"].iloc[0]))], ignore_index=True)
    pd.testing.assert_frame_equal(build_features(hist, big, PARAMS).iloc[[0]], one, **CHECK)


# ----------------------------------------------------------------------------- (e) cold start flags
def test_cold_start_flags():
    D = pd.Timestamp("2018-06-20")
    c = D - 7 * DAY

    def row(film, cinema, offset, occ=40.0):
        return {"film_code": film, "cinema_code": cinema, "date": c + offset * DAY, "occu_perc": occ,
                "show_time": 2, "capacity": 400.0, "ticket_price": 1.0}

    hist = pd.DataFrame([row(1, 10, -3), row(1, 11, -3), row(2, 10, +1), row(2, 10, +2), row(3, 12, 0)])
    q = pd.DataFrame({"film_code": [1, 1, 2, None, 3, 1],
                      "cinema_code": [10, 12, 10, 10, 99, 10],
                      "date": D, "planned_shows": 2})
    out = build_features(hist, q, PARAMS)
    assert list(out[SEGMENT_COLUMN]) == ["warm_pair", "warm_film_cold_pair", "cold_film", "cold_film",
                                         "warm_film_cold_pair", "warm_pair"]
    # film 2 only has rows after the cutoff: unseen as of c
    assert list(out["film_is_new"]) == [0, 0, 1, 1, 0, 0]
    assert out.loc[2, ["film_age_days", "film_occ_7d", "film_trend", "pair_last", "pair_last_age",
                       "pair_mean_7d"]].isna().all()
    assert out.loc[2, ["film_breadth_7d", "pair_ndays_7d"]].tolist() == [0, 0]
    assert out.loc[2, "cin_occ_28d"] == 40.0                                  # cinema 10 is warm
    # warm film, cold pair: film features present, pair features missing
    assert out.loc[1, "film_occ_7d"] == 40.0 and np.isnan(out.loc[1, "pair_last"]) and out.loc[1, "pair_ndays_7d"] == 0
    # unseen cinema: every cinema feature missing, counts 0
    assert out.loc[4, ["cin_day_last", "cin_occ_28d", "cin_dow_56d", "cin_seats_per_show",
                       "cin_price_med_28d"]].isna().all() and out.loc[4, "cin_nfilms_7d"] == 0
    # features never come out as 0 for a missing value
    assert out.loc[3, "film_occ_7d"] != 0 and np.isnan(out.loc[3, "film_occ_7d"])
    assert out["dow"].eq(D.dayofweek).all() and out["planned_shows"].eq(2).all()
