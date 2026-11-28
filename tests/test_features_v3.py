"""V3 features (G1 richer lags, G2 film lifecycle, G4 cold-start prior): equivalence with a slow reference, point-in-time
perturbation, prefilter (API) parity, hand-computed values, single-row == batch, leak guard. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from showtime.config import load_params
from showtime.features import FEATURE_COLUMNS, SEGMENT_COLUMN, build_features
from showtime.features_v3 import (COUNT_COLUMNS, FEATURE_COLUMNS_V3, FEATURE_GROUPS, G1_COLUMNS, G2_COLUMNS,
                                  G4_COLUMNS, NEW_COLUMNS, build_features_v3, build_features_v3_reference)
from showtime.snapshot import history_for_query
from tests.test_features import CHECK, DAY, HORIZON, PARAMS, _perturb_future, make_history, make_queries

V3 = PARAMS["v3"]
BOUNDARY_SHIFTS = (0, -2, -3, -6, -7, -13, -14, -27, -28, -55, -56, +1)   # edges of every window, relative to c


def add_window_edge_rows(history, n_anchor=14, seed=1):
    """For random anchor rows: queries dated anchor+7 (so c == anchor date) and history rows exactly on every window
    edge (c, c-2, c-3, c-6, c-7, c-13, c-14, c-27, c-28, c-55, c-56, c+1) for the anchor's pair, for another film at the
    anchor's cinema and for the anchor's film at another cinema."""
    rng = np.random.default_rng(seed)
    anchors = history.dropna(subset=["occu_perc"]).sample(n_anchor, random_state=seed)
    films, cins = sorted(history["film_code"].unique()), sorted(history["cinema_code"].unique())
    extra, queries = [], []
    for _, a in anchors.iterrows():
        other_film = [f for f in films if f != a["film_code"]][int(rng.integers(0, len(films) - 1))]
        other_cin = [x for x in cins if x != a["cinema_code"]][int(rng.integers(0, len(cins) - 1))]
        for shift in BOUNDARY_SHIFTS:
            for film, cin in ((a["film_code"], a["cinema_code"]), (other_film, a["cinema_code"]),
                              (a["film_code"], other_cin)):
                r = a.copy()
                r["film_code"], r["cinema_code"] = film, cin
                r["date"] = a["date"] + shift * DAY
                r["occu_perc"] = float(rng.uniform(0, 100))
                extra.append(r)
        queries.append({"film_code": a["film_code"], "cinema_code": a["cinema_code"],
                        "date": a["date"] + HORIZON * DAY, "planned_shows": 3})
    return pd.concat([history, pd.DataFrame(extra)], ignore_index=True), pd.DataFrame(queries)


def case(seed, n_days=75):
    hist = make_history(seed, n_days=n_days)
    hist, bq = add_window_edge_rows(hist, seed=seed)
    q = pd.concat([make_queries(hist, n=130, seed=seed + 100), bq], ignore_index=True)
    q["record_id"] = [f"r{i}" for i in range(len(q))]
    return hist, q


# ----------------------------------------------------------------------------- (a) equivalence
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vectorised_equals_reference(seed):
    hist, q = case(seed)
    fast = build_features_v3(hist, q, PARAMS)
    ref = build_features_v3_reference(hist, q, PARAMS)
    pd.testing.assert_frame_equal(fast, ref, **CHECK)
    assert list(fast.columns) == ["record_id"] + FEATURE_COLUMNS_V3 + [SEGMENT_COLUMN]
    assert (fast[FEATURE_COLUMNS_V3].dtypes == np.float64).all()
    # the synthetic data really exercises every branch of every new feature
    for col in NEW_COLUMNS:
        assert fast[col].notna().sum() > 5, col
    for col in set(NEW_COLUMNS) - set(COUNT_COLUMNS) - {"hier_prior"}:
        assert fast[col].isna().any(), col
    assert (fast["pair_ndays_14d"] > 1).any() and (fast["cin_newfilm_n_56d"] > 0).any()
    assert fast["pair_std_14d"].notna().any() and fast["pair_last2"].notna().any()
    assert fast["film_slope_14d"].notna().any() and fast["film_breadth_trend"].ne(0).any()
    assert fast["pair_last2_age"].dropna().gt(0).all()


def test_equivalence_on_a_long_history_where_the_history_guard_matters():
    hist, q = case(7, n_days=140)
    fast = build_features_v3(hist, q, PARAMS)
    pd.testing.assert_frame_equal(fast, build_features_v3_reference(hist, q, PARAMS), **CHECK)
    assert (fast["cin_newfilm_n_56d"] > 0).sum() > 20 and (fast["cin_newfilm_n_56d"] == 0).sum() > 20


def test_equivalence_with_other_constants_and_horizon():
    p = load_params()
    p["contract"]["horizon_days"] = 3
    p["v3"].update({"K_FILM": 5, "K_PAIR": 1, "NEWFILM_DAYS": 4, "HISTORY_GUARD": 10, "T_HIT": 30.0,
                    "GLOBAL_PRIOR": 12.5})
    hist, q = case(5)
    pd.testing.assert_frame_equal(build_features_v3(hist, q, p), build_features_v3_reference(hist, q, p), **CHECK)
    assert not build_features_v3(hist, q, p)["hier_prior"].equals(build_features_v3(hist, q, PARAMS)["hier_prior"])


def test_nan_occupancy_and_duplicate_keys_are_handled():
    hist = make_history(3)
    hist.loc[hist.index[:80], "occu_perc"] = np.nan
    q = make_queries(hist, seed=9)
    pd.testing.assert_frame_equal(build_features_v3(hist, q, PARAMS), build_features_v3_reference(hist, q, PARAMS),
                                  **CHECK)


def test_g0_columns_are_exactly_build_features():
    hist, q = case(4)
    v3 = build_features_v3(hist, q, PARAMS)
    old = build_features(hist, q, PARAMS)
    pd.testing.assert_frame_equal(v3[["record_id"] + FEATURE_COLUMNS + [SEGMENT_COLUMN]], old, check_dtype=False,
                                  rtol=0, atol=0)


def test_index_alignment_and_empty_inputs():
    hist, q = case(4)
    q = q.sample(frac=1, random_state=0)
    q.index = q.index + 1000
    out = build_features_v3(hist, q, PARAMS)
    assert out.index.equals(q.index) and out["record_id"].equals(q["record_id"])
    pd.testing.assert_frame_equal(out.sort_index(), build_features_v3(hist, q.sort_index(), PARAMS), **CHECK)
    assert len(build_features_v3(hist, q.iloc[0:0], PARAMS)) == 0
    empty = build_features_v3(hist.iloc[0:0], q.iloc[:5], PARAMS)
    assert empty["hier_prior"].eq(V3["GLOBAL_PRIOR"]).all() and empty[list(COUNT_COLUMNS)].eq(0).all().all()
    assert empty[[c for c in NEW_COLUMNS if c not in COUNT_COLUMNS + ("hier_prior",)]].isna().all().all()


# ----------------------------------------------------------------------------- (b) perturbation
def test_perturbing_rows_after_cutoff_leaves_new_features_unchanged():
    hist, q = case(11)
    rng = np.random.default_rng(0)
    base = build_features_v3(hist, q, PARAMS)
    for i in rng.choice(len(q), 45, replace=False):
        qi = q.iloc[[i]]
        c = pd.Timestamp(qi["date"].iloc[0]) - HORIZON * DAY
        film = qi["film_code"].iloc[0]
        extra = pd.DataFrame({"film_code": [100 if pd.isna(film) else film],       # a row exactly on c+1, same pair
                              "cinema_code": [qi["cinema_code"].iloc[0]], "date": [c + DAY], "occu_perc": [99.0],
                              "show_time": [1], "capacity": [1.0], "ticket_price": [1.0]})
        h2 = _perturb_future(pd.concat([hist, extra], ignore_index=True), c, rng)   # change / remove / add rows > c
        pd.testing.assert_frame_equal(build_features_v3(h2, qi, PARAMS), base.iloc[[i]], **CHECK)
        # the oracle: dropping every row dated > c gives the same answer
        pd.testing.assert_frame_equal(build_features_v3(hist[hist["date"] <= c], qi, PARAMS), base.iloc[[i]], **CHECK)


def test_new_cinema_or_pair_first_seen_after_cutoff_changes_nothing():
    """A row after c that would make a film 'start' earlier / a cinema's earliest date earlier cannot move anything."""
    hist, q = case(12)
    base = build_features_v3(hist, q, PARAMS)
    for i in range(0, len(q), 9):
        qi = q.iloc[[i]]
        c = pd.Timestamp(qi["date"].iloc[0]) - HORIZON * DAY
        cin, film = qi["cinema_code"].iloc[0], qi["film_code"].iloc[0]
        add = pd.DataFrame({"film_code": [100 if pd.isna(film) else film, 555], "cinema_code": [cin, cin],
                            "date": [c + 3 * DAY, c + DAY], "occu_perc": [5.0, 95.0], "show_time": 1,
                            "capacity": 1.0, "ticket_price": 1.0})
        pd.testing.assert_frame_equal(build_features_v3(pd.concat([hist, add], ignore_index=True), qi, PARAMS),
                                      base.iloc[[i]], **CHECK)


def test_every_new_feature_reacts_to_rows_at_or_before_the_cutoff():
    """Sensitivity: replacing the occupancy of related rows dated <= c changes each occupancy-based feature somewhere."""
    hist, q = case(13)
    base = build_features_v3(hist, q, PARAMS)
    rng = np.random.default_rng(1)
    h2 = hist.copy()
    h2["occu_perc"] = rng.uniform(0, 100, len(h2))
    new = build_features_v3(h2, q, PARAMS)
    skip = {"pair_last2_age", "film_breadth_trend", "pair_ndays_14d", "cin_newfilm_n_56d"}   # not occupancy-based
    for col in set(NEW_COLUMNS) - skip:
        both = base[col].notna() & new[col].notna()
        assert both.any() and (~np.isclose(base.loc[both, col], new.loc[both, col], atol=1e-6)).any(), col


# ----------------------------------------------------------------------------- (c) prefilter parity (API)
@pytest.mark.parametrize("seed", [0, 1])
def test_prefilter_does_not_change_v3_features(seed):
    """build_features_v3 on history_for_query(cinema, film) rows == on the full history, for 150 random queries."""
    hist, _ = case(seed)
    q = make_queries(hist, n=150, seed=seed + 50)
    full = build_features_v3(hist, q, PARAMS)
    parts = []
    for i in range(len(q)):
        qi = q.iloc[[i]]
        sub = history_for_query(hist, qi["cinema_code"].iloc[0], qi["film_code"].iloc[0])
        parts.append(build_features_v3(sub, qi, PARAMS))
    pd.testing.assert_frame_equal(pd.concat(parts), full, **CHECK)
    assert (full[SEGMENT_COLUMN] == "cold_film").any() and (full[SEGMENT_COLUMN] == "warm_pair").any()
    assert (q["cinema_code"] == 777).any() and q["film_code"].isna().any()          # unknown cinema, no film


# ----------------------------------------------------------------------------- (d) hand-computed values
def tiny_history():
    """c = 2018-09-13 (query date D = c + 7). Cinema 1 / film 5 is the pair; every row below is (film, cinema, offset, occ)."""
    c = pd.Timestamp("2018-09-13")
    rows = [(5, 1, 0, 10.0), (5, 1, -3, 30.0), (5, 1, -5, 50.0), (5, 1, -20, 80.0), (5, 1, +1, 99.0),   # the pair; +1 is future
            (5, 2, -1, 20.0), (5, 2, -3, 60.0), (5, 2, -12, 40.0),                                      # film 5 elsewhere
            (6, 1, -2, 70.0),                    # film 6 starts at cinema 1 on c-2 (58 days after the cinema started)
            (7, 1, -60, 5.0),                    # the cinema's earliest row (c-60); outside every window
            (8, 1, -40, 99.0)]                   # film 8 starts 20 days after the cinema's start: guard (30) not met
    return pd.DataFrame([{"film_code": f, "cinema_code": ci, "date": c + o * DAY, "occu_perc": v, "show_time": 2,
                          "capacity": 400.0, "ticket_price": 1.0} for f, ci, o, v in rows]), c


def query(film, cinema, c):
    return pd.DataFrame({"film_code": [film], "cinema_code": [cinema], "date": [c + 7 * DAY], "planned_shows": [2]})


def test_hand_computed_values_for_the_pair():
    hist, c = tiny_history()
    for fn in (build_features_v3, build_features_v3_reference):
        f = fn(hist, query(5, 1, c), PARAMS).iloc[0]
        # G1: pair dates c-20, c-5, c-3, c (+ c+1 ignored); 14-day window c-13..c holds 50, 30, 10
        assert f["pair_last2"] == 30.0 and f["pair_last2_age"] == 3
        assert f["pair_mean_14d"] == 30.0 and f["pair_max_14d"] == 50.0 and f["pair_ndays_14d"] == 3
        assert f["pair_std_14d"] == pytest.approx(np.sqrt(800 / 3))                 # population std of 50, 30, 10
        assert f["pair_delta"] == pytest.approx(10.0 - 30.0)                        # pair_last - pair_mean_14d
        # cinema 1, 28 days (c-27..c): 80, 50, 30, 10, 70 (the c-40 row is out)
        assert f["cin_p90_28d"] == pytest.approx(70.0 + 0.6 * (80.0 - 70.0))        # position 0.9 * 4 = 3.6
        assert f["cin_std_28d"] == pytest.approx(np.sqrt(3280 / 5))
        assert f["cin_hit_rate_28d"] == pytest.approx(3 / 5)                        # 50, 70, 80 >= T_HIT = 46.79
        assert f["cin_max_7d"] == 70.0                                              # c-6..c: 10, 30, 50, 70
        # G2: film 5 rows of both cinemas: c:10, c-1:20, c-3:30+60, c-5:50, c-12:40, c-20:80
        assert f["film_occ_3d"] == pytest.approx(15.0)                              # c-2..c: 10, 20
        assert f["film_max_7d"] == 60.0
        # daily means (x = offset from c): 0:10, -1:20, -3:45, -5:50, -12:40 -> Sxy = -192, Sxx = 90.8
        assert f["film_slope_14d"] == pytest.approx(-192.0 / 90.8)
        assert f["film_breadth_trend"] == 2 - 1                                     # cinemas {1, 2} now, {2} before
        assert f["film_first7_occ"] == 80.0                                         # first appearance c-20: only that row
        # G4: level3 = cinema 1, 56 days: 99, 80, 50, 30, 10, 70 -> 56.5 ; film 14d: 6 rows, mean 35 ; pair: 3 rows, mean 30
        level2 = (6 * 35.0 + 20 * 56.5) / 26
        assert f["hier_prior"] == pytest.approx((3 * 30.0 + 3 * level2) / 6)
        # films new at cinema 1 inside 56 days: film 5 (first c-20: row 80) and film 6 (first c-2: row 70);
        # film 8 (c-40, 20 days after the cinema's start) fails the history guard, film 7 is the start of data.
        assert f["cin_newfilm_n_56d"] == 2 and f["cin_newfilm_occ_56d"] == pytest.approx(75.0)


def test_hand_computed_cold_start_cases():
    hist, c = tiny_history()
    for fn in (build_features_v3, build_features_v3_reference):
        # film 6 at cinema 1: a pair with one date only
        f = fn(hist, query(6, 1, c), PARAMS).iloc[0]
        assert np.isnan(f["pair_last2"]) and np.isnan(f["pair_last2_age"]) and np.isnan(f["pair_std_14d"])
        assert f["pair_ndays_14d"] == 1 and f["pair_mean_14d"] == 70.0 and f["pair_max_14d"] == 70.0
        assert f["film_first7_occ"] == 70.0 and np.isnan(f["film_slope_14d"])       # one film date: no slope
        # film 5 at an unseen cinema: cinema 99 has no rows -> level3 = GLOBAL_PRIOR, pair empty
        f = fn(hist, query(5, 99, c), PARAMS).iloc[0]
        assert f["hier_prior"] == pytest.approx((6 * 35.0 + 20 * V3["GLOBAL_PRIOR"]) / 26)
        assert f["pair_ndays_14d"] == 0 and np.isnan(f["pair_mean_14d"]) and np.isnan(f["pair_delta"])
        assert np.isnan(f["cin_p90_28d"]) and np.isnan(f["cin_max_7d"]) and f["cin_newfilm_n_56d"] == 0
        assert np.isnan(f["cin_newfilm_occ_56d"])
        # unknown film (None) at cinema 1: shrinks to the cinema level only
        f = fn(hist, query(None, 1, c), PARAMS).iloc[0]
        assert f["hier_prior"] == pytest.approx(56.5)
        assert np.isnan(f["film_breadth_trend"]) and np.isnan(f["film_first7_occ"]) and np.isnan(f["film_occ_3d"])
        # a brand-new cinema and film: nothing but the global prior
        f = fn(hist, query(123, 456, c), PARAMS).iloc[0]
        assert f["hier_prior"] == pytest.approx(V3["GLOBAL_PRIOR"])
        # query so early that no row is <= c: everything missing, counts 0
        f = fn(hist, query(5, 1, c - 100 * DAY), PARAMS).iloc[0]
        assert f["hier_prior"] == pytest.approx(V3["GLOBAL_PRIOR"]) and f["pair_ndays_14d"] == 0
        assert f[[x for x in NEW_COLUMNS if x not in COUNT_COLUMNS + ("hier_prior",)]].isna().all()


def test_window_edges_are_inclusive_by_hand():
    """Rows exactly on c-13 / c-14, c-27 / c-28, c-55 / c-56, c-6 / c-7, c-2 / c-3: the day count of each window."""
    D = pd.Timestamp("2018-09-20")
    c = D - 7 * DAY
    base_row = dict(film_code=5, cinema_code=1, show_time=2, capacity=400.0, ticket_price=1.0)
    hist = pd.DataFrame([dict(base_row, date=c - o * DAY, occu_perc=float(10 + o)) for o in
                         (0, 2, 3, 6, 7, 13, 14, 27, 28, 55, 56)])
    f = build_features_v3_reference(hist, query(5, 1, c), PARAMS).iloc[0]
    g = build_features_v3(hist, query(5, 1, c), PARAMS).iloc[0]
    pd.testing.assert_series_equal(f, g, check_dtype=False, rtol=1e-9, atol=1e-9, check_names=False)
    assert g["pair_ndays_14d"] == 6                                       # offsets 0, 2, 3, 6, 7, 13 (14 is out)
    assert g["pair_max_14d"] == 23.0 and g["film_occ_3d"] == pytest.approx(11.0)      # offsets 0, 2
    assert g["film_max_7d"] == 16.0                                        # offsets 0, 2, 3, 6
    assert g["cin_max_7d"] == 16.0
    assert g["cin_std_28d"] == pytest.approx(np.std([10, 12, 13, 16, 17, 23, 24, 37], ddof=0))   # offsets <= 27
    p55 = np.mean([10 + o for o in (0, 2, 3, 6, 7, 13, 14, 27, 28, 55)])          # c-55 in, c-56 out
    n = 6
    p14 = np.mean([10 + o for o in (0, 2, 3, 6, 7, 13)])
    level2 = (n * p14 + 20 * p55) / (n + 20)
    assert g["hier_prior"] == pytest.approx((n * p14 + 3 * level2) / (n + 3))


# ----------------------------------------------------------------------------- (e) single row == batch row
def test_single_query_equals_batch_row():
    hist, q = case(21)
    batch = build_features_v3(hist, q, PARAMS)
    pick = list(range(0, len(q), 7)) + [int(i) for i in np.flatnonzero(q["film_code"].isna())[:3]]
    for i in pick:
        pd.testing.assert_frame_equal(build_features_v3(hist, q.iloc[[i]], PARAMS), batch.iloc[[i]], **CHECK)


def test_single_query_with_film_none_and_plain_python_values():
    hist, _ = case(22)
    cin = int(hist["cinema_code"].iloc[0])
    q = pd.DataFrame([{"cinema_code": cin, "film_code": None, "date": "2018-07-10", "planned_shows": 3}])
    one = build_features_v3(hist, q, PARAMS)
    assert one[SEGMENT_COLUMN].iloc[0] == "cold_film" and one["film_breadth_trend"].isna().iloc[0]
    assert one["hier_prior"].notna().iloc[0] and one["cin_p90_28d"].notna().iloc[0]
    big = pd.concat([q, q.assign(film_code=int(hist["film_code"].iloc[0]))], ignore_index=True)
    pd.testing.assert_frame_equal(build_features_v3(hist, big, PARAMS).iloc[[0]], one, **CHECK)


# ----------------------------------------------------------------------------- (f) leak guard, groups, params
def test_feature_groups_and_leak_guard():
    assert FEATURE_GROUPS["G0"] == FEATURE_COLUMNS
    assert FEATURE_COLUMNS_V3 == FEATURE_GROUPS["G0"] + FEATURE_GROUPS["G1"] + FEATURE_GROUPS["G2"] + FEATURE_GROUPS["G4"]
    assert FEATURE_GROUPS["G1"] == G1_COLUMNS and FEATURE_GROUPS["G2"] == G2_COLUMNS and FEATURE_GROUPS["G4"] == G4_COLUMNS
    assert len(set(FEATURE_COLUMNS_V3)) == len(FEATURE_COLUMNS_V3) == 17 + 11 + 5 + 3
    forbidden = set(PARAMS["contract"]["leak_list"]) | {PARAMS["contract"]["target"], "target_clipped", "record_id",
                                                        "tickets_sold", SEGMENT_COLUMN}
    assert not forbidden & set(FEATURE_COLUMNS_V3)
    from showtime.features import assert_no_leak
    hist, q = case(0)
    out = build_features_v3(hist, q, PARAMS)
    assert_no_leak(out[FEATURE_COLUMNS_V3], PARAMS)
    # the segment column is not a model feature and is unchanged by the v3 builder
    assert out[SEGMENT_COLUMN].equals(build_features(hist, q, PARAMS)[SEGMENT_COLUMN])


def test_v3_constants_come_from_params():
    assert set(V3) == {"T_HIT", "GLOBAL_PRIOR", "K_FILM", "K_PAIR", "NEWFILM_DAYS", "HISTORY_GUARD"}
    assert 0 < V3["GLOBAL_PRIOR"] < 100 and 0 < V3["T_HIT"] < 100 and V3["K_FILM"] > 0 and V3["K_PAIR"] > 0
