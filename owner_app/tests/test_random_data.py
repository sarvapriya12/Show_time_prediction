"""random_data.py: determinism, schema, parameters honoured, quantile mapping, no real rows, no leak when run through the model."""
import io
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

import model_access as M
import random_data as RD

SMALL = RD.RandomDatasetSpec(n_cinemas=8, n_films=6, n_days=45, seed=3)
CLEAN_COLS = ["record_id", "film_code", "cinema_code", "total_sales", "tickets_sold", "tickets_out", "show_time", "occu_perc",
              "ticket_price", "ticket_use", "capacity", "date", "target_clipped"]


@pytest.fixture(scope="module")
def small():
    return RD.generate_random_dataset(SMALL)


@pytest.fixture(scope="module")
def v2_ok():
    ok, msg = M.model_status()[M.V2]
    if not ok:
        pytest.skip(f"v2 not loadable: {msg}")


@pytest.fixture(scope="module")
def real():
    return M.get_snapshot()[0]


def _gen(**kw):
    return RD.generate_random_dataset(replace(SMALL, **kw))


# ---------------------------------------------------------------- determinism, schema, keys
def test_same_seed_same_data_and_other_seed_differs(small):
    pd.testing.assert_frame_equal(small, RD.generate_random_dataset(SMALL))
    other = _gen(seed=4)
    assert not (len(other) == len(small) and np.array_equal(other["occu_perc"].to_numpy(), small["occu_perc"].to_numpy()))


def test_schema_and_dtypes_equal_the_cleaned_schema(small):
    assert list(small.columns) == CLEAN_COLS == RD.CLEAN_COLUMNS
    for col, dt in RD.CLEAN_DTYPES.items():
        assert str(small[col].dtype) == dt, col
    assert pd.api.types.is_string_dtype(small["record_id"])
    assert not small.isna().any().any()
    assert small["show_time"].between(1, 60).all() and (small["capacity"] > 0).all() and (small["ticket_price"] > 0).all()


def test_keys_unique_and_ids_fit_int16_and_the_api_range(small):
    assert not small.duplicated(["film_code", "cinema_code", "date"]).any()
    assert small["record_id"].is_unique
    for col in ("film_code", "cinema_code"):
        assert small[col].between(1, 10000).all() and small[col].max() < 2 ** 15
    assert small["cinema_code"].min() >= RD.CINEMA_BASE and small["film_code"].min() >= RD.FILM_BASE
    assert RD.history_frame(small).dtypes.astype(str).to_dict() == RD.HISTORY_DTYPES


def test_occupancy_is_in_range_with_one_decimal(small):
    occ = small["occu_perc"]
    assert occ.between(0, 100).all()
    assert np.allclose(occ, np.round(occ, 1), atol=0, rtol=0)
    assert occ.nunique() > 50


def test_derived_columns_identities(small):
    d = small
    assert np.array_equal(d["capacity"].to_numpy(), (d["capacity"] / d["show_time"] * d["show_time"]).to_numpy())
    assert (d["capacity"] / d["show_time"]).round().between(10, 1200).all()
    assert np.array_equal(d["tickets_sold"].to_numpy(), np.round(d["occu_perc"] * d["capacity"] / 100).astype("int64").to_numpy())
    assert (d["tickets_out"] >= 0).all() and (d["tickets_out"] <= d["tickets_sold"]).all()
    assert np.array_equal(d["ticket_use"].to_numpy(), (d["tickets_sold"] - d["tickets_out"]).to_numpy())
    assert (d["total_sales"] - d["tickets_sold"] * d["ticket_price"]).abs().max() <= 0.5
    assert (d["tickets_out"] == 0).mean() > 0.8                                   # mostly 0
    assert not d["target_clipped"].any()
    expect = d["film_code"].astype(str) + "_" + d["cinema_code"].astype(str) + "_" + d["date"].dt.strftime("%Y-%m-%d")
    assert d["record_id"].tolist() == expect.tolist()


def test_seats_per_show_is_a_cinema_constant_with_small_wobble(small):
    spp = (small["capacity"] / small["show_time"]).round()
    share_mode = spp.groupby(small["cinema_code"]).agg(lambda s: (s == s.mode().iloc[0]).mean())
    assert (share_mode > 0.7).all()


# ---------------------------------------------------------------- parameters are honoured
def test_size_parameters():
    a, b = _gen(n_cinemas=5), _gen(n_cinemas=12)
    assert a["cinema_code"].nunique() == 5 and b["cinema_code"].nunique() == 12
    assert _gen(n_films=3)["film_code"].nunique() <= 3
    assert _gen(n_days=30)["date"].nunique() <= 30
    d = _gen(n_days=60, start_date=date(2019, 1, 7))
    assert d["date"].min() >= pd.Timestamp("2019-01-07") and d["date"].max() <= pd.Timestamp("2019-01-07") + pd.Timedelta(days=59)
    assert _gen(n_cinemas=1, n_films=1, n_days=30).shape[0] > 0


def test_mean_level_and_sellouts_and_shows_seats_price():
    lo, hi = _gen(mean_occupancy=8, sellout_prob=0.0), _gen(mean_occupancy=40, sellout_prob=0.0)
    assert hi["occu_perc"].mean() > lo["occu_perc"].mean() + 15
    assert abs(lo["occu_perc"].mean() - 8) < 1.0 and abs(hi["occu_perc"].mean() - 40) < 1.0
    few, many = _gen(sellout_prob=0.0, n_days=90), _gen(sellout_prob=0.3, n_days=90)
    assert (many["occu_perc"] >= 85).mean() > (few["occu_perc"] >= 85).mean() + 0.1
    assert _gen(shows_mean=8)["show_time"].mean() > _gen(shows_mean=1)["show_time"].mean() + 4
    assert (_gen(shows_mean=1)["show_time"] <= 2).all() and _gen(shows_mean=1)["show_time"].min() == 1
    assert _gen(seats_median=600)["capacity"].median() > _gen(seats_median=60)["capacity"].median() * 3
    assert _gen(price_median=200_000)["ticket_price"].median() > _gen(price_median=20_000)["ticket_price"].median() * 5
    flat = _gen(price_spread=0.0, n_cinemas=6)
    assert flat.groupby("cinema_code")["ticket_price"].median().std() / flat["ticket_price"].median() < 0.02


def test_popularity_weekend_and_films_per_day():
    spread = _gen(cinema_spread=1.2, n_cinemas=15)
    flat = _gen(cinema_spread=0.0, n_cinemas=15)
    assert spread.groupby("cinema_code")["occu_perc"].mean().std() > flat.groupby("cinema_code")["occu_perc"].mean().std()
    dow = lambda d: d["date"].dt.dayofweek >= 5
    up, none = _gen(weekend_uplift=2.5, sellout_prob=0.0), _gen(weekend_uplift=1.0, sellout_prob=0.0)
    ratio = lambda d: d.loc[dow(d), "occu_perc"].mean() / d.loc[~dow(d), "occu_perc"].mean()
    assert ratio(up) > ratio(none) + 0.5
    f = lambda d: d.groupby(["cinema_code", "date"])["film_code"].nunique().mean()
    assert f(_gen(films_per_cinema_day=4.0, n_films=20)) > f(_gen(films_per_cinema_day=1.0, n_films=20)) + 1.5
    assert f(_gen(films_per_cinema_day=30, n_films=3)) <= 3


def test_half_life_makes_old_films_fade():
    kw = dict(n_cinemas=40, n_films=8, n_days=120, sellout_prob=0.0, noise=0.1, mean_occupancy=10, weekend_uplift=1.0)
    fast, slow = _gen(half_life=5, **kw), _gen(half_life=300, **kw)

    def late_ratio(d):                    # last 5 days of a run vs its first 5 days, median over runs of at least 20 days
        d = d.sort_values("date")
        g = d.groupby(["cinema_code", "film_code"])["occu_perc"]
        first = g.apply(lambda s: s.iloc[:5].mean() if len(s) >= 20 else np.nan)
        last = g.apply(lambda s: s.iloc[-5:].mean() if len(s) >= 20 else np.nan)
        r = (last / first.clip(lower=0.1)).dropna()
        assert len(r) >= 5
        return float(r.median())

    assert late_ratio(fast) < 0.5 < late_ratio(slow)


# ---------------------------------------------------------------- bad parameters
@pytest.mark.parametrize("kw", [dict(n_cinemas=0), dict(n_cinemas=301), dict(n_films=61), dict(n_days=29), dict(shows_mean=0.5),
                                dict(mean_occupancy=0), dict(sellout_prob=0.9), dict(noise=-1), dict(seed=-1), dict(n_cinemas=2.5),
                                dict(n_cinemas=300, n_days=300, films_per_cinema_day=30, n_films=60)])
def test_bad_parameters_are_reported_not_generated(kw):
    spec = replace(SMALL, **kw)
    assert RD.validate_spec(spec)
    with pytest.raises(ValueError):
        RD.generate_random_dataset(spec)
    assert RD.validate_spec(SMALL) == []


# ---------------------------------------------------------------- quantile mapping
def test_quantile_mapping_matches_the_real_marginal(real):
    spec = replace(SMALL, n_cinemas=30, n_days=100, match_real=True)
    d = RD.generate_random_dataset(spec)
    qs = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    got, want = d["occu_perc"].quantile(qs).to_numpy(), real["occu_perc"].quantile(qs).to_numpy()
    assert np.abs(got - want).max() < 0.8
    assert abs(d["occu_perc"].mean() - real["occu_perc"].mean()) < 0.5
    off = RD.generate_random_dataset(replace(spec, match_real=False))
    assert abs(off["occu_perc"].quantile(0.5) - real["occu_perc"].quantile(0.5)) > 0.3 or abs(off["occu_perc"].mean() - spec.mean_occupancy) < 1.0
    assert d["occu_perc"].between(0, 100).all() and np.allclose(d["occu_perc"], d["occu_perc"].round(1), atol=0, rtol=0)


def test_quantile_mapping_preserves_the_ranking():
    spec = replace(SMALL, n_cinemas=20, n_days=80, sellout_prob=0.0)
    on, off = RD.generate_random_dataset(replace(spec, match_real=True)), RD.generate_random_dataset(replace(spec, match_real=False))
    assert len(on) == len(off)
    key = ["cinema_code", "film_code", "date"]
    m = on.merge(off, on=key, suffixes=("_on", "_off"))
    assert len(m) == len(on)
    assert m["occu_perc_on"].corr(m["occu_perc_off"], method="spearman") > 0.95


def test_quantile_map_function_is_monotone_and_hits_the_reference():
    ref = np.linspace(0, 100, 1001) ** 1.5 / 10.0
    x = np.random.default_rng(0).normal(size=5000)
    y = RD.quantile_map(x, ref, np.random.default_rng(1))
    order = np.argsort(x)
    assert (np.diff(y[order]) >= -1e-9).all()
    assert np.abs(np.quantile(y, [0.1, 0.5, 0.9]) - np.quantile(ref, [0.1, 0.5, 0.9])).max() < 0.5


# ---------------------------------------------------------------- fill from real statistics
def test_real_statistics_and_fill_values_are_sane_and_inside_the_ranges(real):
    st = RD.real_statistics(real)
    spp = (real["capacity"] / real["show_time"])
    assert st["seats_median"] == pytest.approx(float(spp.groupby(real["cinema_code"]).median().median()))
    assert st["shows_mean"] == float(real["show_time"].median()) == 3.0
    assert st["mean_occupancy"] == pytest.approx(float(real["occu_perc"].mean()))
    assert st["price_median"] == pytest.approx(float(real["ticket_price"].groupby(real["cinema_code"]).median().median()))
    assert st["films_per_cinema_day"] == pytest.approx(float(real.groupby(["cinema_code", "date"])["film_code"].nunique().mean()))
    assert st["sellout_prob"] == pytest.approx(float((real["occu_perc"] >= 85).mean()))
    assert st["n_cinemas"] == real["cinema_code"].nunique() and st["n_films"] == real["film_code"].nunique()
    fill = RD.fill_values_from_real(st)
    assert {"seats_median", "shows_mean", "price_median", "mean_occupancy", "films_per_cinema_day", "half_life"} <= set(fill)
    for k, v in fill.items():
        lo, hi = RD.RANGES[k]
        assert lo <= v <= hi, (k, v)
    assert fill["shows_mean"] == 3.0 and 15 < fill["mean_occupancy"] < 25
    assert RD.validate_spec(replace(RD.RandomDatasetSpec(), **fill)) == []              # a whole valid spec


def test_fill_clips_to_the_control_ranges():
    f = RD.fill_values_from_real({"half_life": 5000.0, "weekend_uplift": 0.1, "noise": float("nan"), "mean_occupancy": 120.0})
    assert f["half_life"] == RD.RANGES["half_life"][1] and f["weekend_uplift"] == RD.RANGES["weekend_uplift"][0]
    assert f["mean_occupancy"] == RD.RANGES["mean_occupancy"][1] and "noise" not in f


# ---------------------------------------------------------------- no real rows
def test_no_real_rows_in_a_random_dataset(small, real):
    assert not set(small["cinema_code"]) & set(real["cinema_code"].astype(int))
    assert not set(small["film_code"]) & set(real["film_code"].astype(int))
    big = RD.generate_random_dataset(replace(SMALL, n_cinemas=60, n_films=40, n_days=100))
    assert not set(big["cinema_code"]) & set(real["cinema_code"].astype(int)) and not set(big["film_code"]) & set(real["film_code"].astype(int))
    m = small.merge(real.assign(film_code=real["film_code"].astype("int64"), cinema_code=real["cinema_code"].astype("int64")),
                    on=["film_code", "cinema_code", "date"])
    assert len(m) == 0
    # the occupancy sequences are not copies of any real pair's sequence
    sample = small.groupby(["cinema_code", "film_code"])["occu_perc"].apply(tuple)
    long_seqs = {s for s in sample if len(s) >= 20}
    real_seqs = {tuple(s[:20]) for s in real.groupby(["cinema_code", "film_code"])["occu_perc"].apply(list) if len(s) >= 20}
    assert not any(tuple(s[:20]) in real_seqs for s in long_seqs)
    assert RD.CINEMA_BASE > int(real["cinema_code"].max()) and RD.FILM_BASE > int(real["film_code"].max())


def test_quantile_reference_is_the_only_thing_taken_from_real(real):
    ref = RD.real_quantile_reference(real["occu_perc"].to_numpy())
    assert ref.shape == (4001,) and ref[0] == real["occu_perc"].min() and ref[-1] == real["occu_perc"].max()
    assert len(ref) < len(real) / 10


# ---------------------------------------------------------------- csv
def test_to_csv_bytes_round_trips(small):
    b = RD.to_csv_bytes(small)
    back = pd.read_csv(io.BytesIO(b), parse_dates=["date"])
    assert list(back.columns) == CLEAN_COLS and len(back) == len(small)
    assert back["record_id"].tolist() == small["record_id"].tolist()
    assert np.allclose(back["occu_perc"], small["occu_perc"])
    assert b.splitlines()[1].split(b",")[-2].startswith(b"20")


# ---------------------------------------------------------------- running the model
MODELS = [M.V1, M.V2]


@pytest.mark.parametrize("name", MODELS)
def test_run_returns_the_results_columns_and_bounds(name, small, v2_ok):
    res = RD.run_model_on_random(small, name, warmup_days=14)
    need = ["record_id", "date", "cinema_code", "film_code", "planned_shows", "actual", "predicted", "error", "abs_error",
            "hist_segment", "pair_last_age", "evidence", "category"]
    assert all(c in res.columns for c in need)
    assert res["predicted"].between(0, 100).all() and res["actual"].between(0, 100).all()
    assert (res["date"] >= small["date"].min() + pd.Timedelta(days=14)).all()
    assert len(res) == int((small["date"] >= small["date"].min() + pd.Timedelta(days=14)).sum())
    assert (res["error"] - (res["predicted"] - res["actual"])).abs().max() == 0
    assert set(res["category"]) <= {"Sure", "Unsure", "Wrong"} and set(res["evidence"]) <= {"Strong", "Medium", "Weak"}
    assert set(res["hist_segment"]) <= {"cold_film", "warm_film_cold_pair", "warm_pair"}
    assert res["record_id"].isin(small["record_id"]).all() and res["film_code"].min() >= RD.FILM_BASE
    # actual in the results equals the generated occupancy of that row
    m = res.merge(small[["record_id", "occu_perc"]], on="record_id")
    assert (m["actual"] == m["occu_perc"]).all()


def test_run_caps_rows_deterministically_and_reports_it(small):
    a = RD.run_model_on_random(small, M.V1, warmup_days=14, max_rows=200, seed=5)
    b = RD.run_model_on_random(small, M.V1, warmup_days=14, max_rows=200, seed=5)
    c = RD.run_model_on_random(small, M.V1, warmup_days=14, max_rows=200, seed=6)
    assert len(a) == 200 and a.attrs["capped"] and a.attrs["n_eligible"] > 200 and a.attrs["n_evaluated"] == 200
    pd.testing.assert_frame_equal(a, b)
    assert set(a["record_id"]) != set(c["record_id"])
    full = RD.run_model_on_random(small, M.V1, warmup_days=14, max_rows=10 ** 6)
    assert not full.attrs["capped"] and full.attrs["n_evaluated"] == full.attrs["n_eligible"]


def test_run_rejects_a_warmup_longer_than_the_data(small):
    with pytest.raises(ValueError):
        RD.run_model_on_random(small, M.V1, warmup_days=500)


def test_predictions_equal_the_same_call_the_api_path_makes_for_a_single_row(small):
    """The one-call run and a one-query-at-a-time call (the API's way) give the same number for the same row."""
    res = RD.run_model_on_random(small, M.V1, warmup_days=14)
    hist = RD.history_frame(small)
    for i in (0, len(res) // 2, len(res) - 1):
        r = res.iloc[i]
        q = pd.DataFrame({"cinema_code": [int(r["cinema_code"])], "film_code": [float(r["film_code"])], "date": [r["date"]],
                          "planned_shows": [int(r["planned_shows"])]})
        one = M.predict_queries(hist, q, M.V1)["prediction"].iloc[0]
        assert one == pytest.approx(r["predicted"], abs=1e-9)


@pytest.mark.parametrize("name", MODELS)
def test_no_leak_changing_rows_after_the_cutoff_does_not_change_the_prediction(name, small, v2_ok):
    base = RD.run_model_on_random(small, name, warmup_days=14).set_index("record_id")
    rng = np.random.default_rng(0)
    days = sorted(base["date"].unique())
    for D in (days[0], days[len(days) // 2], days[-1]):
        D = pd.Timestamp(D)
        cutoff = D - pd.Timedelta(days=7)
        t = small.copy()
        late = t["date"] > cutoff                                       # everything the model must not look at
        n = int(late.sum())
        t.loc[late, "occu_perc"] = rng.uniform(0, 100, n).round(1)
        t.loc[late, "ticket_price"] = rng.uniform(50, 500_000, n)
        t.loc[late, "capacity"] = rng.uniform(10, 900, n) * t.loc[late, "show_time"]
        other = late & (t["date"] != D)                                 # keep planned_shows of the day D itself
        t.loc[other, "show_time"] = 9
        t.loc[other, "capacity"] = 9 * 77.0
        again = RD.run_model_on_random(t, name, warmup_days=14).set_index("record_id")
        day_rows = base.index[base["date"] == D]
        assert len(day_rows) > 0
        assert np.array_equal(again.loc[day_rows, "predicted"].to_numpy(), base.loc[day_rows, "predicted"].to_numpy()), (name, D)
        assert (again.loc[day_rows, "actual"] != base.loc[day_rows, "actual"]).any()         # the tamper really changed the truth


def test_changing_rows_before_the_cutoff_does_change_v1_control(small):
    base = RD.run_model_on_random(small, M.V1, warmup_days=14).set_index("record_id")
    D = pd.Timestamp(base["date"].max())
    t = small.copy()
    early = t["date"] <= D - pd.Timedelta(days=7)
    t.loc[early, "occu_perc"] = 99.0
    again = RD.run_model_on_random(t, M.V1, warmup_days=14).set_index("record_id")
    rows = base.index[base["date"] == D]
    assert (again.loc[rows, "predicted"] != base.loc[rows, "predicted"]).any()
