"""Simulator: deterministic, bounded, same schema as the snapshot, surprise rate, distinct presets."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import model_access as M
import simulator as S

PRESET_SC = {name: S.scenario_from_preset(name) for name in S.PRESETS}


def test_same_seed_same_hall_different_seed_different_hall():
    a, b = S.scenario_from_preset("Steady family film", seed=3), S.scenario_from_preset("Steady family film", seed=3)
    pd.testing.assert_frame_equal(S.generate_history(a), S.generate_history(b))
    pd.testing.assert_frame_equal(S.generate_truth(a), S.generate_truth(b))
    c = replace(a, seed=4)
    assert not S.generate_history(a)["occu_perc"].equals(S.generate_history(c)["occu_perc"])
    assert not S.generate_truth(a)["occu_perc"].equals(S.generate_truth(c)["occu_perc"])


@pytest.mark.parametrize("name", list(S.PRESETS))
def test_occupancy_within_0_100_and_one_decimal(name):
    for seed in range(5):
        sc = replace(PRESET_SC[name], seed=seed, noise=0.6, weekend_mult=3.0)        # stress: big noise and uplift
        for df in (S.generate_history(sc), S.generate_truth(sc)):
            occ = df["occu_perc"].to_numpy()
            assert np.isfinite(occ).all() and occ.min() >= 0.0 and occ.max() <= 100.0
            assert np.allclose(occ, np.round(occ, 1))


def test_schema_equals_the_snapshot_schema():
    snap, _ = M.get_snapshot()
    for bg in S.BACKGROUND_LEVELS:
        h = S.generate_history(replace(PRESET_SC["Steady family film"], background=bg))
        assert list(h.columns) == list(snap.columns)
        assert h.dtypes.astype(str).to_dict() == snap.dtypes.astype(str).to_dict()


def test_history_rows_are_consistent_and_never_real_rows():
    sc = replace(PRESET_SC["Festival week"], seats=180, shows_per_day=4, price=250.0)
    h = S.generate_history(sc)
    snap, _ = M.get_snapshot()
    assert set(h["cinema_code"]) == {S.SIM_CINEMA}
    assert set(h["film_code"]) == {S.SIM_FILM, S.SIM_BG_FILM}
    assert not set(h["cinema_code"]) & set(snap["cinema_code"])      # no real code is reused
    assert not set(h["film_code"]) & set(snap["film_code"])
    main = h[h["film_code"] == S.SIM_FILM]
    assert (main["show_time"] == 4).all() and (main["capacity"] == 180 * 4).all() and (main["ticket_price"] == 250.0).all()
    assert len(main) == sc.history_days and main["date"].is_unique
    assert h[h["film_code"] == S.SIM_BG_FILM]["show_time"].eq(2).all()      # half the usual shows, at least 1
    assert len(S.generate_history(replace(sc, background="Off"))) == sc.history_days


def test_surprise_days_appear_at_roughly_the_requested_rate():
    # peak 10 %: a normal day never reaches 85 %, so a day >= 85 is a surprise day
    for p in (0.0, 0.05, 0.2):
        sc = replace(PRESET_SC["Quiet month"], peak=10.0, noise=0.05, surprise_prob=p, history_days=365, forecast_days=28)
        n = hits = 0
        for seed in range(20):
            occ = pd.concat([S.generate_history(replace(sc, seed=seed, background="Off"))["occu_perc"],
                             S.generate_truth(replace(sc, seed=seed))["occu_perc"]])
            hits += int((occ >= 85).sum())
            n += len(occ)
        assert abs(hits / n - p) < 0.02, (p, hits / n)
        if p > 0:
            assert hits > 0


def test_surprise_values_are_uniform_85_to_100():
    sc = replace(PRESET_SC["Quiet month"], peak=5.0, surprise_prob=1.0, history_days=300, background="Off")
    occ = S.generate_history(sc)["occu_perc"]
    assert occ.min() >= 85.0 and occ.max() <= 100.0 and occ.nunique() > 50 and 90 < occ.mean() < 95


def test_presets_differ_and_are_complete():
    assert set(S.PRESETS) == {"Blockbuster opening", "Steady family film", "Weak film", "Festival week", "Quiet month"}
    assert S.PRESET_NAMES[-1] == "Custom"
    means = {n: S.generate_history(sc).query("film_code == @S.SIM_FILM")["occu_perc"].mean() for n, sc in PRESET_SC.items()}
    assert len({round(v, 1) for v in means.values()}) == len(means)
    truths = [tuple(S.generate_truth(sc)["occu_perc"]) for sc in PRESET_SC.values()]
    assert len(set(truths)) == len(truths)


def test_forecast_length_never_changes_the_history_and_truth_follows_it():
    sc = PRESET_SC["Blockbuster opening"]
    h14, h7 = S.generate_history(sc), S.generate_history(replace(sc, forecast_days=7))
    pd.testing.assert_frame_equal(h14, h7)
    truth = S.generate_truth(sc)
    assert len(truth) == sc.forecast_days
    assert truth["date"].iloc[0] == h14["date"].max() + pd.Timedelta(days=1)
    assert S.generate_truth(replace(sc, forecast_days=7))["occu_perc"].tolist() == truth["occu_perc"].tolist()[:7]


def test_decay_and_weekend_uplift_without_noise():
    sc = replace(PRESET_SC["Steady family film"], noise=0.0, surprise_prob=0.0, background="Off", peak=80.0, half_life=10.0,
                 days_since_open=0, weekend_mult=1.25, history_days=28)
    h = S.generate_history(sc).set_index("date")["occu_perc"]
    day0 = h.iloc[0]                                      # a Monday (2018-09-03), age 0
    assert day0 == 80.0
    assert h.iloc[7] == pytest.approx(80.0 * 0.5 ** 0.7, abs=0.06)                   # next Monday, age 7
    sat = h[h.index.dayofweek == 5].iloc[0]
    assert sat == pytest.approx(80.0 * 0.5 ** 0.5 * 1.25, abs=0.06)                  # first Saturday, age 5


def test_planned_shows_and_queries():
    sc = PRESET_SC["Steady family film"]
    plain, extra = S.default_planned_shows(sc, False), S.default_planned_shows(sc, True)
    assert (plain["planned_shows"] == sc.shows_per_day).all()
    weekend = extra["date"].dt.dayofweek >= 5
    assert (extra.loc[weekend, "planned_shows"] == sc.shows_per_day + 1).all() and (extra.loc[~weekend, "planned_shows"] == sc.shows_per_day).all()
    q = S.queries_for(sc, plain)
    assert list(q.columns) == M.QUERY_COLUMNS and (q["cinema_code"] == S.SIM_CINEMA).all() and (q["film_code"] == S.SIM_FILM).all()


def test_validation_and_errors():
    assert S.validate(PRESET_SC["Weak film"]) == []
    bad = replace(PRESET_SC["Weak film"], peak=120.0, seats=0, forecast_days=60, background="Huge")
    assert len(S.validate(bad)) == 4
    with pytest.raises(ValueError):
        S.generate_history(bad)
    with pytest.raises(KeyError):
        S.scenario_from_preset("nope")


def test_score_forecast():
    s = S.score_forecast([50, 50, 20, 90], [52, 40, 90, 95])
    assert s["mae"] == pytest.approx((2 + 10 + 70 + 5) / 4) and s["within5"] == 0.5
    assert s["sell_out_days"] == 2 and s["missed_sell_outs"] == 1        # 90 predicted for truth 95 is not missed; 20 for 90 is
    with pytest.raises(ValueError):
        S.score_forecast([], [])


def test_history_with_the_forecast_window_keeps_the_history_and_adds_the_truth():
    sc = PRESET_SC["Blockbuster opening"]
    base, full, truth = S.generate_history(sc), S.generate_history(sc, include_forecast=True), S.generate_truth(sc)
    assert len(full) == len(base) + len(truth) * (2 if sc.background != "Off" else 1)
    cut = base["date"].max()
    pd.testing.assert_frame_equal(full[full["date"] <= cut].reset_index(drop=True), base)    # the past is unchanged, background film too
    main = full[(full["film_code"] == S.SIM_FILM) & (full["date"] > cut)]
    assert main["occu_perc"].tolist() == truth["occu_perc"].tolist()
