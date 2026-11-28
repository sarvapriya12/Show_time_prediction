import numpy as np
import pandas as pd

from showtime.estimators import LagBaselineRegressor
from showtime.evaluate import (date_block_bootstrap_gain, gate_verdict, mae, mae_by, mae_tables,
                               permutation_importance)
from showtime.features import FEATURE_COLUMNS


def _frame(n_dates=40, per_date=25, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.date_range("2018-10-01", periods=n_dates), per_date)
    n = len(dates)
    df = pd.DataFrame({"date": dates, "hist_segment": rng.choice(["a", "b"], n),
                       "cinema_size_band": rng.choice(["small", "large"], n),
                       "film_unseen_in_train": rng.random(n) < 0.5})
    y = rng.uniform(0, 100, n)
    return df, y


def test_mae_and_mae_by():
    df = pd.DataFrame({"g": ["a", "a", "b"], "date": pd.to_datetime(["2018-10-01"] * 3)})
    y, p = np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 40.0])
    assert mae(y, p) == (2 + 2 + 10) / 3
    out = mae_by(df, y, p, "g")
    assert out["a"] == {"mae": 2.0, "n": 2} and out["b"] == {"mae": 10.0, "n": 1}


def test_mae_tables_cover_the_three_groupings():
    df, y = _frame()
    t = mae_tables(df, y, y + 1)
    assert t["overall"] == 1.0
    assert {"hist_segment", "cinema_size_band", "film_unseen_in_train"} <= set(t)


def test_bootstrap_identical_predictions_gives_zero_gain():
    df, y = _frame()
    p = y + np.random.default_rng(1).normal(0, 5, len(y))
    r = date_block_bootstrap_gain(df, y, p, p, n_boot=300, seed=0, ci=0.95)
    assert r["gain"] == 0.0 and r["ci_low"] == 0.0 and r["ci_high"] == 0.0


def test_bootstrap_clearly_better_model_has_interval_above_zero():
    df, y = _frame()
    rng = np.random.default_rng(2)
    base = y + rng.normal(0, 20, len(y))
    model = y + rng.normal(0, 5, len(y))
    r = date_block_bootstrap_gain(df, y, model, base, n_boot=500, seed=0, ci=0.95)
    assert r["gain"] > 0.5 and r["ci_low"] > 0 and r["ci_low"] <= r["gain"] <= r["ci_high"]
    assert r["n_dates"] == 40


def test_bootstrap_clearly_worse_model_has_interval_below_zero():
    df, y = _frame()
    rng = np.random.default_rng(2)
    r = date_block_bootstrap_gain(df, y, y + rng.normal(0, 20, len(y)), y + rng.normal(0, 5, len(y)), 500, 0, 0.95)
    assert r["ci_high"] < 0


def test_bootstrap_is_seeded_and_reports_ci_level():
    df, y = _frame(n_dates=10)
    rng = np.random.default_rng(3)
    a, b = y + rng.normal(0, 8, len(y)), y + rng.normal(0, 9, len(y))
    r1 = date_block_bootstrap_gain(df, y, a, b, 200, 7, 0.9)
    r2 = date_block_bootstrap_gain(df, y, a, b, 200, 7, 0.9)
    assert r1 == r2 and r1["ci"] == 0.9


def test_bootstrap_resamples_whole_dates():
    # one date carries all the model's advantage: resampling dates must produce a wide interval, row resampling would not
    df, y = _frame(n_dates=8, per_date=50)
    base = y + 10.0
    model = base.copy()
    first = (df["date"] == df["date"].min()).to_numpy()
    model[first] = y[first]                                    # perfect on date 1 only, equal elsewhere
    r = date_block_bootstrap_gain(df, y, model, base, 1000, 0, 0.95)
    assert r["ci_low"] == 0.0 and r["ci_high"] > 0.2


def test_permutation_importance_flags_the_used_column():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({c: rng.uniform(0, 1, n) for c in FEATURE_COLUMNS})
    X["pair_last"] = rng.uniform(10, 80, n)
    y = X["pair_last"].to_numpy()
    est = LagBaselineRegressor().fit(X, y)
    imp = permutation_importance(est, X, y, n_repeats=2, seed=0)
    assert imp["pair_last"]["mean"] > 5
    assert abs(imp["planned_shows"]["mean"]) < 1e-9


def test_gate_verdict_clauses():
    gate = {"required_mae": 8.5, "stretch_mae": 8.05, "shuffled_target_min_ratio": 0.95}
    boot = {"ci_low": 0.01}
    ok = gate_verdict(8.4, boot, 11.0, 11.5, 15.0, 15.4, gate)
    assert ok["gate_passed"] and not ok["stretch_goal_met"]
    assert not gate_verdict(8.6, boot, 11.0, 11.5, 15.0, 15.4, gate)["clauses"]["mae_le_required"]
    assert not gate_verdict(8.4, {"ci_low": -0.01}, 11.0, 11.5, 15.0, 15.4, gate)["gate_passed"]
    assert not gate_verdict(8.4, boot, 12.0, 11.5, 15.0, 15.4, gate)["clauses"]["cold_film_not_worse_than_baseline_e"]
    assert not gate_verdict(8.4, boot, 11.0, 11.5, 14.0, 15.4, gate)["clauses"]["shuffled_target_ge_0.95x_global_median"]
    assert gate_verdict(8.0, boot, 11.0, 11.5, 15.0, 15.4, gate)["stretch_goal_met"]
