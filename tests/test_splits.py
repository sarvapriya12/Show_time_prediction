"""Time splits on synthetic dates (params come from params.yaml)."""
import copy

import numpy as np
import pandas as pd
import pytest

from showtime.config import load_params
from showtime.splits import assign_split, later_fit_check, split_summary

PARAMS = load_params()
S = PARAMS["contract"]["split"]


def frame(dates, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.to_datetime(pd.Series(dates))
    return pd.DataFrame({"record_id": [f"{rng.integers(1e6)}_{i}" for i in range(len(d))], "date": d.to_numpy()})


def test_assign_split_boundaries_come_from_params():
    dates = [S["train_end"], "2018-02-21", S["later_start"], S["later_end"], S["holdout_start"], S["holdout_end"]]
    out = assign_split(frame(dates), PARAMS)
    assert list(out) == ["train", "train", "later", "later", "holdout", "holdout"]
    day = pd.Timedelta(days=1)
    edge = [pd.Timestamp(S["train_end"]) + day, pd.Timestamp(S["later_end"]) + day, pd.Timestamp(S["holdout_end"]) + day]
    assert [x for x in assign_split(frame(edge), PARAMS)] == ["later", "holdout", "unassigned"]


def test_assign_split_follows_changed_params_and_keeps_index():
    p = copy.deepcopy(PARAMS)
    p["contract"]["split"].update(train_end="2018-05-31", later_start="2018-06-01", later_end="2018-06-10",
                                  holdout_start="2018-06-11", holdout_end="2018-06-20")
    df = frame(["2018-05-31", "2018-06-01", "2018-06-11", "2018-06-21"])
    df.index = [10, 11, 12, 13]
    out = assign_split(df, p)
    assert out.index.equals(df.index) and list(out) == ["train", "later", "holdout", "unassigned"]


def test_split_summary_counts_rows_per_split():
    dates = pd.date_range("2018-08-25", "2018-10-10").repeat(3)
    df = frame(dates)
    summ = split_summary(df, PARAMS)
    assert summ["total"] == len(df) == sum(summ[k] for k in ("train", "later", "holdout", "unassigned"))
    assert summ["train"] == 7 * 3 and summ["later"] == 30 * 3 and summ["holdout"] == 10 * 3 and summ["unassigned"] == 0


def test_later_fit_check_70_30_by_rows_with_ties():
    # 10 dates x 3 rows = 30 rows; 70% = 21 rows = 7 whole dates
    df = frame(pd.date_range("2018-09-01", periods=10).repeat(3)).sample(frac=1, random_state=1)
    fit, ev = later_fit_check(df, 0.7)
    assert len(fit) == 21 and len(ev) == 9 and len(fit) + len(ev) == len(df)
    assert not set(fit["record_id"]) & set(ev["record_id"])
    assert set(fit["record_id"]) | set(ev["record_id"]) == set(df["record_id"])
    assert fit["date"].max() < ev["date"].min()


def test_later_fit_check_cuts_inside_a_date_by_record_id():
    # 4 dates x 5 rows = 20 rows; 70% = 14 rows: cut falls inside the 3rd date
    df = frame(pd.date_range("2018-09-01", periods=4).repeat(5)).sample(frac=1, random_state=2)
    fit, ev = later_fit_check(df, 0.7)
    assert len(fit) == 14 and len(ev) == 6
    cut_date = fit["date"].max()
    assert ev["date"].min() == cut_date                                     # that date is shared
    assert fit.loc[fit["date"] == cut_date, "record_id"].max() < ev.loc[ev["date"] == cut_date, "record_id"].min()
    assert list(fit["date"]) == sorted(fit["date"]) and list(ev["date"]) == sorted(ev["date"])
    assert not set(fit.index) & set(ev.index)                               # original index kept, no overlap


@pytest.mark.parametrize("fraction,n_fit", [(0.0, 0), (1.0, 20), (0.5, 10)])
def test_later_fit_check_extremes(fraction, n_fit):
    fit, ev = later_fit_check(frame(pd.date_range("2018-09-01", periods=20)), fraction)
    assert len(fit) == n_fit and len(ev) == 20 - n_fit


def test_later_fit_check_rejects_bad_fraction():
    with pytest.raises(ValueError):
        later_fit_check(frame(["2018-09-01"]), 1.5)


def test_later_fit_check_uses_contract_fraction_value():
    assert PARAMS["contract"]["later_train_fraction"] == 0.7
