"""Offline tests for the pure helpers in showtime.eda (tiny synthetic frames)."""
import pandas as pd

from showtime.eda import capacity_agreement, find_constant_runs, seats_per_show


def test_capacity_agreement_detects_derived_column():
    tickets = [26, 42, 32, 10]
    occ = [4.26, 8.08, 20.0, 5.0]
    capacity = [t * 100 / o for t, o in zip(tickets, occ)]       # exactly derived
    out = capacity_agreement(tickets, occ, capacity)
    assert out["n"] == 4
    assert out["share_within_abs_tol"] == 1.0
    assert out["share_within_rel_tol"] == 1.0


def test_capacity_agreement_flags_independent_column_and_skips_zero_target():
    out = capacity_agreement([10, 20, 5], [10.0, 0.0, 5.0], [500.0, 123.0, 100.0])
    assert out["n"] == 2                                          # occu_perc == 0 is excluded
    assert out["share_within_abs_tol"] == 0.5                     # only the third row matches


def test_find_constant_runs_finds_one_long_run_per_group():
    days = pd.date_range("2018-03-01", periods=20, freq="D").strftime("%Y-%m-%d")
    stuck = pd.DataFrame({"cinema_code": 1, "date": days, "v": 7.0})
    moving = pd.DataFrame({"cinema_code": 2, "date": days, "v": range(20)})
    runs = find_constant_runs(pd.concat([stuck, moving]), "v", ["cinema_code"], min_len=14)
    assert len(runs) == 1
    row = runs.iloc[0]
    assert row["cinema_code"] == 1 and row["length"] == 20 and row["value"] == 7.0
    assert str(row["start"].date()) == "2018-03-01" and str(row["end"].date()) == "2018-03-20"


def test_seats_per_show_is_mode_of_capacity_over_show_time():
    df = pd.DataFrame({
        "cinema_code": [1, 1, 1, 2],
        "occu_perc": [20.0, 30.0, 40.0, 25.0],
        "capacity": [300.0, 600.0, 305.0, 90.0],
        "show_time": [2, 4, 2, 3],
    })
    spp = seats_per_show(df)
    assert spp.loc[1] == 150.0                                    # 300/2, 600/4 -> 150; 305/2 -> 152
    assert spp.loc[2] == 30.0
