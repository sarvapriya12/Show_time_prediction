import pandas as pd

from showtime.cleaning import clean_train, prepare_later
from showtime.data_checks import run_all_checks
from tests.conftest import CHECKS, COLS, make_frame


def _dirty():
    df = make_frame(150)
    df["tickets_scanned_pct"] = df["occupancy_pct"] + 0.3              # leaking twin
    df.loc[df.location == "Mall", "distance_to_metro_km"] *= 1000      # unit mix-up
    df.loc[[3, 9, 15, 21], "star_rating"] = 9999                       # sentinel
    df.loc[40:55, "show_hour"] = 20                                    # stuck run of 16 rows
    return df, make_frame(60, seed=5)


def _params():
    return {"columns": COLS, "data_checks": CHECKS}


def test_all_data_problems_are_found():
    df, later = _dirty()
    df = pd.concat([df, df.iloc[100:105]], ignore_index=True)               # 5 extra copies
    holdout = df.drop(columns=["occupancy_pct", "tickets_scanned_pct"])
    found = run_all_checks(df, later, holdout, _params())
    assert found["leaking_column"]["column"] == "tickets_scanned_pct"
    assert found["unit_mixup"]["group_value"] == "Mall" and found["unit_mixup"]["factor"] == 1000
    assert found["sentinel_value"]["value"] == 9999 and found["sentinel_value"]["count"] == 4
    assert found["duplicate_rows"]["count"] == 5
    assert found["stuck_sensor"]["column"] == "show_hour"
    assert found["target_typos"]["present"] is False


def test_cleaning_repairs_each_problem():
    df, later = _dirty()
    holdout = df.drop(columns=["occupancy_pct", "tickets_scanned_pct"])
    issues = run_all_checks(df, later, holdout, _params())
    clean = clean_train(df, issues, COLS)
    assert "tickets_scanned_pct" not in clean.columns
    assert clean["distance_to_metro_km"].max() < 10                    # km again, not metres
    assert not (clean["star_rating"] == 9999).any() and clean["star_rating"].isna().sum() == 4
    assert clean["show_hour"].isna().sum() > 0                         # stuck readings blanked
    assert clean["date"].is_monotonic_increasing


def test_prepare_later_drops_leak_and_sorts():
    df, later = _dirty()
    later["tickets_scanned_pct"] = later["occupancy_pct"]
    holdout = df.drop(columns=["occupancy_pct", "tickets_scanned_pct"])
    issues = run_all_checks(df, later, holdout, _params())
    out = prepare_later(later.sample(frac=1, random_state=1), issues, COLS)
    assert "tickets_scanned_pct" not in out.columns and out["date"].is_monotonic_increasing
