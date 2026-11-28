"""The cleaning code must read its settings from params.yaml `contract` (and react when they change)."""
import copy

import pandas as pd
import pytest

from showtime.cleaning import clean, leak_columns
from showtime.config import load_params
from showtime.validate import validate_clean
from tests.test_cleaning import make_raw

PARAMS = load_params()
C = PARAMS["contract"]


def test_contract_keys_used_by_cleaning_exist():
    assert {"drop_exact_duplicates", "drop_missing_target", "sentinel_capacity",
            "drop_zero_target_with_sentinel_capacity", "target_clip", "drop_columns"} <= set(C["cleaning"])
    for key in ("target", "leak_list", "record_id_format", "validation", "paths", "api", "data_checks"):
        assert key in C, key
    assert len(C["cleaning"]["target_clip"]) == 2 and {"date_min", "date_max"} <= set(C["validation"])
    assert {"ge", "le"} <= set(C["api"]["planned_shows"])
    assert set(leak_columns(PARAMS)) >= {"capacity", "ticket_price", "tickets_sold", "total_sales"}


def _changed(path, value):
    p = copy.deepcopy(PARAMS)
    node = p["contract"]
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    return p


def _raw():
    raw = make_raw()
    raw = pd.concat([raw, raw.iloc[[10, 11]]], ignore_index=True)              # 2 exact duplicates
    raw.loc[0, "occu_perc"] = 130.0
    raw.loc[1, ["occu_perc", "capacity"]] = [0.0, -2.0]
    raw.loc[2, ["occu_perc", "capacity"]] = [float("nan"), float("nan")]
    return raw


def test_baseline_counts():
    df, _ = clean(_raw(), PARAMS)
    assert len(df) == 62 - 2 - 1 - 1 and df["occu_perc"].max() == 100.0


def test_target_clip_param_changes_behaviour():
    df, _ = clean(_raw(), _changed(["cleaning", "target_clip"], [0, 150]))
    assert df["occu_perc"].max() == 130.0 and not df["target_clipped"].any()
    tight, rep = clean(_raw(), _changed(["cleaning", "target_clip"], [10, 50]))
    assert tight["occu_perc"].between(10, 50).all() and rep["target_clipped"]["rows"] > 1


@pytest.mark.parametrize("flag, extra", [
    ("drop_exact_duplicates", 2), ("drop_missing_target", 1), ("drop_zero_target_with_sentinel_capacity", 1)])
def test_step_flags_change_row_counts(flag, extra):
    base, _ = clean(_raw(), PARAMS)
    off, _ = clean(_raw(), _changed(["cleaning", flag], False))
    assert len(off) == len(base) + extra


def test_sentinel_capacity_param_changes_behaviour():
    base, _ = clean(_raw(), PARAMS)
    other, _ = clean(_raw(), _changed(["cleaning", "sentinel_capacity"], -999))
    assert len(other) == len(base) + 1                                         # the -2 row is no longer a sentinel


def test_drop_columns_and_record_id_format_params():
    df, _ = clean(_raw(), _changed(["cleaning", "drop_columns"], ["month"]))
    assert "month" not in df.columns and {"quarter", "day"} <= set(df.columns)
    df, _ = clean(_raw(), _changed(["record_id_format"], "{cinema_code}|{film_code}|{date}"))
    assert df["record_id"].iloc[0].count("|") == 2


def test_leak_list_and_validation_params_are_read():
    assert leak_columns(_changed(["leak_list"], ["capacity"])) == ["capacity"]
    df, _ = clean(make_raw(), PARAMS)
    assert validate_clean(df, PARAMS) == []
    fails = validate_clean(df, _changed(["validation", "date_max"], "2018-05-01"))
    assert any("date outside" in f for f in fails)
    fails = validate_clean(df, _changed(["api", "planned_shows"], {"ge": 1, "le": 3}))
    assert any("show_time outside" in f for f in fails)
