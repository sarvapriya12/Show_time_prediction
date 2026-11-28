"""Real-schema tests for cleaning, validation and the seven data checks (tiny synthetic frames only)."""
import copy

import numpy as np
import pandas as pd
import pytest

from showtime.cleaning import clean, leak_columns
from showtime.config import load_params
from showtime.data_checks import (check_duplicate_rows, check_leaking_column, check_sentinel_value,
                                  check_spelling_variants, check_stuck_sensor, check_target_typos,
                                  check_unit_mixup, run_all_checks)
from showtime.report import ISSUE_KEYS, build_findings
from showtime.validate import validate_clean

PARAMS = load_params()
COLUMNS = ["film_code", "cinema_code", "total_sales", "tickets_sold", "tickets_out", "show_time", "occu_perc",
           "ticket_price", "ticket_use", "capacity", "date", "month", "quarter", "day"]


def params(**overrides):
    """A deep copy of params.yaml with `contract.data_checks` entries overridden."""
    p = copy.deepcopy(PARAMS)
    p["contract"]["data_checks"].update(overrides)
    return p


def make_raw(n=60, seed=0, cinemas=6, start="2018-05-01") -> pd.DataFrame:
    """Consistent raw frame: capacity = seats*show_time, occu = tickets*100/capacity, price = sales/tickets."""
    rng = np.random.default_rng(seed)
    cin = np.arange(n) % cinemas + 1
    film = np.arange(n) // cinemas % 3 + 1
    day = pd.to_datetime(start) + pd.to_timedelta(np.arange(n) // (cinemas * 3), unit="D")
    show_time = rng.integers(1, 6, n)
    seats = 100 + 10 * cin
    capacity = (seats * show_time).astype(float)
    tickets = np.minimum(rng.integers(5, 90, n), capacity.astype(int) - 1)
    tickets_out = np.zeros(n, dtype=int)
    price = (60000 + 1000 * cin + 500 * rng.integers(0, 10, n)).astype(float)
    df = pd.DataFrame({
        "film_code": film, "cinema_code": cin, "total_sales": (tickets * price).astype(int),
        "tickets_sold": tickets, "tickets_out": tickets_out, "show_time": show_time,
        "occu_perc": (tickets * 100 / capacity).round(2), "ticket_price": price,
        "ticket_use": tickets - tickets_out, "capacity": capacity,
        "date": day.strftime("%Y-%m-%d"), "month": day.month, "quarter": day.quarter, "day": day.day,
    })
    return df[COLUMNS]


# ----------------------------------------------------------------------------- cleaning steps
def test_exact_duplicates_are_dropped_keep_first():
    raw = make_raw()
    raw = pd.concat([raw, raw.iloc[:4]], ignore_index=True)
    df, rep = clean(raw, PARAMS)
    assert rep["steps"]["drop_exact_duplicates"]["removed"] == 4
    assert len(df) == 60 == rep["rows_final"]


def test_missing_target_rows_are_dropped():
    raw = make_raw()
    raw.loc[[2, 7], ["occu_perc", "capacity"]] = np.nan
    df, rep = clean(raw, PARAMS)
    assert rep["steps"]["drop_missing_target"]["removed"] == 2
    assert df["occu_perc"].notna().all() and len(df) == 58


def test_zero_target_with_sentinel_capacity_dropped_but_zero_alone_kept():
    raw = make_raw()
    raw.loc[[1, 2, 3], ["occu_perc", "capacity"]] = [0.0, -2.0]    # sentinel rows
    raw.loc[4, "occu_perc"] = 0.0                                  # zero target, normal capacity: kept
    raw.loc[5, "capacity"] = -2.0                                  # sentinel capacity, target > 0: kept
    df, rep = clean(raw, PARAMS)
    assert rep["steps"]["drop_zero_target_with_sentinel_capacity"]["removed"] == 3
    assert len(df) == 57


def test_target_is_clipped_and_flagged():
    raw = make_raw()
    raw.loc[0, "occu_perc"] = 147.5
    raw.loc[1, "occu_perc"] = 100.0
    raw.loc[2, "occu_perc"] = -3.0
    df, rep = clean(raw, PARAMS)
    assert df["occu_perc"].between(0, 100).all()
    assert df["target_clipped"].dtype == bool and int(df["target_clipped"].sum()) == 2
    assert rep["target_clipped"]["above_hi"] == 1 and rep["target_clipped"]["below_lo"] == 1
    assert len(df) == 60                                            # clipping never drops rows


def test_date_is_datetime_and_derivable_columns_dropped():
    df, _ = clean(make_raw(), PARAMS)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert not {"month", "quarter", "day"} & set(df.columns)


def test_negative_ticket_use_is_kept_and_reported():
    raw = make_raw()
    raw.loc[3, ["tickets_out", "ticket_use"]] = [100, -40]
    df, rep = clean(raw, PARAMS)
    assert rep["negative_ticket_use_kept"] == 1 and (df["ticket_use"] < 0).sum() == 1


def test_record_id_format_sorting_and_report_counts():
    raw = make_raw().sample(frac=1, random_state=3)
    df, rep = clean(raw, PARAMS)
    first = df.iloc[0]
    assert first["record_id"] == f"{first.film_code}_{first.cinema_code}_{first.date:%Y-%m-%d}"
    assert df["record_id"].is_unique
    order = df[["date", "cinema_code", "film_code"]]
    assert order.equals(order.sort_values(["date", "cinema_code", "film_code"]).reset_index(drop=True))
    assert rep["rows_raw"] == 60 and rep["rows_final"] == len(df) and rep["rows_removed_total"] == 0


def test_leak_columns_come_from_params_and_stay_in_frame():
    leaks = leak_columns(PARAMS)
    assert leaks == PARAMS["contract"]["leak_list"] and "capacity" in leaks and "ticket_price" in leaks
    df, _ = clean(make_raw(), PARAMS)
    assert {"capacity", "ticket_price", "tickets_sold"} <= set(df.columns)   # needed for lagged aggregates


# ----------------------------------------------------------------------------- validate_clean
def test_validate_passes_on_clean_frame():
    df, _ = clean(make_raw(), PARAMS)
    assert validate_clean(df, PARAMS) == []


@pytest.mark.parametrize("mutate, needle", [
    (lambda d: d.iloc[[0, 0]].reset_index(drop=True), "not unique"),
    (lambda d: d.assign(show_time=d["show_time"].where(d.index != 0, 61)), "show_time outside"),
    (lambda d: d.assign(show_time=d["show_time"].astype(float)), "show_time is not an integer"),
    (lambda d: d.assign(film_code=d["film_code"].where(d.index != 0, -1)), "film_code has"),
    (lambda d: d.assign(cinema_code=d["cinema_code"].astype(float)), "cinema_code is not an integer"),
    (lambda d: d.assign(occu_perc=d["occu_perc"].where(d.index != 0, 101.0)), "outside [0, 100]"),
    (lambda d: d.assign(occu_perc=d["occu_perc"].where(d.index != 0, np.nan)), "missing values"),
    (lambda d: d.assign(date=d["date"].where(d.index != 0, pd.Timestamp("2018-12-01"))), "date outside"),
    (lambda d: d.assign(date=d["date"].dt.strftime("%Y-%m-%d")), "not datetime64"),
    (lambda d: d.drop(columns=["record_id"]), "missing required columns"),
])
def test_validate_reports_each_failure(mutate, needle):
    df, _ = clean(make_raw(), PARAMS)
    fails = validate_clean(mutate(df), PARAMS)
    assert any(needle in f for f in fails), fails


def test_validate_flags_duplicate_record_id():
    df, _ = clean(make_raw(), PARAMS)
    df.loc[1, "record_id"] = df.loc[0, "record_id"]
    assert any("record_id is not unique" in f for f in validate_clean(df, PARAMS))


# ----------------------------------------------------------------------------- the seven checks
def test_leaking_column_present_and_absent():
    raw = make_raw()
    out = check_leaking_column(raw, PARAMS)
    assert out["present"] and out["column"] == "capacity"
    assert out["also"] == ["ticket_price", "tickets_sold", "tickets_out", "ticket_use", "total_sales"]
    assert out["evidence"]["capacity_eq_tickets_sold_x100_over_occu"] == 1.0
    raw["capacity"] = np.random.default_rng(1).uniform(100, 900, len(raw))          # unrelated column
    assert check_leaking_column(raw, PARAMS)["present"] is False


def _price_frame(factor_for_cinema=None, cinemas=30):
    rows = []
    for c in range(1, cinemas + 1):
        mult = factor_for_cinema if c == 7 and factor_for_cinema else 1.0
        for k in range(6):
            price = 70000 * mult * (1 + 0.01 * ((c * 7 + k) % 5))
            rows.append({"film_code": 1, "cinema_code": c, "ticket_price": price, "show_time": 2,
                         "occu_perc": 20.0, "capacity": 300.0})
    return pd.DataFrame(rows)


def test_unit_mixup_present_for_clean_factor():
    out = check_unit_mixup(_price_frame(10), PARAMS)
    assert out["present"] and out["column"] == "ticket_price" and out["group_value"] == "7" and out["factor"] == 10


def test_unit_mixup_small_factor_in_other_direction():
    out = check_unit_mixup(_price_frame(1 / 100), PARAMS)
    assert out["present"] and out["factor"] == pytest.approx(0.01)


@pytest.mark.parametrize("mult", [None, 3, 7])    # no outlier / mild outlier / outlier not near a clean factor
def test_unit_mixup_absent(mult):
    assert check_unit_mixup(_price_frame(mult), PARAMS)["present"] is False


def test_sentinel_value_found_and_returns_reported_apart():
    raw = make_raw()
    raw.loc[:9, "capacity"] = -2.0
    raw.loc[10:14, ["tickets_out", "ticket_use"]] = [500, -400]
    out = check_sentinel_value(raw, params(sentinel_min_count=5))
    assert (out["present"], out["column"], out["value"], out["count"]) == (True, "capacity", -2, 10)
    assert out["negative_returns_not_sentinels"] == {"ticket_use": 5}        # not counted as a sentinel
    assert check_sentinel_value(raw, params(sentinel_min_count=50))["present"] is False


def test_duplicate_rows_count_extra_copies():
    raw = make_raw()
    assert check_duplicate_rows(raw) == {"present": False, "count": None}
    dup = pd.concat([raw, raw.iloc[:3], raw.iloc[:1]], ignore_index=True)
    assert check_duplicate_rows(dup) == {"present": True, "count": 4}


def _stuck_frame(days):
    base = pd.date_range("2018-09-01", periods=30, freq="D")
    rows = []
    for i, d in enumerate(base):
        for cin in (1, 2):
            stuck = cin == 2 and i < days
            for film in (1, 2):
                rows.append({"film_code": film, "cinema_code": cin, "date": d.strftime("%Y-%m-%d"),
                             "occu_perc": 0.0 if stuck else float((i * 3 + film * 7 + cin) % 60 + 1),
                             "ticket_price": 80000.0 if cin == 1 else 70000.0 + i})
    return pd.DataFrame(rows)


def test_stuck_sensor_present_and_fixed_price_runs_benign():
    out = check_stuck_sensor(_stuck_frame(15), PARAMS)
    assert out["present"] and out["column"] == "occu_perc" and out["cinema_code"] == 2
    assert (out["start_date"], out["end_date"], out["length_days"]) == ("2018-09-01", "2018-09-15", 15)
    assert out["benign_runs"]["ticket_price"]["n_runs"] >= 1                 # fixed price list of cinema 1


def test_stuck_sensor_absent_for_short_run():
    assert check_stuck_sensor(_stuck_frame(13), PARAMS)["present"] is False


def _target_frame(tail):
    y = np.concatenate([np.random.default_rng(0).uniform(0, 100, 3000), tail])
    return pd.DataFrame({"occu_perc": y})


def test_target_typos_present_only_for_a_separated_high_cluster():
    out = check_target_typos(_target_frame([450.0, 480.0, 500.0, 520.0, 800.0]), PARAMS)
    assert out["present"] is True and out["count"] >= 1 and out["largest_gap_in_tail"] >= 20
    cont = check_target_typos(_target_frame(np.linspace(100.5, 112, 40)), PARAMS)   # continuous over-sales
    assert cont["present"] is False and cont["n_over_100"] == 40
    assert cont["count"] is None


def test_spelling_variants_present_and_absent():
    raw = make_raw()
    assert check_spelling_variants(raw, PARAMS)["present"] is False                    # date string ignored
    raw["hall"] = ["Grand Hall", "grand hall", "Small"] * 20
    out = check_spelling_variants(raw, PARAMS)
    assert out["present"] and out["column"] == "hall" and out["true_levels"] == 2
    raw["hall"] = ["Grand Hall", "Small", "Small"] * 20
    assert check_spelling_variants(raw, PARAMS)["present"] is False


def test_run_all_checks_feeds_build_findings():
    issues = run_all_checks(make_raw(), PARAMS)
    assert set(issues) == set(ISSUE_KEYS)
    findings = build_findings("g", "p", issues, {}, {})
    assert findings["data_issues"]["leaking_column"] == {"present": True, "column": "capacity"}
    assert findings["data_issues"]["duplicate_rows"] == {"present": False, "count": None}
