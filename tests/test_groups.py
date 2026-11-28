"""cinema_size_band: tertile edges fitted on train rows only."""
import numpy as np
import pandas as pd

from showtime.groups import cinema_seats_per_show, fit_size_band_edges, size_band


def rows(seats_by_cinema, n=6, occu=50.0):
    out = []
    for cin, seats in seats_by_cinema.items():
        for i in range(n):
            show = 1 + i % 3
            out.append({"cinema_code": cin, "show_time": show, "capacity": float(seats * show), "occu_perc": occu})
    return pd.DataFrame(out)


def test_cinema_seats_per_show_mode_ignores_low_occupancy_and_nan():
    df = rows({1: 100, 2: 200})
    extra = pd.DataFrame([
        {"cinema_code": 1, "show_time": 1, "capacity": 999.0, "occu_perc": 1.0},      # below 5 -> ignored
        {"cinema_code": 1, "show_time": 1, "capacity": np.nan, "occu_perc": 50.0},    # no capacity -> ignored
        {"cinema_code": 2, "show_time": 2, "capacity": 600.0, "occu_perc": 50.0},     # one vote for 300
    ])
    est = cinema_seats_per_show(pd.concat([df, extra], ignore_index=True))
    assert est.to_dict() == {1: 100.0, 2: 200.0}


def test_edges_are_fitted_on_the_rows_passed_in_only():
    train = rows({c: 100 + 10 * c for c in range(1, 10)})              # seats 110..190
    edges = fit_size_band_edges(train)
    assert np.allclose(edges, np.quantile(np.arange(110, 200, 10), [1 / 3, 2 / 3]))
    later = pd.concat([train, rows({c: 1000 + c for c in range(20, 40)})], ignore_index=True)
    assert fit_size_band_edges(later) != edges                           # adding rows moves the edges...
    assert fit_size_band_edges(train) == edges                           # ...so the caller must pass train only


def test_size_band_labels_and_unknown():
    edges = (140.0, 170.0)
    s = pd.Series([100.0, 140.0, 141.0, 170.0, 171.0, np.nan], index=list("abcdef"))
    out = size_band(s, edges)
    assert list(out) == ["small", "small", "medium", "medium", "large", "unknown"]
    assert list(out.index) == list("abcdef")


def test_unseen_cinema_in_train_is_unknown_and_tertiles_are_balanced():
    train = rows({c: 100 + 10 * c for c in range(1, 10)})
    edges = fit_size_band_edges(train)
    est = cinema_seats_per_show(train)
    bands = size_band(est, edges)
    assert bands.value_counts().to_dict() == {"small": 3, "medium": 3, "large": 3}
    new_cinemas = pd.Series({1: 150.0, 50: np.nan}).rename("x")
    mapped = size_band(new_cinemas.index.to_series().map(est), edges)
    assert mapped.loc[50] == "unknown" and mapped.loc[1] == "small"
