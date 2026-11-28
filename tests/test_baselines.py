import numpy as np
import pandas as pd

from showtime import baselines as bl

T = "occu_perc"


def _train():
    return pd.DataFrame({
        "cinema_code": [1, 1, 1, 2, 2, 3],
        "film_code": [10, 10, 11, 10, 11, 12],
        T: [10.0, 20.0, 30.0, 40.0, 60.0, 90.0],
    })


def _query():
    return pd.DataFrame({
        "cinema_code": [1, 2, 9, 1],
        "film_code": [10, 11, 10, 99],
        "pair_last": [5.0, np.nan, np.nan, np.nan],
        "cin_day_last": [7.0, 8.0, np.nan, np.nan],
    })


def test_global_median():
    np.testing.assert_allclose(bl.global_median(_train(), _query(), T), [35.0] * 4)


def test_cinema_median_with_unseen_cinema_fallback():
    np.testing.assert_allclose(bl.cinema_median(_train(), _query(), T), [20.0, 50.0, 35.0, 20.0])


def test_film_median_with_unseen_film_fallback():
    # film 10 -> median(10, 20, 40) = 20; film 11 -> median(30, 60) = 45; film 99 unseen -> global 35
    np.testing.assert_allclose(bl.film_median(_train(), _query(), T), [20.0, 45.0, 20.0, 35.0])


def test_pair_last_then_cinema_median():
    np.testing.assert_allclose(bl.pair_last_cinema_median(_train(), _query(), T), [5.0, 50.0, 35.0, 20.0])


def test_baseline_e_chain():
    # pair_last -> cin_day_last -> cinema median -> global median
    np.testing.assert_allclose(bl.baseline_e(_train(), _query(), T), [5.0, 8.0, 35.0, 20.0])


def test_predict_baselines_returns_all_five_and_uses_train_labels_only():
    preds = bl.predict_baselines(_train(), _query(), T)
    assert set(preds) == {"global_median", "cinema_median", "film_median", "pair_last_cinema_median", "baseline_e"}
    assert all(len(p) == 4 for p in preds.values())
    shifted = _train().assign(**{T: _train()[T] + 1000})          # labels drive the fitted part
    assert not np.allclose(bl.predict_baselines(shifted, _query(), T)["global_median"], preds["global_median"])
