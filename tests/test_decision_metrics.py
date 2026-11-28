import numpy as np
import pandas as pd
import pytest

from showtime import decision_metrics as dm


def _two_dates():
    d1, d2 = pd.Timestamp("2018-09-01"), pd.Timestamp("2018-09-02")
    dates = [d1] * 10 + [d2] * 5
    score = np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1] + [5, 4, 3, 2, 1], dtype=float)
    busy = np.array([1, 0, 1] + [0] * 7 + [0, 1, 0, 0, 1], dtype=bool)
    empty = np.array([0] * 9 + [1] + [0, 0, 0, 1, 0], dtype=bool)          # d1: the score-1 row; d2: the score-2 row
    return np.array(dates), score, busy, empty


def test_precision_recall_at_top_per_date_hand_computed():
    dates, score, busy, _ = _two_dates()
    r = dm.precision_recall_at_top(dates, score, busy, 0.10)
    # d1: ceil(0.1 * 10) = 1 row (score 10, busy: hit); d2: ceil(0.1 * 5) = 1 row (score 5, not busy)
    assert (r["n_selected"], r["n_hits"], r["n_positive"]) == (2, 1, 4)
    assert r["precision"] == 0.5 and r["recall"] == 0.25


def test_top_k_is_per_date_not_global_and_ignores_row_order():
    dates, score, busy, _ = _two_dates()
    perm = np.random.default_rng(0).permutation(len(score))
    a = dm.precision_recall_at_top(dates, score, busy, 0.4)
    b = dm.precision_recall_at_top(dates[perm], score[perm], busy[perm], 0.4)
    assert a == b
    assert a["n_selected"] == 4 + 2                                          # ceil(4.0) + ceil(2.0)
    assert a["n_hits"] == 3 and a["recall"] == 0.75 and a["precision"] == 0.5   # d1: rows 0 and 2; d2: the score-4 row


def test_empty_recall_at_bottom_hand_computed():
    dates, score, _, empty = _two_dates()
    r = dm.empty_recall_at_bottom(dates, score, empty, 0.20)
    # d1 bottom ceil(2.0) = 2 rows (scores 1, 2) -> contains the score-1 empty; d2 bottom ceil(1.0) = 1 row (score 1, not empty)
    assert (r["n_selected"], r["n_hits"], r["n_positive"]) == (3, 1, 2)
    assert r["recall"] == 0.5 and r["precision"] == pytest.approx(1 / 3)


def test_ceil_has_no_float_noise():
    assert dm._ceil_k(0.1, 30) == 3 and dm._ceil_k(0.2, 5) == 1 and dm._ceil_k(0.1, 31) == 4


def test_busy_auc_hand_computed():
    assert dm.busy_auc([0.1, 0.4, 0.35, 0.8], [False, False, True, True]) == 0.75
    assert dm.busy_auc([1, 2, 3], [False, False, True]) == 1.0
    assert dm.busy_auc([3, 2, 1], [False, False, True]) == 0.0
    assert np.isnan(dm.busy_auc([1, 2, 3], [True, True, True]))


def test_spearman_overall_and_within_cinema():
    x = np.arange(60, dtype=float)
    assert dm.spearman_overall(x, x ** 3) == pytest.approx(1.0)
    assert dm.spearman_overall(x, -x) == pytest.approx(-1.0)
    assert np.isnan(dm.spearman_overall(np.ones(5), np.arange(5)))
    cinemas = np.array([1] * 30 + [2] * 30 + [3] * 29)
    score = np.concatenate([np.arange(30), np.arange(30), np.arange(29)]).astype(float)
    y = np.concatenate([np.arange(30), -np.arange(30), np.arange(29)]).astype(float)
    r = dm.spearman_within_cinema(cinemas, score, y, 30)
    assert r["n_cinemas"] == 2 and r["mean"] == pytest.approx(0.0)           # cinema 3 has 29 rows: skipped; (+1 and -1)/2
    assert dm.spearman_within_cinema(cinemas, score, y, 29)["n_cinemas"] == 3


def test_calibration_deciles_hand_computed():
    pred = np.arange(1, 21, dtype=float)
    y = pred + 1.0
    rows = dm.calibration_deciles(pred, y)
    assert len(rows) == 10 and all(r["n"] == 2 for r in rows)
    assert rows[0] == {"decile": 1, "n": 2, "mean_pred": 1.5, "mean_actual": 2.5}
    assert rows[9]["mean_pred"] == 19.5 and rows[9]["mean_actual"] == 20.5
    hp = dm.hit_prob_calibration(np.linspace(0.05, 0.95, 20), np.array([0] * 18 + [1, 1], dtype=bool))
    assert hp[0]["observed_rate"] == 0.0 and hp[9]["observed_rate"] == 1.0 and hp[9]["n"] == 2


def test_bias_by_level_hand_computed():
    y = np.array([5.0, 20.0, 40.0, 80.0, 10.0, 60.0])
    p = np.array([10.0, 10.0, 50.0, 60.0, 10.0, 60.0])
    b = dm.bias_by_level(p, y)
    assert b["0-10"] == {"n": 1, "mae": 5.0, "bias": 5.0}
    assert b["10-30"] == {"n": 2, "mae": 5.0, "bias": -5.0}                 # y = 10 falls in the right-open 10-30 bin
    assert b["30-60"] == {"n": 1, "mae": 10.0, "bias": 10.0}
    assert b["60-100"] == {"n": 2, "mae": 10.0, "bias": -10.0}              # y = 60 falls in 60-100
    assert dm.bias_by_level(p[:1], y[:1])["60-100"]["n"] == 0


def test_compare_table_structure_and_thresholds():
    rng = np.random.default_rng(0)
    n = 600
    dates = np.repeat(pd.date_range("2018-06-01", periods=20), 30)
    cinemas = np.tile(np.arange(30), 20)
    y = np.clip(rng.gamma(2.0, 10.0, n), 0, 100)
    point = y + rng.normal(0, 5, n)
    prob = 1 / (1 + np.exp(-(point - 47) / 8))
    t = dm.compare({"v1_rule": y * 0 + y.mean(), "v3_point": point, "v3_hit_prob": prob}, y, dates, cinemas)
    assert set(t) == {"v1_rule", "v3_point", "v3_hit_prob"}
    assert t["v3_point"]["busy_auc"] > 0.9 and t["v1_rule"]["busy_auc"] == 0.5          # a constant score ranks nothing
    assert t["v3_hit_prob"]["kind"] == "probability" and "hit_prob_calibration" in t["v3_hit_prob"]
    assert t["v3_point"]["kind"] == "point" and set(t["v3_point"]["bias_by_level"]) == set(dm.LEVEL_LABELS)
    assert t["v3_point"]["mae"] == pytest.approx(np.abs(point - y).mean())
    assert t["v3_point"]["n_busy"] == int((y >= 46.79).sum()) and t["v3_point"]["n_empty"] == int((y <= 5).sum())
    assert t["v3_point"]["spearman_overall"] > 0.8
    assert t["v3_point"]["busy_at_top"]["recall"] > 0.2
