"""metrics.py: hand-computed cases, agreement with scikit-learn, boundaries, zero division, evidence strength, latency."""
import math

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

import metrics as K

LABELS = ["Low (<10%)", "Medium (10-30%)", "High (30-60%)", "Very high (60%+)"]


def _random_pair(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    actual = np.clip(rng.gamma(1.2, 16.0, n), 0, 100)
    predicted = np.clip(actual * rng.uniform(0.4, 1.3, n) + rng.normal(0, 8, n), 0, 100)
    return actual, predicted


# ---------------------------------------------------------------- bands
def test_default_labels_and_to_band_boundaries():
    assert K.default_labels(K.DEFAULT_EDGES) == LABELS
    s = K.to_band([0, 9.99, 10, 29.9, 30, 59.9, 60, 100], K.DEFAULT_EDGES)
    assert s.astype(str).tolist() == [LABELS[0], LABELS[0], LABELS[1], LABELS[1], LABELS[2], LABELS[2], LABELS[3], LABELS[3]]
    assert list(s.cat.categories) == LABELS


def test_to_band_custom_edges_and_labels_and_errors():
    s = K.to_band([1, 50], [20], ["small", "big"])
    assert s.astype(str).tolist() == ["small", "big"]
    assert K.default_labels([20, 50]) == ["Low (<20%)", "Medium (20-50%)", "High (50%+)"]
    with pytest.raises(ValueError):
        K.to_band([1], [30, 10])                       # not increasing
    with pytest.raises(ValueError):
        K.to_band([1], [10, 30], ["a", "b"])           # wrong number of labels
    with pytest.raises(ValueError):
        K.to_band([1], [0.0, 30])                      # edge at 0


def test_band_report_hand_computed():
    actual = [5, 15, 15, 40, 70, 70]
    predicted = [5, 12, 35, 45, 20, 80]
    r = K.classification_report_bands(actual, predicted)
    expect = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, 1, 0, 1]])
    assert r["confusion"].to_numpy().tolist() == expect.tolist()
    assert list(r["confusion"].columns) == LABELS and list(r["confusion"].index) == LABELS
    assert r["accuracy"] == pytest.approx(4 / 6)
    pb = r["per_band"]
    assert pb["precision"].tolist() == pytest.approx([1.0, 0.5, 0.5, 1.0])
    assert pb["recall"].tolist() == pytest.approx([1.0, 0.5, 1.0, 0.5])
    assert pb["support"].tolist() == [1, 2, 1, 2]
    assert r["macro"]["precision"] == pytest.approx(0.75)
    assert r["weighted"]["recall"] == pytest.approx((1 * 1 + 2 * 0.5 + 1 * 1 + 2 * 0.5) / 6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_band_report_equals_sklearn(seed):
    a, p = _random_pair(seed=seed)
    r = K.classification_report_bands(a, p)
    ya, yp = np.digitize(a, K.DEFAULT_EDGES), np.digitize(p, K.DEFAULT_EDGES)
    assert r["accuracy"] == pytest.approx(skm.accuracy_score(ya, yp))
    assert r["confusion"].to_numpy().tolist() == skm.confusion_matrix(ya, yp, labels=[0, 1, 2, 3]).tolist()
    prec, rec, f1, sup = skm.precision_recall_fscore_support(ya, yp, labels=[0, 1, 2, 3], zero_division=0)
    assert r["per_band"]["precision"].to_numpy() == pytest.approx(prec)
    assert r["per_band"]["recall"].to_numpy() == pytest.approx(rec)
    assert r["per_band"]["f1"].to_numpy() == pytest.approx(f1)
    assert r["per_band"]["support"].tolist() == sup.tolist()
    for avg, key in (("macro", "macro"), ("weighted", "weighted")):
        p_, r_, f_, _ = skm.precision_recall_fscore_support(ya, yp, labels=[0, 1, 2, 3], average=avg, zero_division=0)
        assert r[key]["precision"] == pytest.approx(p_) and r[key]["recall"] == pytest.approx(r_) and r[key]["f1"] == pytest.approx(f_)


def test_band_report_with_custom_edges_and_an_empty_band():
    a, p = [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]            # everything in the lowest of 3 bands
    r = K.classification_report_bands(a, p, edges=[10, 50])
    assert r["accuracy"] == 1.0 and r["per_band"]["support"].tolist() == [3, 0, 0]
    assert r["per_band"]["precision"].tolist() == [1.0, 0.0, 0.0]          # zero division -> 0.0
    assert r["macro"]["f1"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------- binary
def test_binary_busy_hand_computed_and_sklearn():
    actual = np.array([10, 29.9, 30, 31, 80, 5, 45, 60])
    predicted = np.array([35, 10, 30, 20, 90, 5, 28, 61])
    r = K.binary_report(actual, predicted, 30, "busy")
    # pairs: (10,35) FP, (29.9,10) TN, (30,30) TP, (31,20) FN, (80,90) TP, (5,5) TN, (45,28) FN, (60,61) TP
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (3, 1, 2, 2)
    assert r["precision"] == pytest.approx(3 / 4) and r["recall"] == pytest.approx(3 / 5) and r["f1"] == pytest.approx(2 * 0.75 * 0.6 / 1.35)
    assert r["accuracy"] == pytest.approx(5 / 8) and r["support"] == 5
    ya, yp = actual >= 30, predicted >= 30
    assert r["precision"] == pytest.approx(skm.precision_score(ya, yp)) and r["recall"] == pytest.approx(skm.recall_score(ya, yp))
    assert r["f1"] == pytest.approx(skm.f1_score(ya, yp)) and r["accuracy"] == pytest.approx(skm.accuracy_score(ya, yp))


def test_binary_empty_uses_strictly_below_and_default_thresholds():
    actual = np.array([0, 4.9, 5, 5.1, 50])
    predicted = np.array([3, 5, 2, 20, 1])
    r = K.binary_report(actual, predicted, positive="empty")                   # default E = 5
    assert r["threshold"] == 5.0 and "< 5%" in r["definition"]
    # empty actual: 0, 4.9 ; empty predicted: 3, 2, 1
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 2, 1, 1)
    assert K.binary_report(actual, predicted)["threshold"] == 30.0              # default positive = busy, T = 30


def test_binary_random_equals_sklearn_for_both_classes():
    a, p = _random_pair(seed=4)
    for pos, thr, ya, yp in (("busy", 25.0, a >= 25, p >= 25), ("empty", 8.0, a < 8, p < 8)):
        r = K.binary_report(a, p, thr, pos)
        assert r["precision"] == pytest.approx(skm.precision_score(ya, yp, zero_division=0))
        assert r["recall"] == pytest.approx(skm.recall_score(ya, yp, zero_division=0))
        assert r["f1"] == pytest.approx(skm.f1_score(ya, yp, zero_division=0))
        assert r["accuracy"] == pytest.approx(skm.accuracy_score(ya, yp))
        assert r["tp"] + r["fp"] + r["fn"] + r["tn"] == len(a)


def test_binary_zero_division_is_zero_not_nan():
    r = K.binary_report([50, 60], [1, 2], 30, "busy")                         # nothing predicted busy
    assert (r["precision"], r["recall"], r["f1"]) == (0.0, 0.0, 0.0) and r["tp"] == 0 and r["fn"] == 2
    r = K.binary_report([1, 2], [50, 60], 30, "busy")                         # nothing actually busy
    assert (r["precision"], r["recall"], r["f1"]) == (0.0, 0.0, 0.0) and r["fp"] == 2
    r = K.binary_report([], [], 30, "busy")
    assert r["accuracy"] == 0.0 and r["n"] == 0
    with pytest.raises(ValueError):
        K.binary_report([1], [1], 30, "full")


def test_inputs_must_match_and_be_finite():
    with pytest.raises(ValueError):
        K.classification_report_bands([1, 2], [1])
    with pytest.raises(ValueError):
        K.binary_report([1, np.nan], [1, 2])


# ---------------------------------------------------------------- regression
def test_regression_report_hand_computed_and_sklearn():
    r = K.regression_report([10, 20, 30, 40], [12, 18, 30, 50])
    assert r["mae"] == pytest.approx(3.5) and r["median_ae"] == pytest.approx(2.0) and r["bias"] == pytest.approx(2.5)
    assert r["rmse"] == pytest.approx(math.sqrt((4 + 4 + 0 + 100) / 4))
    assert r["within_2"] == 0.75 and r["within_5"] == 0.75 and r["within_10"] == 1.0 and r["within_20"] == 1.0
    a, p = _random_pair(seed=9)
    r = K.regression_report(a, p)
    assert r["mae"] == pytest.approx(skm.mean_absolute_error(a, p)) and r["r2"] == pytest.approx(skm.r2_score(a, p))
    assert r["rmse"] == pytest.approx(math.sqrt(skm.mean_squared_error(a, p))) and r["median_ae"] == pytest.approx(skm.median_absolute_error(a, p))
    assert r["within_5"] == pytest.approx((np.abs(a - p) <= 5).mean())


def test_regression_constant_actual_gives_nan_r2_and_empty_is_nan():
    assert math.isnan(K.regression_report([5, 5, 5], [4, 5, 6])["r2"])
    assert math.isnan(K.regression_report([], [])["mae"])


# ---------------------------------------------------------------- sure / unsure / wrong
def test_certainty_categories_exact_boundaries():
    actual = np.array([50.0] * 7)
    predicted = np.array([50.0, 55.0, 55.5, 60.0, 60.5, 45.0, 39.0])           # errors 0, 5, 5.5, 10, 10.5, -5, -11
    c = K.certainty_categories(actual, predicted)
    assert c.astype(str).tolist() == ["Sure", "Sure", "Unsure", "Unsure", "Wrong", "Sure", "Wrong"]
    c2 = K.certainty_categories(actual, predicted, sure_max=2, unsure_max=5.5)
    assert c2.astype(str).tolist() == ["Sure", "Unsure", "Unsure", "Wrong", "Wrong", "Unsure", "Wrong"]
    assert list(c.cat.categories) == ["Sure", "Unsure", "Wrong"]


def test_certainty_limits_validated_and_zero_limits_work():
    with pytest.raises(ValueError):
        K.certainty_categories([1], [1], sure_max=10, unsure_max=5)
    c = K.certainty_categories([10, 10], [10, 10.5], sure_max=0, unsure_max=0)
    assert c.astype(str).tolist() == ["Sure", "Wrong"]


# ---------------------------------------------------------------- evidence strength
def test_evidence_strength_rules():
    df = pd.DataFrame({"hist_segment": ["warm_pair", "warm_pair", "warm_pair", "warm_pair", "warm_film_cold_pair", "cold_film", "cold_film"],
                       "pair_last_age": [0, 7, 7.5, np.nan, np.nan, np.nan, 3]})
    assert K.evidence_strength(df).astype(str).tolist() == ["Strong", "Strong", "Medium", "Medium", "Medium", "Weak", "Weak"]
    assert K.evidence_strength(df, strong_max_age=3).astype(str).tolist() == ["Strong", "Medium", "Medium", "Medium", "Medium", "Weak", "Weak"]
    assert K.evidence_strength(df.drop(columns="pair_last_age")).astype(str).tolist() == ["Medium"] * 4 + ["Medium", "Weak", "Weak"]


def _frame():
    """Strong rows are always sure, Medium unsure, Weak wrong: the table must show exactly that (it is computed, not assumed)."""
    rows = []
    for seg, age, err, n in (("warm_pair", 2, 1.0, 6), ("warm_pair", 20, 7.0, 3), ("warm_film_cold_pair", np.nan, 8.0, 2), ("cold_film", np.nan, 30.0, 4)):
        for i in range(n):
            rows.append({"actual": 40.0 + i, "predicted": 40.0 + i + err, "hist_segment": seg, "pair_last_age": age})
    return pd.DataFrame(rows)


def test_category_table_is_computed_from_the_data():
    df = _frame()
    t = K.category_table(df)
    assert t["overall"]["count"].to_dict() == {"Sure": 6, "Unsure": 5, "Wrong": 4}
    assert t["overall"]["share"].sum() == pytest.approx(1.0)
    ev = t["by_evidence"]
    assert list(ev.index) == ["Strong", "Medium", "Weak"]
    assert ev.loc["Strong", ["Sure", "Unsure", "Wrong"]].tolist() == [6, 0, 0]
    assert ev.loc["Medium", ["Sure", "Unsure", "Wrong"]].tolist() == [0, 5, 0]
    assert ev.loc["Weak", ["Sure", "Unsure", "Wrong"]].tolist() == [0, 0, 4]
    assert ev.loc["Strong", "Sure %"] == 100.0 and ev["n"].sum() == len(df)
    seg = t["by_segment"]
    assert seg.loc["warm_pair", ["Sure", "Unsure", "Wrong"]].tolist() == [6, 3, 0] and seg["n"].sum() == len(df)
    assert t["by_band"]["n"].sum() == len(df)
    # a different evidence rule changes the cross-tab: it is not hard-wired
    t2 = K.category_table(df, strong_max_age=100)
    assert t2["by_evidence"].loc["Strong", "n"] == 9 and t2["by_evidence"].loc["Medium", "n"] == 2
    # a different limit changes the counts
    t3 = K.category_table(df, sure_max=8, unsure_max=20)
    assert t3["overall"]["count"].to_dict() == {"Sure": 11, "Unsure": 0, "Wrong": 4}


def test_category_table_by_actual_band_uses_the_real_level():
    df = pd.DataFrame({"actual": [5.0, 5.0, 50.0, 90.0], "predicted": [6.0, 30.0, 49.0, 20.0],
                       "hist_segment": ["warm_pair"] * 4, "pair_last_age": [1] * 4})
    t = K.category_table(df)["by_band"]
    assert t.loc[LABELS[0], ["Sure", "Wrong"]].tolist() == [1, 1] and t.loc[LABELS[2], "Sure"] == 1 and t.loc[LABELS[3], "Wrong"] == 1
    assert t.loc[LABELS[1], "n"] == 0 and math.isnan(t.loc[LABELS[1], "Sure %"])


# ---------------------------------------------------------------- latency
def test_measure_latency_returns_ordered_finite_numbers_and_does_not_mutate():
    q = pd.DataFrame({"cinema_code": np.arange(20), "film_code": 1.0, "date": pd.Timestamp("2018-05-01"), "planned_shows": 3})
    before = q.copy()
    seen = []

    def fn(one):
        seen.append(len(one))
        one.loc[:, "planned_shows"] = 99                    # a careless fn may modify what it is given
        return float(np.sum(np.arange(2000)))

    r = K.measure_latency(fn, q, n=50, seed=3)
    assert seen == [1] * 50 and r["n"] == 50
    assert all(math.isfinite(r[k]) and r[k] >= 0 for k in ("p50_ms", "p95_ms", "mean_ms", "max_ms"))
    assert r["p50_ms"] <= r["p95_ms"] <= r["max_ms"] and r["mean_ms"] <= r["max_ms"]
    assert "network" in r["note"] and "in-process" in r["note"].lower()
    pd.testing.assert_frame_equal(q, before)
    assert K.measure_latency(fn, q, n=50, seed=3)["n"] == 50
    with pytest.raises(ValueError):
        K.measure_latency(fn, q.iloc[0:0], n=5)


def test_batch_throughput_reports_rows_per_second():
    q = pd.DataFrame({"x": range(1000)})
    r = K.batch_throughput(lambda d: d["x"].sum(), q)
    assert r["rows"] == 1000 and r["rows_per_second"] > 0 and r["seconds"] > 0 and "network" in r["note"]


# ---------------------------------------------------------------- the panel dict
def test_full_metrics_panel_collects_everything_and_validates():
    df = _frame()
    P = K.full_metrics_panel(df, {"sure_max": 8, "unsure_max": 20, "busy_threshold": 45})
    assert P["n"] == len(df) and set(P) >= {"bands", "busy", "empty", "regression", "categories", "params"}
    assert P["busy"]["threshold"] == 45 and P["empty"]["threshold"] == K.DEFAULT_EMPTY
    assert P["categories"]["overall"]["count"].sum() == len(df)
    assert P["regression"]["mae"] == pytest.approx(K.regression_report(df["actual"], df["predicted"])["mae"])
    for bad in ({"edges": (30, 10, 60)}, {"sure_max": 10, "unsure_max": 5}, {"busy_threshold": 0}, {"empty_threshold": 150}):
        assert K.validate_params(bad)
        with pytest.raises(ValueError):
            K.full_metrics_panel(df, bad)
    assert K.validate_params({}) == []
