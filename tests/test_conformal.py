import numpy as np
import pytest

from showtime.conformal import MondrianConformal, conformal_quantile, coverage_report


def test_finite_sample_quantile_by_hand():
    assert conformal_quantile(np.arange(1, 10.0), 0.2) == 8.0         # n = 9: k = ceil(10 * 0.8) = 8
    assert conformal_quantile(np.arange(1, 10.0), 0.1) == 9.0         # k = ceil(10 * 0.9) = 9
    assert conformal_quantile(np.arange(1, 20.0), 0.1) == 18.0        # n = 19: k = ceil(20 * 0.9) = 18 (no float noise)
    assert conformal_quantile(np.arange(1, 100.0), 0.2) == 80.0       # n = 99: k = ceil(100 * 0.8) = 80
    assert conformal_quantile(np.arange(1, 11.0), 0.1) == 10.0        # n = 10: k = ceil(11 * 0.9) = ceil(9.9) = 10
    assert conformal_quantile(np.arange(1, 4.0), 0.1) == 3.0          # n = 3: k = 4 > n, capped at the maximum
    assert conformal_quantile(np.array([5.0, 1.0, 3.0]), 0.5) == 3.0  # unsorted; k = ceil(4 * 0.5) = 2 -> 2nd smallest
    assert np.isnan(conformal_quantile(np.array([]), 0.2))


def test_coverage_report_by_hand():
    cal_pred = np.full(30, 50.0)
    cal_y = 50.0 + np.arange(1, 31)                                    # residuals 1..30, n = 30
    cc = MondrianConformal(30, 3).fit(cal_pred, cal_y, ["seg"] * 30, [0.2])
    assert cc.table_[0.2]["global"] == 25.0                            # k = ceil(31 * 0.8) = ceil(24.8) = 25
    lo, hi = cc.interval(np.array([50.0]), ["seg"], 0.2)
    assert (lo[0], hi[0]) == (25.0, 75.0)
    rep = coverage_report(cc, np.array([50.0, 50.0, 50.0]), np.array([50.0, 70.0, 76.0]), ["seg"] * 3, 0.2)
    assert rep["nominal"] == 0.8
    assert rep["overall"] == {"n": 3, "coverage": pytest.approx(2 / 3), "mean_width": 50.0}
    assert rep["by_hist_segment"]["seg"]["n"] == 3
    assert rep["by_level_bin"]["30-60"] == {"n": 1, "coverage": 1.0, "mean_width": 50.0}
    assert rep["by_level_bin"]["60-100"]["coverage"] == 0.5 and rep["by_level_bin"]["0-10"]["n"] == 0


def test_interval_is_clipped_and_ordered():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0, 100, 500)
    y = np.clip(pred + rng.normal(0, 15, 500), 0, 100)
    cc = MondrianConformal(30, 3).fit(pred, y, rng.choice(["a", "b"], 500), [0.2, 0.1])
    test_pred = np.array([0.0, 1.0, 50.0, 99.0, 100.0])
    for alpha in (0.2, 0.1):
        lo, hi = cc.interval(test_pred, ["a"] * 5, alpha)
        assert (lo >= 0).all() and (hi <= 100).all() and (lo <= test_pred).all() and (test_pred <= hi).all()
    lo8, hi8 = cc.interval(test_pred, ["a"] * 5, 0.2)
    lo9, hi9 = cc.interval(test_pred, ["a"] * 5, 0.1)
    assert (lo9 <= lo8).all() and (hi8 <= hi9).all()
    with pytest.raises(ValueError):
        cc.interval(test_pred, ["a"] * 5, 0.5)


def test_empirical_coverage_close_to_nominal_with_unequal_noise():
    rng = np.random.default_rng(1)

    def draw(n):
        seg = rng.choice(["cold_film", "warm_film_cold_pair", "warm_pair"], n, p=[0.2, 0.3, 0.5])
        pred = rng.uniform(10, 60, n)
        scale = np.where(seg == "cold_film", 9.0, np.where(seg == "warm_film_cold_pair", 6.0, 3.0))
        y = pred + rng.standard_t(5, n) * scale
        return pred, y, seg

    cc = MondrianConformal(30, 3).fit(*draw(6000), [0.2, 0.1])
    pred, y, seg = draw(30000)
    for alpha in (0.2, 0.1):
        rep = coverage_report(cc, pred, y, seg, alpha)
        assert abs(rep["overall"]["coverage"] - (1 - alpha)) < 0.015
        for s, block in rep["by_hist_segment"].items():                 # Mondrian: also valid inside each segment
            assert abs(block["coverage"] - (1 - alpha)) < 0.03, s
    wide = coverage_report(cc, pred, y, seg, 0.1)["by_hist_segment"]
    assert wide["cold_film"]["mean_width"] > wide["warm_pair"]["mean_width"]


def test_small_groups_merge_into_segment_then_global():
    def block(seg, n, resid_by_third):
        pred = np.linspace(0, 90, n)
        third = np.minimum((np.arange(n) * 3) // n, 2)
        return pred, pred + np.asarray(resid_by_third, dtype=float)[third], [seg] * n

    parts = [block("big", 300, [1, 2, 3]), block("mid", 60, [5, 5, 5]), block("tiny", 10, [50, 50, 50])]
    pred = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    seg = np.concatenate([p[2] for p in parts])
    cc = MondrianConformal(30, 3).fit(pred, y, seg, [0.2])
    t = cc.table_[0.2]
    sources = {g: s for g, s in t["source"].items()}
    assert all(s == "group" for g, s in sources.items() if g.startswith("big"))            # >= 30 rows: own quantile
    assert all(s == "segment" for g, s in sources.items() if g.startswith("mid"))          # 60 rows split in groups of ~20
    assert all(s == "global" for g, s in sources.items() if g.startswith("tiny"))          # only 10 rows in the segment
    assert t["segment"]["tiny"] == t["global"] == conformal_quantile(np.abs(y - pred), 0.2)
    assert t["segment"]["mid"] == 5.0
    np.testing.assert_allclose(cc.halfwidth(np.array([10.0, 45.0, 80.0]), ["mid"] * 3, 0.2), 5.0)
    assert (cc.halfwidth(np.array([10.0, 45.0, 80.0]), ["tiny"] * 3, 0.2) == t["global"]).all()
    assert (cc.halfwidth(np.array([10.0, 45.0, 80.0]), ["never_seen"] * 3, 0.2) == t["global"]).all()
    big_low = cc.halfwidth(np.array([1.0]), ["big"], 0.2)[0]
    big_high = cc.halfwidth(np.array([89.0]), ["big"], 0.2)[0]
    assert big_low < big_high                                                              # level groups differ in a big segment
    assert cc.describe()["n_calibration"] == 370 and len(cc.describe()["level_edges"]) == 2
