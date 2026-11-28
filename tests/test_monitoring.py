import numpy as np
import pandas as pd

from showtime.monitoring import decide, mae_by_group, psi


def test_psi_is_zero_for_same_data():
    x = np.random.default_rng(0).normal(size=1000)
    assert psi(x, x) < 1e-9


def test_psi_grows_when_distribution_shifts():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 2000)
    assert psi(base, rng.normal(0.1, 1, 2000)) < 0.1
    assert psi(base, rng.normal(3, 1, 2000)) > 1.0


def test_mae_by_group():
    y = pd.Series([10.0, 20.0, 30.0, 50.0])
    g = pd.Series(["a", "a", "b", "b"])
    assert mae_by_group(y, [12, 18, 30, 40], g) == {"a": 2.0, "b": 5.0}


def test_promotion_rule_needs_ten_percent():
    assert decide(10.0, 8.9, 0.10) == "promote"
    assert decide(10.0, 9.5, 0.10) == "keep"
    assert decide(10.0, 11.0, 0.10) == "keep"


# ----------------------------------------------------------------------------- P8 additions
import pytest

from showtime.monitoring import missing_rate_change, most_drifted


def test_decide_exactly_ten_percent_promotes_and_just_short_keeps():
    assert decide(100.0, 90.0, 0.10) == "promote"          # exactly 10% lower: the rule says <=
    assert decide(10.0, 9.0, 0.10) == "promote"
    assert decide(100.0, 90.01, 0.10) == "keep"


def test_decide_ci_guard_blocks_a_promote():
    assert decide(10.0, 8.0, 0.10, ci_low=-0.01) == "keep"   # big gain, but the CI includes 0
    assert decide(10.0, 8.0, 0.10, ci_low=0.0) == "keep"     # must be strictly > 0
    assert decide(10.0, 8.0, 0.10, ci_low=0.02) == "promote"
    assert decide(10.0, 9.5, 0.10, ci_low=0.5) == "keep"     # CI fine but the 10% threshold is missed


def test_decide_without_ci_keeps_old_behaviour():
    assert decide(10.0, 8.9, 0.10, ci_low=None) == "promote"
    assert decide(10.0, 8.9, 0.10) == "promote"
    assert decide(10.0, 9.5, 0.10, ci_low=None) == "keep"


def test_missing_rate_change():
    tr = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [np.nan, 1.0, 1.0, 1.0]})
    la = pd.DataFrame({"a": [np.nan, np.nan, 3.0, 4.0], "b": [1.0, 1.0, 1.0, 1.0]})
    ch = missing_rate_change(tr, la, ["a", "b"])
    assert ch == {"a": 0.5, "b": -0.25}


def test_most_drifted_picks_the_largest_psi():
    assert most_drifted({"a": 0.1, "b": 0.9, "c": 0.3}) == "b"
    assert most_drifted({"a": 0.5, "b": 0.5}) == "a"
    with pytest.raises(ValueError):
        most_drifted({})
