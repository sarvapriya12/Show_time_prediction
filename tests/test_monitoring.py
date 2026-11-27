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
