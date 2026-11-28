import io

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from showtime.estimators import (LagBaselineRegressor, ResidualRegressor, anchor_from_frame, make_hist_gb,
                                 make_lightgbm, make_ridge)
from showtime.features import FEATURE_COLUMNS
from tests.synth import make_feature_frame

LGB = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5, "learning_rate": 0.1}


@pytest.fixture(scope="module")
def data():
    df = make_feature_frame(300, seed=1)
    return df[FEATURE_COLUMNS], df["occu_perc"]


FACTORIES = {
    "lightgbm": lambda **kw: make_lightgbm(LGB, 0, **kw),
    "hist_gb": lambda **kw: make_hist_gb({"max_iter": 20}, 0, **kw),
    "ridge": lambda **kw: make_ridge({"alpha": 1.0}, **kw),
}


def _joblib_roundtrip(est):
    buf = io.BytesIO()
    joblib.dump(est, buf)
    buf.seek(0)
    return joblib.load(buf)


@pytest.mark.parametrize("name", FACTORIES)
@pytest.mark.parametrize("residual", [False, True])
def test_fit_predict_clip_and_pickle(name, residual, data):
    X, y = data
    est = FACTORIES[name](residual=residual).fit(X, y)
    pred = est.predict(X)
    assert pred.shape == (len(X),) and np.isfinite(pred).all()
    assert pred.min() >= 0 and pred.max() <= 100
    for loaded in (_joblib_roundtrip(est), cloudpickle.loads(cloudpickle.dumps(est))):
        np.testing.assert_allclose(loaded.predict(X), pred)
    clone(est)                                   # cloneable


def test_predictions_are_clipped_for_extreme_targets(data):
    X, _ = data
    est = make_ridge({"alpha": 0.01}).fit(X, np.where(np.arange(len(X)) % 2 == 0, 100.0, 0.0) * 5)
    p = est.predict(X)
    assert p.min() >= 0 and p.max() <= 100


@pytest.mark.parametrize("name", FACTORIES)
def test_nan_input_is_accepted(name, data):
    X, y = data
    est = FACTORIES[name]().fit(X, y)
    Xn = X.head(10).copy()
    Xn[:] = np.nan
    assert np.isfinite(est.predict(Xn)).all()


@pytest.mark.parametrize("name", FACTORIES)
@pytest.mark.parametrize("residual", [False, True])
def test_drop_columns_ignores_planned_shows(name, residual, data):
    X, y = data
    est = FACTORIES[name](drop_columns=("planned_shows",), residual=residual).fit(X, y)
    X2 = X.copy()
    X2["planned_shows"] = X2["planned_shows"] + 40       # must not matter
    np.testing.assert_allclose(est.predict(X), est.predict(X2))
    assert "planned_shows" not in est.columns_


def test_full_model_does_use_planned_shows():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.uniform(0, 1, 300) for c in FEATURE_COLUMNS})
    y = 10 + 5 * X["planned_shows"]
    est = make_ridge({"alpha": 1e-6}).fit(X, y)
    X2 = X.assign(planned_shows=X["planned_shows"] + 3)
    assert not np.allclose(est.predict(X), est.predict(X2))


def test_missing_feature_column_is_an_error(data):
    X, y = data
    est = FACTORIES["ridge"]().fit(X, y)
    with pytest.raises(ValueError):
        est.predict(X.drop(columns=["pair_last"]))


def test_column_order_does_not_matter(data):
    X, y = data
    est = FACTORIES["lightgbm"]().fit(X, y)
    np.testing.assert_allclose(est.predict(X), est.predict(X[X.columns[::-1]]))


def _rows(**kw):
    base = {c: np.nan for c in FEATURE_COLUMNS}
    return {**base, **kw}


def test_anchor_fallback_chain():
    X = pd.DataFrame([
        _rows(pair_last=10.0, cin_day_last=20.0, cin_occ_28d=30.0),
        _rows(cin_day_last=20.0, cin_occ_28d=30.0),
        _rows(cin_occ_28d=30.0),
        _rows(),
    ])
    np.testing.assert_allclose(anchor_from_frame(X, 99.0), [10.0, 20.0, 30.0, 99.0])


def test_lag_baseline_regressor_fallback_to_fitted_global_median():
    X = pd.DataFrame([_rows(pair_last=10.0, cin_day_last=20.0), _rows(cin_day_last=20.0),
                      _rows(cin_occ_28d=30.0), _rows()])
    est = LagBaselineRegressor().fit(X, [1.0, 2.0, 3.0, 50.0])  # median of y = 2.5
    assert est.global_median_ == 2.5
    np.testing.assert_allclose(est.predict(X), [10.0, 20.0, 30.0, 2.5])


def test_lag_baseline_clips():
    X = pd.DataFrame([_rows(pair_last=140.0), _rows(pair_last=-5.0)])
    est = LagBaselineRegressor().fit(X, [1.0, 2.0])
    np.testing.assert_allclose(est.predict(X), [100.0, 0.0])


def test_residual_regressor_learns_offset_from_anchor():
    n = 200
    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.uniform(0, 1, n) for c in FEATURE_COLUMNS})
    X["pair_last"] = rng.uniform(10, 60, n)
    y = X["pair_last"] + 7.0                                   # constant residual of +7
    est = ResidualRegressor(make_ridge({"alpha": 1e-6}).estimator).fit(X, y)
    np.testing.assert_allclose(est.predict(X), np.clip(y, 0, 100), atol=1e-3)


def test_residual_with_nan_anchor_uses_global_median():
    X = pd.DataFrame([_rows(), _rows()])
    est = ResidualRegressor(make_ridge({"alpha": 1.0}).estimator).fit(X, [10.0, 30.0])
    assert est.global_median_ == 20.0
    assert np.isfinite(est.predict(X)).all()
