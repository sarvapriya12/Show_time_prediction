import io

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

from showtime.conformal import MondrianConformal
from showtime.features_v3 import FEATURE_COLUMNS_V3
from showtime.v3_models import AnchoredResidualRegressor, HitClassifier, V3Model
from tests.synth import make_v3_frame

LGB = {"n_estimators": 15, "num_leaves": 7, "min_child_samples": 5, "learning_rate": 0.1, "verbose": -1}


def _frame(pair_last, cin_day_last, cin_occ_28d, hier=None):
    n = len(pair_last)
    df = pd.DataFrame({"pair_last": pair_last, "cin_day_last": cin_day_last, "cin_occ_28d": cin_occ_28d,
                       "dow": np.arange(n, dtype=float)})
    if hier is not None:
        df["hier_prior"] = hier
    return df


def _roundtrip(obj):
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    buf.seek(0)
    return joblib.load(buf)


def test_chain_anchor_order_and_fitted_median():
    nan = np.nan
    X = _frame([10, nan, nan, nan], [20, 21, nan, nan], [30, 31, 32, nan])
    y = np.array([11.0, 12.0, 13.0, 14.0])
    est = AnchoredResidualRegressor(DummyRegressor(strategy="constant", constant=0.0), "chain").fit(X, y)
    assert est.global_median_ == 12.5
    np.testing.assert_allclose(est.predict(X), [10, 21, 32, 12.5])        # pair_last -> cin_day_last -> cin_occ_28d -> median


def test_residual_is_y_minus_anchor():
    X = _frame([10.0, 20.0, 30.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    y = np.array([15.0, 21.0, 40.0])                                       # y - anchor = 5, 1, 10 -> mean 16/3
    est = AnchoredResidualRegressor(DummyRegressor(strategy="mean"), "chain").fit(X, y)
    np.testing.assert_allclose(est.predict(X), np.array([10, 20, 30]) + 16 / 3)


def test_hier_anchor_uses_hier_prior_and_falls_back_to_chain_on_nan():
    nan = np.nan
    X = _frame([10, 10, nan], [20, 20, 20], [30, 30, 30], hier=[40.0, nan, 50.0])
    y = np.array([41.0, 11.0, 51.0])
    est = AnchoredResidualRegressor(DummyRegressor(strategy="constant", constant=0.0), "hier").fit(X, y)
    np.testing.assert_allclose(est.predict(X), [40, 10, 50])               # row 2: NaN hier -> pair_last; row 3 -> hier


def test_column_subset_reads_the_anchor_from_the_full_frame():
    rng = np.random.default_rng(0)
    X = _frame(rng.uniform(0, 50, 80), rng.uniform(0, 50, 80), rng.uniform(0, 50, 80), hier=rng.uniform(0, 50, 80))
    X["other"] = rng.normal(size=80)
    y = np.clip(X["hier_prior"] + rng.normal(0, 2, 80), 0, 100)
    for anchor in ("chain", "hier"):
        est = AnchoredResidualRegressor(Ridge(), anchor, ["dow"]).fit(X, y)   # anchor columns are NOT in `columns`
        assert est.base_.n_features_in_ == 1 and est.columns_ == ["dow"]
        assert est.predict(X).shape == (80,)
    with pytest.raises(ValueError, match="missing"):
        AnchoredResidualRegressor(Ridge(), "hier", ["dow"]).fit(X.drop(columns=["hier_prior"]), y)
    est = AnchoredResidualRegressor(Ridge(), "chain", ["dow"]).fit(X, y)
    with pytest.raises(ValueError, match="missing"):
        est.predict(X.drop(columns=["dow"]))
    with pytest.raises(ValueError, match="anchor"):
        AnchoredResidualRegressor(Ridge(), "nope", ["dow"]).fit(X, y)


def test_predictions_are_clipped_to_0_100():
    X = _frame([50.0, 50.0], [50.0, 50.0], [50.0, 50.0])
    est = AnchoredResidualRegressor(DummyRegressor(strategy="constant", constant=0.0), "chain").fit(X, np.array([50.0, 50.0]))
    est.base_ = DummyRegressor(strategy="constant", constant=500.0).fit(X[["dow"]], [0, 0])
    assert est.predict(X).max() == 100.0
    est.base_ = DummyRegressor(strategy="constant", constant=-500.0).fit(X[["dow"]], [0, 0])
    assert est.predict(X).min() == 0.0


@pytest.mark.parametrize("anchor", ["chain", "hier"])
def test_lightgbm_base_pickle_roundtrip_and_clone(anchor):
    df = make_v3_frame(300, seed=1)
    X, y = df[FEATURE_COLUMNS_V3], df["occu_perc"]
    est = AnchoredResidualRegressor(LGBMRegressor(objective="l1", random_state=0, **LGB), anchor, FEATURE_COLUMNS_V3[:10])
    est.fit(X, y)
    p = est.predict(X)
    assert ((p >= 0) & (p <= 100)).all()
    np.testing.assert_allclose(_roundtrip(est).predict(X), p)
    np.testing.assert_allclose(cloudpickle.loads(cloudpickle.dumps(est)).predict(X), p)
    np.testing.assert_allclose(clone(est).fit(X, y).predict(X), p)


def test_hit_classifier_threshold_probabilities_and_single_class():
    df = make_v3_frame(400, seed=2)
    X, y = df[FEATURE_COLUMNS_V3], df["occu_perc"]
    hit = HitClassifier({"n_estimators": 15, "num_leaves": 7, "min_child_samples": 5}, 30.0, FEATURE_COLUMNS_V3[:12]).fit(X, y)
    proba = hit.predict_proba(X)
    assert proba.shape == (400, 2) and np.allclose(proba.sum(axis=1), 1)
    p = hit.hit_probability(X)
    assert ((p > 0) & (p < 1)).all() and np.allclose(p, proba[:, 1])
    assert hit.clf_.classes_.tolist() == [0, 1]
    np.testing.assert_allclose(_roundtrip(hit).hit_probability(X), p)
    with pytest.raises(ValueError, match="single class"):
        HitClassifier({}, 1000.0, FEATURE_COLUMNS_V3[:3]).fit(X, y)


def _v3_model(df):
    X, y = df[FEATURE_COLUMNS_V3], df["occu_perc"]
    cols = FEATURE_COLUMNS_V3[:15]
    point = AnchoredResidualRegressor(LGBMRegressor(objective="l1", random_state=0, **LGB), "hier", cols).fit(X, y)
    hit = HitClassifier({"n_estimators": 15, "num_leaves": 7, "min_child_samples": 5}, 30.0, cols).fit(X, y)
    conf = MondrianConformal(30, 3).fit(point.predict(X), y, df["hist_segment"], [0.2, 0.1])
    return V3Model(point, hit, conf, cols, {"stage": "v3"}), X


def test_v3model_predict_full_shape_order_and_clipping():
    df = make_v3_frame(600, seed=3)
    model, X = _v3_model(df)
    np.testing.assert_allclose(model.predict(X), model.point.predict(X))      # drop-in
    full = model.predict_full(X, df["hist_segment"])
    assert list(full.columns) == ["prediction", "hit_probability", "lo_80", "hi_80", "lo_90", "hi_90"]
    assert len(full) == len(X) and full.index.equals(X.index)
    assert full.to_numpy().min() >= 0 and full[["prediction", "lo_80", "hi_80", "lo_90", "hi_90"]].to_numpy().max() <= 100
    assert (full["lo_90"] <= full["lo_80"]).all() and (full["lo_80"] <= full["prediction"]).all()
    assert (full["prediction"] <= full["hi_80"]).all() and (full["hi_80"] <= full["hi_90"]).all()
    assert full["hit_probability"].between(0, 1).all()
    pd.testing.assert_frame_equal(model.predict_full(X.assign(hist_segment=df["hist_segment"])), full)   # segment from column
    with pytest.raises(ValueError):
        model.predict_full(X)
    with pytest.raises(ValueError):
        model.predict_full(X, df["hist_segment"].iloc[:5])


def test_v3model_pickle_roundtrip_in_both_serialisers():
    df = make_v3_frame(500, seed=4)
    model, X = _v3_model(df)
    ref = model.predict_full(X, df["hist_segment"])
    pd.testing.assert_frame_equal(_roundtrip(model).predict_full(X, df["hist_segment"]), ref)
    pd.testing.assert_frame_equal(cloudpickle.loads(cloudpickle.dumps(model)).predict_full(X, df["hist_segment"]), ref)
    assert model.feature_columns == FEATURE_COLUMNS_V3[:15] and model.meta["stage"] == "v3"
