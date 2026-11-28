import numpy as np
import optuna
import pandas as pd

from showtime import tune
from showtime.config import load_params
from tests.synth import make_feature_frame

PARAMS = load_params()
T = "occu_perc"


def _train_frame():
    return make_feature_frame(3000, seed=3, start="2018-02-21", end="2018-08-31")


def test_folds_follow_contract_months_and_expand():
    df = _train_frame()
    folds = tune.cv_folds(df, PARAMS)
    assert [f["valid"] for f in folds] == ["2018-06", "2018-07", "2018-08"]
    sizes = [len(f["train_idx"]) for f in folds]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3
    for a, b in zip(folds, folds[1:]):                       # expanding: each train set contains the previous one
        assert set(a["train_idx"]) <= set(b["train_idx"])


def test_embargo_and_validation_window_are_honoured():
    df = _train_frame()
    date = pd.to_datetime(df["date"])
    emb = pd.Timedelta(days=PARAMS["contract"]["cv"]["embargo_days"])
    for f in tune.cv_folds(df, PARAMS):
        start = f["valid_start"]
        tr, va = date.iloc[f["train_idx"]], date.iloc[f["valid_idx"]]
        assert tr.max() <= start - emb                       # no training row within 7 days before the valid start
        assert not ((tr > start - emb) & (tr < start)).any()
        assert va.min() >= start and va.max() <= f["valid_end"]
        assert (va.dt.strftime("%Y-%m") == f["valid"]).all()
        assert set(f["train_idx"]).isdisjoint(f["valid_idx"])
        assert len(va) == (date.dt.strftime("%Y-%m") == f["valid"]).sum()   # whole month, nothing else


def test_cross_validate_reports_fold_maes_and_oof():
    df = _train_frame()
    calls = []

    def fit_predict(tr, va):
        calls.append((len(tr), len(va)))
        return np.full(len(va), 10.0)

    res = tune.cross_validate(fit_predict, df, PARAMS, T)
    assert len(calls) == 3 and set(res["fold_mae"]) == {"2018-06", "2018-07", "2018-08"}
    assert np.isclose(res["mae_cv_mean"], np.mean(list(res["fold_mae"].values())))
    assert len(res["oof_idx"]) == len(res["oof_pred"]) == sum(c[1] for c in calls)


def test_sampled_lightgbm_params_respect_the_space():
    space = PARAMS["train"]["lightgbm"]["space"]
    trial = optuna.create_study().ask()
    s = tune.suggest_params(trial, space)
    assert set(s) == set(space)
    for k, v in s.items():
        assert space[k]["low"] <= v <= space[k]["high"]
    assert isinstance(s["num_leaves"], int)
    assert tune.lightgbm_params(s, PARAMS)["bagging_freq"] == 1


def test_space_matches_the_contract_ranges():
    sp = PARAMS["train"]["lightgbm"]["space"]
    assert (sp["n_estimators"]["low"], sp["n_estimators"]["high"]) == (200, 1200)
    assert (sp["num_leaves"]["low"], sp["num_leaves"]["high"]) == (15, 127)
    assert sp["learning_rate"]["log"] and sp["lambda_l2"]["log"]
    assert PARAMS["contract"]["optuna_trials"] == 40


def test_candidates_cover_models_ablation_and_residual():
    best = {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5,
            "feature_fraction": 0.9, "bagging_fraction": 0.9, "lambda_l2": 1.0}
    names = {c["name"] for c in tune.build_candidates(best, best, PARAMS, T)}
    for base in ("lightgbm", "lightgbm_resid", "hist_gb", "ridge_a1"):
        assert base in names and base + "_noplanned" in names
    assert "lag_baseline" in names
    assert {c["baseline"] for c in tune.baseline_candidates(T)} == {
        "global_median", "cinema_median", "film_median", "pair_last_cinema_median", "baseline_e"}
