"""Rolling-origin CV on the TRAIN split (contract.cv) and the Optuna search for LightGBM l1.

Folds (params contract.cv): expanding windows validating on June, July and August 2018. For a fold validating on
the month starting at S: training rows are TRAIN-split rows dated <= S - embargo_days (7), validation rows are the
TRAIN-split rows inside that month. Nothing outside the train split is ever used here.
"""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import optuna
import pandas as pd

from showtime import baselines as bl
from showtime import tracking
from showtime.estimators import LagBaselineRegressor, make_hist_gb, make_lightgbm, make_ridge
from showtime.evaluate import mae
from showtime.features import FEATURE_COLUMNS

log = logging.getLogger("showtime.tune")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ----------------------------------------------------------------------------- folds
def cv_folds(df: pd.DataFrame, params: dict) -> list[dict]:
    """Expanding folds with a label embargo. `df` = train-split rows. Returns positional index arrays per fold."""
    cv = params["contract"]["cv"]
    embargo = pd.Timedelta(days=int(cv["embargo_days"]))
    date = pd.to_datetime(df["date"]).dt.normalize()
    folds = []
    for f in cv["folds"]:
        start = pd.Timestamp(f["valid"] + "-01")
        end = start + pd.offsets.MonthBegin(1)               # exclusive
        train_mask = (date <= start - embargo).to_numpy()
        valid_mask = ((date >= start) & (date < end)).to_numpy()
        folds.append({
            "valid": f["valid"], "valid_start": start, "valid_end": end - pd.Timedelta(days=1),
            "train_end": start - embargo,
            "train_idx": np.flatnonzero(train_mask), "valid_idx": np.flatnonzero(valid_mask),
        })
    return folds


def cross_validate(fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray], df: pd.DataFrame,
                   params: dict, target: str) -> dict:
    """Run `fit_predict(train_df, valid_df)` on every fold. Returns per-fold MAE, their mean and pooled OOF predictions."""
    folds = cv_folds(df, params)
    maes, oof_idx, oof_pred = {}, [], []
    for f in folds:
        tr, va = df.iloc[f["train_idx"]], df.iloc[f["valid_idx"]]
        pred = np.asarray(fit_predict(tr, va), dtype=float)
        maes[f["valid"]] = mae(va[target], pred)
        oof_idx.append(f["valid_idx"])
        oof_pred.append(pred)
    return {
        "fold_mae": maes, "mae_cv_mean": float(np.mean(list(maes.values()))),
        "oof_idx": np.concatenate(oof_idx), "oof_pred": np.concatenate(oof_pred),
    }


def sk_fit_predict(make: Callable[[], object], target: str):
    """Adapter: a zero-argument estimator factory -> fit_predict(train_df, valid_df)."""
    def run(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        est = make()
        est.fit(tr[FEATURE_COLUMNS], tr[target])
        return est.predict(va[FEATURE_COLUMNS])
    return run


def baseline_fit_predict(fn, target: str):
    def run(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        return fn(tr, va, target)
    return run


# ----------------------------------------------------------------------------- Optuna
def suggest_params(trial: optuna.Trial, space: dict) -> dict:
    out = {}
    for name, s in space.items():
        if s["type"] == "int":
            out[name] = trial.suggest_int(name, int(s["low"]), int(s["high"]))
        else:
            out[name] = trial.suggest_float(name, float(s["low"]), float(s["high"]), log=bool(s.get("log", False)))
    return out


def lightgbm_params(sampled: dict, params: dict) -> dict:
    """Sampled hyper-parameters + the fixed settings from params train.lightgbm.fixed."""
    return {**params["train"]["lightgbm"]["fixed"], **sampled}


def run_optuna(df: pd.DataFrame, params: dict, target: str, n_trials: int | None = None, drop_columns=(),
               residual: bool = False, log_runs: bool = True) -> tuple[dict, list[dict]]:
    """TPE search (seed from params) over LightGBM l1; objective = mean rolling-CV MAE. Returns (best sampled, trials).

    `residual=True` searches the same space for the ResidualRegressor target mode (y - anchor).
    """
    seed = int(params["seed"])
    n_trials = int(n_trials if n_trials is not None else params["contract"]["optuna_trials"])
    space = params["train"]["lightgbm"]["space"]
    n_jobs = params["train"].get("n_jobs")
    trials: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        sampled = suggest_params(trial, space)
        lgb = lightgbm_params(sampled, params)

        def go():
            make = lambda: make_lightgbm(lgb, seed, drop_columns=drop_columns, residual=residual, n_jobs=n_jobs)
            return cross_validate(sk_fit_predict(make, target), df, params, target)

        if log_runs:
            mode = "resid" if residual else "direct"
            with tracking.start_run(f"optuna_{mode}_trial_{trial.number:02d}", params, nested=True,
                                    tags={"kind": "optuna_trial", "model": "lightgbm_l1", "target_mode": mode}):
                tracking.log_params({**sampled, "trial": trial.number, "residual": residual,
                                     "drop_columns": list(drop_columns)})
                res = go()
                tracking.log_metrics({**{f"mae_cv_{k}": v for k, v in res["fold_mae"].items()},
                                      "mae_cv_mean": res["mae_cv_mean"]})
        else:
            res = go()
        trials.append({"trial": trial.number, "params": sampled, "fold_mae": res["fold_mae"],
                       "mae_cv_mean": res["mae_cv_mean"]})
        log.info("trial %d: mae_cv_mean=%.4f", trial.number, res["mae_cv_mean"])
        return res["mae_cv_mean"]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), trials


# ----------------------------------------------------------------------------- candidates
def build_candidates(best_direct: dict, best_resid: dict, params: dict, target: str) -> list[dict]:
    """Every estimator candidate (name, factory, settings). `best_*` = sampled best Optuna params per target mode.

    LightGBM: direct and residual, each with / without planned_shows. The Optuna search runs once per target mode
    (with planned_shows); the without-planned_shows candidates reuse those settings (no re-tuning).
    HistGB and Ridge: fixed settings from params train.*, direct, with / without planned_shows.
    LagBaselineRegressor: no fitted parameters but the global median.
    """
    seed = int(params["seed"])
    t = params["train"]
    n_jobs = t.get("n_jobs")
    lgb_by_mode = {False: lightgbm_params(best_direct, params), True: lightgbm_params(best_resid, params)}
    variants = [("", ()), ("_noplanned", tuple(t["ablation_drop"]))]
    out: list[dict] = []
    for suffix, drop in variants:
        for resid in (False, True):
            out.append({"name": f"lightgbm{'_resid' if resid else ''}{suffix}", "model": "lightgbm_l1",
                        "residual": resid, "drop_columns": list(drop), "settings": lgb_by_mode[resid],
                        "make": (lambda r=resid, d=drop: make_lightgbm(lgb_by_mode[r], seed, drop_columns=d,
                                                                     residual=r, n_jobs=n_jobs))})
        out.append({"name": f"hist_gb{suffix}", "model": "hist_gradient_boosting_absolute_error", "residual": False,
                    "drop_columns": list(drop), "settings": t["hist_gb"],
                    "make": (lambda d=drop: make_hist_gb(t["hist_gb"], seed, drop_columns=d))})
        for alpha in t["ridge"]["alphas"]:
            out.append({"name": f"ridge_a{alpha:g}{suffix}", "model": "ridge", "residual": False,
                        "drop_columns": list(drop), "settings": {"alpha": alpha},
                        "make": (lambda a=alpha, d=drop: make_ridge({"alpha": a}, drop_columns=d))})
    out.append({"name": "lag_baseline", "model": "lag_baseline", "residual": False, "drop_columns": [],
                "settings": {}, "make": LagBaselineRegressor})
    return out


def baseline_candidates(target: str) -> list[dict]:
    return [{"name": f"baseline_{n}" if n != "baseline_e" else n, "baseline": n,
             "fit_predict": baseline_fit_predict(fn, target)} for n, fn in bl.BASELINES.items()]
