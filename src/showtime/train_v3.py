"""DVC stage `train_v3` (`python -m showtime.train_v3 [--reset-v3]`): v3 point model, hit classifier, conformal intervals,
decision metrics and the pre-registered promotion gate (V3_PROTOCOL.md).

Honesty rules enforced in code:
  * Selection, tuning and the gate use ONLY rolling-origin CV on train + September (4 folds). The loader reads just those
    two splits; the final split is never read outside the last function of this module (`score_holdout_once`).
  * The gate verdict is computed from the pre-registered rule and saved to reports/v3_gate.json BEFORE anything else
    touches the final split.
  * `score_holdout_once` refuses to run when its marker file exists (no override), runs only after the model, the CV and
    gate reports and the decision metrics are saved, and labels every output as a second look.
  * v1, v2 and the champion alias are never changed; v3 is registered as a new version (tag stage=v3).
Re-running after the final split was scored is a no-op (retraining then would be tuning on a seen number).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from mlflow import MlflowClient

from showtime import decision_metrics as dm
from showtime import tracking, tune
from showtime.config import ROOT, load_params, resolve
from showtime.conformal import MondrianConformal, coverage_report
from showtime.eda import jsonable
from showtime.estimators import LagBaselineRegressor
from showtime.evaluate import date_block_bootstrap_gain, mae, mae_by, mae_tables
from showtime.features_v3 import FEATURE_COLUMNS_V3, FEATURE_GROUPS
from showtime.v3_models import AnchoredResidualRegressor, HitClassifier, V3Model

log = logging.getLogger("showtime.train_v3")
optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET = "occu_perc"
CV_SPLITS = ("train", "later")                       # the only splits the training / selection code ever loads
SEGMENTS = ("cold_film", "warm_film_cold_pair", "warm_pair")
BUSY_BIN = "60-100"
V3_KINDS = "v3"                                      # run tag pipeline=v3 on every run of this stage


# ----------------------------------------------------------------------------- params / paths / io
def cfg(params: dict) -> dict:
    return params["v3_train"]


def out_path(params: dict, key: str, root=None) -> Path:
    return (Path(root) if root else ROOT) / cfg(params)["paths"][key]


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2) + "\n", encoding="utf-8")
    log.info("wrote %s", path)


def load_cv_frame(params: dict, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Train + September (`later`) rows only, sorted by (date, record_id) with a fresh index."""
    if df is None:
        df = pd.read_parquet(resolve(cfg(params)["paths"]["features"]), filters=[("split", "in", list(CV_SPLITS))])
    df = df[df["split"].isin(CV_SPLITS)]
    return df.sort_values(["date", "record_id"], kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------------- folds / CV
def build_folds(cv_df: pd.DataFrame, params: dict) -> list[dict]:
    """4 expanding folds. Validation rows = the month's rows (train + later splits); training rows = TRAIN-split rows
    dated <= valid_start - embargo_days. So the September fold never trains on a September row."""
    c = cfg(params)["cv"]
    embargo = pd.Timedelta(days=int(c["embargo_days"]))
    date = pd.to_datetime(cv_df["date"]).dt.normalize()
    is_train = (cv_df["split"] == "train").to_numpy()
    folds = []
    for f in c["folds"]:
        start = pd.Timestamp(f["valid"] + "-01")
        end = start + pd.offsets.MonthBegin(1)                       # exclusive
        tr = is_train & (date <= start - embargo).to_numpy()
        va = ((date >= start) & (date < end)).to_numpy()
        folds.append({"valid": f["valid"], "valid_start": start, "valid_end": end - pd.Timedelta(days=1),
                      "train_end": start - embargo, "train_idx": np.flatnonzero(tr), "valid_idx": np.flatnonzero(va)})
    return folds


def run_cv(fit_predict, cv_df: pd.DataFrame, folds: list[dict]) -> dict:
    """fit_predict(train_df, valid_df) -> predictions. Per-fold MAE, their mean and the pooled out-of-fold predictions."""
    maes, idx, preds = {}, [], []
    for f in folds:
        tr, va = cv_df.iloc[f["train_idx"]], cv_df.iloc[f["valid_idx"]]
        p = np.asarray(fit_predict(tr, va), dtype=float)
        maes[f["valid"]] = mae(va[TARGET], p)
        idx.append(f["valid_idx"])
        preds.append(p)
    return {"fold_mae": maes, "mae_cv_mean": float(np.mean(list(maes.values()))),
            "oof_idx": np.concatenate(idx), "oof_pred": np.concatenate(preds)}


def make_point(anchor: str, columns, lgb_params: dict, params: dict) -> AnchoredResidualRegressor:
    kw = {"objective": "l1", "verbose": -1, "deterministic": True, "force_row_wise": True, **lgb_params}
    kw["objective"] = "l1"
    kw["n_jobs"] = int(cfg(params)["n_jobs"])
    base = LGBMRegressor(random_state=int(cfg(params)["seed"]), **kw)
    return AnchoredResidualRegressor(base, anchor, list(columns))


def point_fit_predict(make):
    def run(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
        est = make()
        est.fit(tr[FEATURE_COLUMNS_V3], tr[TARGET])
        return est.predict(va[FEATURE_COLUMNS_V3])
    return run


def rule_fit_predict(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
    """The v1 rule (baseline E chain over the feature columns): pair_last -> cin_day_last -> cin_occ_28d -> global median."""
    return LagBaselineRegressor().fit(tr[FEATURE_COLUMNS_V3], tr[TARGET]).predict(va[FEATURE_COLUMNS_V3])


def summarize(name: str, res: dict, cv_df: pd.DataFrame, **extra) -> dict:
    """Mean CV MAE, per fold, and pooled-OOF MAE by hist_segment / actual-level bin / cinema_size_band."""
    oof = cv_df.iloc[res["oof_idx"]]
    y, p = oof[TARGET].to_numpy(), res["oof_pred"]
    return {"name": name, "mae_cv_mean": res["mae_cv_mean"], "fold_mae": res["fold_mae"],
            "mae_by_hist_segment": mae_by(oof, y, p, "hist_segment"),
            "mae_by_level_bin": {k: {"mae": v["mae"], "n": v["n"], "bias": v["bias"]} for k, v in dm.bias_by_level(p, y).items()},
            "mae_by_cinema_size_band": mae_by(oof, y, p, "cinema_size_band"), **extra}


def cell(row: dict, kind: str, key: str):
    v = row[kind].get(key)
    return None if v is None else v["mae"]


# ----------------------------------------------------------------------------- Optuna (anchor + hyper-parameters)
def suggest(trial: optuna.Trial, space: dict) -> tuple[str, dict]:
    anchor = trial.suggest_categorical("anchor", list(space["anchor"]["choices"]))
    sampled = tune.suggest_params(trial, {k: v for k, v in space.items() if k != "anchor"})
    return anchor, sampled


def lgb_with_fixed(sampled: dict, params: dict) -> dict:
    return {**cfg(params)["lightgbm"]["fixed"], **sampled}


def run_search(cv_df: pd.DataFrame, folds: list[dict], params: dict) -> dict:
    """TPE over (anchor, LightGBM hyper-parameters) on all 36 features; objective = mean 4-fold CV MAE. No MLflow here."""
    c = cfg(params)
    trials: list[dict] = []
    best: dict = {}

    def objective(trial: optuna.Trial) -> float:
        anchor, sampled = suggest(trial, c["lightgbm"]["space"])
        t0 = time.perf_counter()
        make = lambda: make_point(anchor, FEATURE_COLUMNS_V3, lgb_with_fixed(sampled, params), params)
        res = run_cv(point_fit_predict(make), cv_df, folds)
        trials.append({"trial": trial.number, "anchor": anchor, "params": sampled, "fold_mae": res["fold_mae"],
                       "mae_cv_mean": res["mae_cv_mean"], "seconds": round(time.perf_counter() - t0, 1)})
        if not best or res["mae_cv_mean"] < best["res"]["mae_cv_mean"]:
            best.update({"anchor": anchor, "sampled": sampled, "res": res, "trial": trial.number})
        log.info("trial %2d anchor=%-5s mae_cv_mean=%.4f (%.0fs)", trial.number, anchor, res["mae_cv_mean"],
                 trials[-1]["seconds"])
        return res["mae_cv_mean"]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=int(c["seed"])))
    study.optimize(objective, n_trials=int(c["optuna_trials"]))
    return {"best": best, "trials": trials}


# ----------------------------------------------------------------------------- hit classifier CV
def make_hit(columns, params: dict) -> HitClassifier:
    return HitClassifier(dict(cfg(params)["hit"]), float(params["v3"]["T_HIT"]), list(columns),
                         int(cfg(params)["seed"]), int(cfg(params)["n_jobs"]))


def hit_metrics(prob, y, dates, params: dict) -> dict:
    t_hit = float(params["v3"]["T_HIT"])
    busy = np.asarray(y, dtype=float) >= t_hit
    top = dm.precision_recall_at_top(dates, prob, busy, float(cfg(params)["decision"]["top_frac"]))
    return {"auc": dm.busy_auc(prob, busy), "precision_at_top": top["precision"], "recall_at_top": top["recall"],
            "n": int(len(busy)), "n_busy": int(busy.sum())}


def run_hit_cv(cv_df: pd.DataFrame, folds: list[dict], columns, params: dict) -> dict:
    per_fold, idx, probs = {}, [], []
    for f in folds:
        tr, va = cv_df.iloc[f["train_idx"]], cv_df.iloc[f["valid_idx"]]
        prob = make_hit(columns, params).fit(tr[FEATURE_COLUMNS_V3], tr[TARGET]).hit_probability(va[FEATURE_COLUMNS_V3])
        per_fold[f["valid"]] = hit_metrics(prob, va[TARGET], va["date"], params)
        idx.append(f["valid_idx"])
        probs.append(prob)
    idx, prob = np.concatenate(idx), np.concatenate(probs)
    oof = cv_df.iloc[idx]
    return {"per_fold": per_fold, "pooled": hit_metrics(prob, oof[TARGET], oof["date"], params),
            "oof_idx": idx, "oof_prob": prob}


# ----------------------------------------------------------------------------- the pre-registered gate (pure)
def gate_v3(cv_mae_v3: float, cv_mae_v1: float, ci_low: float, busy_recall_v3: float, busy_recall_v1: float,
            cold_mae_v3: float, cold_mae_v1: float, min_gain: float) -> dict:
    """V3_PROTOCOL.md promotion rule: v3 becomes champion iff ALL four clauses hold (NaN counts as failing)."""
    def ok(cond) -> bool:
        return bool(cond)

    clauses = {
        "a_cv_mae_le_required": ok(cv_mae_v3 <= (1.0 - min_gain) * cv_mae_v1),
        "b_bootstrap_ci_low_gt_0": ok(ci_low > 0),
        "c_busy_recall_top10_not_worse_than_v1": ok(busy_recall_v3 >= busy_recall_v1),
        "d_cold_film_cv_mae_not_worse_than_v1": ok(cold_mae_v3 <= cold_mae_v1),
    }
    return {"clauses": clauses,
            "values": {"cv_mae_v3": cv_mae_v3, "cv_mae_v1_rule": cv_mae_v1, "required_cv_mae": (1.0 - min_gain) * cv_mae_v1,
                       "min_gain": min_gain, "bootstrap_ci_low": ci_low, "busy_recall_top10_v3_hit_prob": busy_recall_v3,
                       "busy_recall_top10_v1_rule": busy_recall_v1, "cold_film_cv_mae_v3": cold_mae_v3,
                       "cold_film_cv_mae_v1_rule": cold_mae_v1},
            "champion_verdict": "promote" if all(clauses.values()) else "keep"}


# ----------------------------------------------------------------------------- final fit
def fit_final(cv_df: pd.DataFrame, chosen: dict, params: dict) -> dict:
    """Point model + hit classifier on ALL train-split rows; conformal calibrated on the September (`later`) rows."""
    train = cv_df[cv_df["split"] == "train"]
    sept = cv_df[cv_df["split"] == "later"]
    point = make_point(chosen["anchor"], chosen["columns"], chosen["lgb_params"], params)
    point.fit(train[FEATURE_COLUMNS_V3], train[TARGET])
    hit = make_hit(chosen["columns"], params).fit(train[FEATURE_COLUMNS_V3], train[TARGET])
    cal_pred = point.predict(sept[FEATURE_COLUMNS_V3])
    cc = cfg(params)["conformal"]
    conformal = MondrianConformal(int(cc["min_group_rows"]), int(cc["n_level_groups"])).fit(
        cal_pred, sept[TARGET], sept["hist_segment"], cc["alphas"])
    meta = {"stage": "v3", "candidate": chosen["name"], "anchor": chosen["anchor"], "lightgbm_params": chosen["lgb_params"],
            "feature_columns": list(chosen["columns"]), "input_columns": list(FEATURE_COLUMNS_V3),
            "T_HIT": float(params["v3"]["T_HIT"]), "fitted_on": "train split (date <= contract.split.train_end)",
            "conformal_calibration": "September 2018 (later split) predictions of this fitted model",
            "n_train_rows": int(len(train)), "n_calibration_rows": int(len(sept)),
            "alphas": [float(a) for a in cc["alphas"]], "cv_mae_mean": chosen["mae_cv_mean"],
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    model = V3Model(point, hit, conformal, chosen["columns"], meta)
    return {"model": model, "cal_pred": cal_pred, "mae_train": mae(train[TARGET], point.predict(train[FEATURE_COLUMNS_V3])),
            "mae_calibration": mae(sept[TARGET], cal_pred), "n_train": int(len(train)), "n_sept": int(len(sept))}


def verify_fresh_interpreter(model_path: Path, sample: pd.DataFrame) -> dict:
    """Load the saved model in a NEW python process (PYTHONPATH=<repo>/src) and run predict_full on `sample`."""
    code = ("import json, sys, joblib, numpy as np, pandas as pd\n"
            "m = joblib.load(sys.argv[1]); X = pd.read_parquet(sys.argv[2])\n"
            "o = m.predict_full(X, X['hist_segment'])\n"
            "ok = bool(np.isfinite(o.to_numpy()).all() and (o['lo_80'] <= o['prediction']).all() and (o['prediction'] <= o['hi_80']).all()"
            " and (o['lo_90'] <= o['lo_80']).all() and (o['hi_80'] <= o['hi_90']).all())\n"
            "print(json.dumps({'columns': list(o.columns), 'n': len(o), 'ok': ok}))\n")
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "sample.parquet"
        sample.to_parquet(sp, index=False)
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MLFLOW_DISABLE_AGENT_HINT": "1"}
        r = subprocess.run([sys.executable, "-c", code, str(model_path), str(sp)], env=env, capture_output=True,
                           text=True, cwd=tmp)
    if r.returncode != 0:
        raise RuntimeError(f"fresh-interpreter load failed: {r.stderr[-1500:]}")
    out = json.loads(r.stdout.strip().splitlines()[-1])
    expected = ["prediction", "hit_probability", "lo_80", "hi_80", "lo_90", "hi_90"]
    if out["columns"] != expected or not out["ok"]:
        raise RuntimeError(f"fresh-interpreter predict_full check failed: {out}")
    return out


# ----------------------------------------------------------------------------- MLflow
def cv_metrics(row: dict) -> dict:
    m = {f"mae_cv_{k}": v for k, v in row["fold_mae"].items()}
    m["mae_cv_mean"] = row["mae_cv_mean"]
    for seg in SEGMENTS:
        v = row["mae_by_hist_segment"].get(seg)
        if v is not None:
            m[f"mae_cv_{seg}"] = v["mae"]
    if row["mae_by_level_bin"][BUSY_BIN]["n"]:
        m["mae_cv_busy_60_100"] = row["mae_by_level_bin"][BUSY_BIN]["mae"]
    return m


def _flat(d: dict, prefix: str = "") -> dict:
    return {f"{prefix}{k}": v for k, v in d.items()}


def log_cv_run(params: dict, name: str, row: dict, run_params: dict, tags: dict | None = None, artifacts=()) -> str:
    with tracking.start_run(name, params, tags={"pipeline": V3_KINDS, "kind": "v3_candidate", **(tags or {})}) as run:
        tracking.log_params(run_params)
        tracking.log_metrics(cv_metrics(row))
        for a in artifacts:
            mlflow.log_artifact(str(a))
    return run.info.run_id


def reset_v3_runs(params: dict) -> None:
    """--reset-v3: soft-delete the runs tagged pipeline=v3 and the registered version tagged stage=v3 (v1 / v2 and the
    champion alias are untouched). A deleted version number is not reused by MLflow."""
    client = MlflowClient()
    exp = client.get_experiment_by_name(params["mlflow"]["experiment_name"])
    if exp is not None:
        for r in client.search_runs([exp.experiment_id], filter_string=f"tags.pipeline = '{V3_KINDS}'", max_results=1000):
            client.delete_run(r.info.run_id)
    version = tracking.find_version_by_stage(params, "v3")
    while version is not None:
        client.delete_model_version(params["mlflow"]["registered_model_name"], version)
        version = tracking.find_version_by_stage(params, "v3")


# ----------------------------------------------------------------------------- the pipeline
def control_settings(params: dict) -> dict:
    """v2's tuned LightGBM-residual settings: model_selection.json optuna.studies.resid (+ the fixed settings)."""
    sel = json.loads(resolve(cfg(params)["control_settings_source"]).read_text(encoding="utf-8"))
    return lgb_with_fixed(sel["optuna"]["studies"]["resid"]["best_sampled_params"], params)


def candidate_table(rows: list[dict]) -> list[dict]:
    """Plain table: mean CV MAE and pooled-OOF MAE on cold_film / warm_film_cold_pair / warm_pair / busy bin 60-100."""
    return [{"name": r["name"], "mae_cv_mean": r["mae_cv_mean"], **{f"fold_{k}": v for k, v in r["fold_mae"].items()},
             "cold_film": cell(r, "mae_by_hist_segment", "cold_film"),
             "warm_film_cold_pair": cell(r, "mae_by_hist_segment", "warm_film_cold_pair"),
             "warm_pair": cell(r, "mae_by_hist_segment", "warm_pair"),
             "busy_60_100": cell(r, "mae_by_level_bin", BUSY_BIN)} for r in rows]


def run(params: dict, reset_v3: bool = False, root=None, df: pd.DataFrame | None = None, score_final: bool = True) -> dict:
    t_start = time.perf_counter()
    c = cfg(params)
    seed = int(c["seed"])
    marker = out_path(params, "final_marker", root)
    if marker.exists():
        log.info("the final split was already scored (%s); nothing is re-run (no tuning after seeing it)", marker)
        return {"status": "already_scored"}
    tracking.setup_mlflow(params, root=root)
    if reset_v3:
        reset_v3_runs(params)
    existing = tracking.find_version_by_stage(params, "v3")
    if existing is not None:
        needed = [out_path(params, k, root) for k in ("model", "cv", "gate", "decision_metrics")]
        if not all(p.exists() for p in needed):
            raise RuntimeError(f"v3 is registered (version {existing}) but outputs are missing; re-run with --reset-v3")
        log.info("v3 already registered as version %s; skipping training", existing)
        out = {"status": "reused", "version": existing}
        if score_final:
            out["final_split"] = score_holdout_once(params, root=root, df=df)
        return out

    cv_df = load_cv_frame(params, df)
    folds = build_folds(cv_df, params)
    rows_info = {"n_cv_rows": int(len(cv_df)), "n_train_split_rows": int((cv_df["split"] == "train").sum()),
                 "n_september_rows": int((cv_df["split"] == "later").sum())}
    log.info("rows %s; folds %s", rows_info, [(f["valid"], len(f["train_idx"]), len(f["valid_idx"])) for f in folds])

    # ---- (b) candidates, all by rolling CV only
    rows: dict[str, dict] = {}
    results: dict[str, dict] = {}

    def score(name: str, res: dict, **extra) -> None:
        results[name] = res
        rows[name] = summarize(name, res, cv_df, **extra)
        log.info("%-12s mae_cv_mean=%.4f", name, res["mae_cv_mean"])

    score("rule_v1", run_cv(rule_fit_predict, cv_df, folds), kind="reference", n_features=0)
    ctrl_lgb = control_settings(params)
    g0 = FEATURE_GROUPS["G0"]
    score("control", run_cv(point_fit_predict(lambda: make_point("chain", g0, ctrl_lgb, params)), cv_df, folds),
          kind="control", anchor="chain", columns=g0, lgb_params=ctrl_lgb)

    search = run_search(cv_df, folds, params)
    best = search["best"]
    tuned_lgb = lgb_with_fixed(best["sampled"], params)
    score("v3_all", best["res"], kind="candidate", anchor=best["anchor"], columns=list(FEATURE_COLUMNS_V3), lgb_params=tuned_lgb)
    trials_path = out_path(params, "optuna_trials", root)
    write_json(trials_path, {"seed": seed, "space": c["lightgbm"]["space"], "n_trials": len(search["trials"]),
                             "objective": "mean 4-fold rolling-origin CV MAE (train + September)",
                             "best_trial": best["trial"], "best_anchor": best["anchor"], "best_params": best["sampled"],
                             "trials": search["trials"]})

    for group in ("G1", "G2", "G4"):
        cols = [x for x in FEATURE_COLUMNS_V3 if x not in FEATURE_GROUPS[group]]
        # dropping G4 removes hier_prior altogether, so that candidate also uses the chain anchor
        anchor = "chain" if group == "G4" else best["anchor"]
        score(f"v3_no_{group}", run_cv(point_fit_predict(lambda a=anchor, cc_=cols: make_point(a, cc_, tuned_lgb, params)),
                                       cv_df, folds), kind="ablation", dropped_group=group, anchor=anchor, columns=cols,
              lgb_params=tuned_lgb)

    # ---- (c) the v3 point model: lowest mean CV MAE among v3_all and the three ablations
    pool = [rows[n] for n in ("v3_all", "v3_no_G1", "v3_no_G2", "v3_no_G4")]
    chosen_row = min(pool, key=lambda r: r["mae_cv_mean"])
    chosen = {"name": chosen_row["name"], "anchor": chosen_row["anchor"], "columns": chosen_row["columns"],
              "lgb_params": chosen_row["lgb_params"], "mae_cv_mean": chosen_row["mae_cv_mean"]}
    log.info("chosen point model: %s (anchor %s)", chosen["name"], chosen["anchor"])
    res_v3, res_v1 = results[chosen["name"]], results["rule_v1"]

    hit = run_hit_cv(cv_df, folds, chosen["columns"], params)
    log.info("hit classifier CV pooled %s", {k: round(v, 4) for k, v in hit["pooled"].items() if isinstance(v, float)})

    # ---- (d) gate on the pooled OOF rows (all four folds; same row order for every candidate)
    assert np.array_equal(res_v3["oof_idx"], res_v1["oof_idx"]) and np.array_equal(res_v3["oof_idx"], hit["oof_idx"])
    oof = cv_df.iloc[res_v3["oof_idx"]].reset_index(drop=True)
    y, p_v3, p_v1, p_hit = oof[TARGET].to_numpy(), res_v3["oof_pred"], res_v1["oof_pred"], hit["oof_prob"]
    prom = c["promotion"]
    boot = date_block_bootstrap_gain(oof, y, p_v3, p_v1, int(prom["n_boot"]), seed, float(prom["ci"]))
    top = float(c["decision"]["top_frac"])
    busy = y >= float(params["v3"]["T_HIT"])
    rec_v3 = dm.precision_recall_at_top(oof["date"], p_hit, busy, top)["recall"]
    rec_v1 = dm.precision_recall_at_top(oof["date"], p_v1, busy, top)["recall"]
    cold = oof["hist_segment"].to_numpy() == "cold_film"
    gate = gate_v3(res_v3["mae_cv_mean"], res_v1["mae_cv_mean"], boot["ci_low"], rec_v3, rec_v1,
                   float(np.abs(y[cold] - p_v3[cold]).mean()), float(np.abs(y[cold] - p_v1[cold]).mean()),
                   float(prom["min_gain"]))
    gate.update({"candidate": chosen["name"], "anchor": chosen["anchor"], "bootstrap": boot,
                 "rule": "V3_PROTOCOL.md promotion rule, computed on rolling CV (train + September) BEFORE the final split is scored",
                 "cv_mean_definition": "mean of the 4 per-fold MAEs; clauses b-d use the pooled out-of-fold rows",
                 "computed_before_final_split_scored": True})
    write_json(out_path(params, "gate", root), gate)

    # ---- (g) decision metrics on the pooled OOF rows (CV)
    dparams = {"top_frac": top, "bottom_frac": float(c["decision"]["bottom_frac"]), "t_hit": float(params["v3"]["T_HIT"]),
               "empty_threshold": float(c["decision"]["empty_threshold"]), "min_cinema_rows": int(c["decision"]["min_cinema_rows"])}
    decision = {"split": "pooled out-of-fold validation rows of the 4 CV folds (Jun-Sep 2018)", "params": dparams,
                "scores": dm.compare({"v1_rule": p_v1, "v3_point": p_v3, "v3_hit_prob": p_hit}, y, oof["date"],
                                     oof["cinema_code"], **dparams),
                "hit_classifier_cv": {"per_fold": hit["per_fold"], "pooled": hit["pooled"]}}
    write_json(out_path(params, "decision_metrics", root), decision)

    # ---- CV report (plain table + ablation answer)
    all_rows = [rows[n] for n in ("rule_v1", "control", "v3_all", "v3_no_G1", "v3_no_G2", "v3_no_G4")]
    full = rows["v3_all"]["mae_cv_mean"]
    ablation = {g: {"cv_mae_without_group": rows[f"v3_no_{g}"]["mae_cv_mean"], "cv_mae_v3_all": full,
                    "delta_mae": rows[f"v3_no_{g}"]["mae_cv_mean"] - full,
                    "group_helped": bool(rows[f"v3_no_{g}"]["mae_cv_mean"] > full)} for g in ("G1", "G2", "G4")}
    ablation["note"] = ("delta_mae > 0: dropping the group made CV MAE worse, i.e. the group helped. v3_no_G4 also uses the "
                        "chain anchor (G4 contains hier_prior).")
    final = fit_final(cv_df, chosen, params)
    model: V3Model = final["model"]
    cv_report = {"folds": [{"valid": f["valid"], "train_end": f["train_end"], "n_train": int(len(f["train_idx"])),
                            "n_valid": int(len(f["valid_idx"]))} for f in folds],
                 "candidates": all_rows, "table": candidate_table(all_rows), "ablation": ablation,
                 "chosen": {k: chosen[k] for k in ("name", "anchor", "lgb_params", "mae_cv_mean")},
                 "optuna": {"n_trials": len(search["trials"]), "best_trial": best["trial"], "best_anchor": best["anchor"],
                            "best_params": best["sampled"]},
                 "control_settings_source": cfg(params)["control_settings_source"],
                 "hit_classifier_cv": {"per_fold": hit["per_fold"], "pooled": hit["pooled"]},
                 "conformal_calibration": model.conformal.describe(), "rows": rows_info}
    write_json(out_path(params, "cv", root), cv_report)

    # ---- (e) save the model; prove it loads in a fresh interpreter
    model_path = out_path(params, "model", root)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    sample = cv_df[cv_df["split"] == "later"].head(20)[[*FEATURE_COLUMNS_V3, "hist_segment"]]
    fresh = verify_fresh_interpreter(model_path, sample)
    reloaded = joblib.load(model_path)
    probe = cv_df.tail(50)
    assert np.allclose(reloaded.predict(probe[FEATURE_COLUMNS_V3]), model.predict(probe[FEATURE_COLUMNS_V3]))
    log.info("saved %s; fresh interpreter OK %s", model_path, fresh)

    # ---- (f) MLflow: one run per candidate + final; v3 registered as a NEW version (no champion change)
    log_cv_run(params, "v3_rule_reference", rows["rule_v1"], {"model": "rule_v1", "chain": "pair_last>cin_day_last>cin_occ_28d>global_median",
                                                              **rows_info}, tags={"stage": "reference"})
    log_cv_run(params, "v3_control", rows["control"], {"model": "lightgbm_l1_residual", "anchor": "chain", "n_features": len(g0),
                                                       "settings_from": cfg(params)["control_settings_source"],
                                                       **ctrl_lgb, **rows_info}, tags={"stage": "control"})
    log_cv_run(params, "v3_all", rows["v3_all"], {"model": "lightgbm_l1_residual", "anchor": best["anchor"],
                                                 "n_features": len(FEATURE_COLUMNS_V3), "n_trials": len(search["trials"]),
                                                 "sampler": "TPE", "seed": seed, "best_trial": best["trial"], **tuned_lgb,
                                                 **rows_info}, tags={"stage": "candidate"}, artifacts=[trials_path])
    for group in ("G1", "G2", "G4"):
        r = rows[f"v3_no_{group}"]
        log_cv_run(params, f"v3_ablation_{group}", r, {"dropped_group": group, "anchor": r["anchor"], "n_features": len(r["columns"]),
                                                      **tuned_lgb, **rows_info}, tags={"stage": "ablation"})
    with tracking.start_run("v3_hit_classifier", params, tags={"pipeline": V3_KINDS, "kind": "v3_candidate", "stage": "hit_classifier"}):
        tracking.log_params({"model": "lightgbm_binary", "busy_threshold": params["v3"]["T_HIT"], **c["hit"],
                             "n_features": len(chosen["columns"]), "features_from": chosen["name"],
                             **_flat(hit["pooled"], "cv_pooled_"), **rows_info})    # AUC / precision / recall are not MAE: params, not metrics
        mlflow.log_dict(jsonable({"per_fold": hit["per_fold"], "pooled": hit["pooled"]}), "hit_classifier_cv.json")
    with tracking.start_run("v3_final", params, tags={"pipeline": V3_KINDS, "kind": "final", "stage": "v3", "candidate": chosen["name"],
                                                      "gate_verdict": gate["champion_verdict"]}) as final_run:
        tracking.log_params({"model": "V3Model(point + hit + mondrian conformal)", "candidate": chosen["name"],
                             "anchor": chosen["anchor"], "n_features": len(chosen["columns"]), **chosen["lgb_params"],
                             "labels": "train split only (conformal: September)", "gate_verdict": gate["champion_verdict"],
                             **rows_info, "seed": seed})
        tracking.log_metrics({**cv_metrics(chosen_row), "mae_cv_v1_rule_mean": rows["rule_v1"]["mae_cv_mean"],
                              "mae_train": final["mae_train"], "mae_september_calibration": final["mae_calibration"]})
        mlflow.log_dict(jsonable(gate), "v3_gate.json")
        tracking.log_sklearn_model(model, cv_df[FEATURE_COLUMNS_V3].head(5), params)
    version = tracking.register(final_run.info.run_id, params, "v3")
    log.info("registered %s as version %s (stage=v3); champion alias untouched", chosen["name"], version)

    out = {"status": "trained", "version": version, "gate": gate, "chosen": chosen["name"], "cv_table": cv_report["table"],
           "runtime_seconds": round(time.perf_counter() - t_start, 1)}
    # ---- (h) LAST: the final split, once
    if score_final:
        out["final_split"] = score_holdout_once(params, root=root, df=df)
    return out


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="v3 training, gate and final scoring")
    ap.add_argument("--reset-v3", action="store_true", help="delete the v3 MLflow runs / version first (v1, v2, champion untouched)")
    args = ap.parse_args(argv)
    out = run(load_params(), reset_v3=args.reset_v3)
    log.info("status %s", out["status"])
    if out["status"] == "trained":
        log.info("gate %s -> %s", out["gate"]["clauses"], out["gate"]["champion_verdict"])
    return 0


# ----------------------------------------------------------------------------- the final split: scored ONCE, defined last
def score_holdout_once(params: dict, root=None, df: pd.DataFrame | None = None) -> dict:
    """Score the final (holdout) split for v3 and the v1 rule: the ONLY function that reads those rows.

    Refuses when reports/v3_holdout_scored.json exists (no override) and when any earlier artifact is missing. The marker
    is created exclusively BEFORE the rows are scored, so a second scoring is impossible even after a crash.
    """
    c = cfg(params)
    marker = out_path(params, "final_marker", root)
    if marker.exists():
        raise RuntimeError(f"holdout was already scored once ({marker}); a second scoring is refused")
    needed = [out_path(params, k, root) for k in ("model", "cv", "gate", "decision_metrics", "optuna_trials")]
    absent = [str(p) for p in needed if not p.exists()]
    if absent:
        raise RuntimeError(f"holdout is scored only after every other artifact is saved; missing: {absent}")
    marker.parent.mkdir(parents=True, exist_ok=True)
    with open(marker, "x", encoding="utf-8") as fh:                  # exclusive create: raises if it exists
        fh.write(json.dumps({"status": "scoring", "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}))

    label = "second look: holdout was already scored for v1/v2"
    allrows = df if df is not None else pd.read_parquet(resolve(c["paths"]["features"]))
    train = allrows[allrows["split"] == "train"]
    ho = allrows[allrows["split"] == "holdout"].sort_values(["date", "record_id"], kind="stable").reset_index(drop=True)
    model: V3Model = joblib.load(out_path(params, "model", root))
    v1 = LagBaselineRegressor().fit(train[FEATURE_COLUMNS_V3], train[TARGET])
    X = ho[FEATURE_COLUMNS_V3]
    y = ho[TARGET].to_numpy()
    full = model.predict_full(X, ho["hist_segment"])
    p_v3, p_hit, p_v1 = full["prediction"].to_numpy(), full["hit_probability"].to_numpy(), v1.predict(X)

    def mae_block(pred):
        t = mae_tables(ho, y, pred)
        t["level_bin"] = {k: {"mae": v["mae"], "n": v["n"]} for k, v in dm.bias_by_level(pred, y).items()}
        return t

    dparams = {"top_frac": float(c["decision"]["top_frac"]), "bottom_frac": float(c["decision"]["bottom_frac"]),
               "t_hit": float(params["v3"]["T_HIT"]), "empty_threshold": float(c["decision"]["empty_threshold"]),
               "min_cinema_rows": int(c["decision"]["min_cinema_rows"])}
    coverage = {}
    for alpha in c["conformal"]["alphas"]:
        coverage[f"{int(round((1 - alpha) * 100))}"] = coverage_report(model.conformal, p_v3, y, ho["hist_segment"], alpha)
    boot = date_block_bootstrap_gain(ho, y, p_v3, p_v1, int(c["promotion"]["n_boot"]), int(c["seed"]), float(c["promotion"]["ci"]))
    result = {
        "label": label, "n_rows": int(len(ho)), "candidate": model.meta.get("candidate"), "anchor": model.meta.get("anchor"),
        "gate_verdict_saved_before_scoring": json.loads(out_path(params, "gate", root).read_text(encoding="utf-8"))["champion_verdict"],
        "mae": {"v3": mae_block(p_v3), "v1_rule": mae_block(p_v1)},
        "bias_by_level": {"v3": dm.bias_by_level(p_v3, y), "v1_rule": dm.bias_by_level(p_v1, y)},
        "bootstrap_gain_v3_vs_v1": boot,
        "decision_metrics": dm.compare({"v1_rule": p_v1, "v3_point": p_v3, "v3_hit_prob": p_hit}, y, ho["date"],
                                       ho["cinema_code"], **dparams),
        "conformal_coverage": coverage,
    }
    write_json(out_path(params, "final_report", root), result)
    marker.write_text(json.dumps({"status": "scored", "label": label, "rows": int(len(ho)),
                                  "scored": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                  "result_file": c["paths"]["final_report"]}, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
