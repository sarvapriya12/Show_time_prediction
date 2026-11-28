"""DVC stage `train` (`python -m showtime.train [--reset]`).

Order (honesty rules of the contract):
  1. baselines and candidates are scored by rolling-origin CV on the TRAIN split only (tune.py);
  2. v1 = lowest mean CV MAE among the estimator candidates; refit on ALL train-split rows; registered as version 1
     with alias `champion` and tag stage=v1; reports/model_selection.json is written;
  3. ONLY THEN the holdout is scored, once, for v1 and the baselines (the gate is reported even if it is missed).
`later` and `holdout` labels are never used for training in v1.
Re-running without --reset reuses the existing v1 (found by its stage tag) and does nothing else.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.base import clone

from showtime import baselines as bl
from showtime import tracking, tune
from showtime.config import load_params, resolve
from showtime.eda import jsonable
from showtime.evaluate import (date_block_bootstrap_gain, gate_verdict, mae, mae_by, mae_tables,
                               permutation_importance)
from showtime.features import FEATURE_COLUMNS

log = logging.getLogger("showtime.train")
FEATURES_PATH = "data/processed/features.parquet"


# ----------------------------------------------------------------------------- helpers
def load_frames(params: dict, df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, later, holdout) rows of the features table, each with a fresh 0..n-1 index."""
    if df is None:
        df = pd.read_parquet(resolve(FEATURES_PATH))
    parts = [df[df["split"] == s].sort_values(["date", "record_id"], kind="stable").reset_index(drop=True)
             for s in ("train", "later", "holdout")]
    return parts[0], parts[1], parts[2]


def cv_row(name: str, res: dict, train: pd.DataFrame, target: str, **extra) -> dict:
    oof = train.iloc[res["oof_idx"]]
    seg = mae_by(oof, oof[target], res["oof_pred"], "hist_segment")
    return {"name": name, "mae_cv_mean": res["mae_cv_mean"], "fold_mae": res["fold_mae"],
            "cv_mae_by_hist_segment": seg, **extra}


def select_v1(rows: list[dict]) -> dict:
    """Lowest mean CV MAE among the estimator candidates (ties: first in the list)."""
    return min(rows, key=lambda r: r["mae_cv_mean"])


def already_registered(params: dict) -> str | None:
    """Version of an existing v1 (stage tag), or None."""
    return tracking.find_version_by_stage(params, "v1")


# ----------------------------------------------------------------------------- the pipeline
def run(params: dict, reset: bool = False, root=None, n_trials: int | None = None,
        df: pd.DataFrame | None = None, write_reports: bool = True, export: bool = True) -> dict:
    t_start = time.perf_counter()
    c = params["contract"]
    target = c["target"]
    seed = int(params["seed"])
    tracking.setup_mlflow(params, reset=reset, root=root)

    existing = already_registered(params)
    if existing is not None:
        log.info("v1 already registered as version %s (stage tag); nothing to do, holdout is not re-scored", existing)
        if export:
            tracking.export_champion(params)
        return {"status": "reused", "version": existing}

    train, later, holdout = load_frames(params, df)
    rows_info = {"n_train_rows": len(train), "n_later_rows": len(later), "n_holdout_rows": len(holdout)}
    log.info("rows %s", rows_info)

    # ---- 1. baselines: CV on train, one MLflow run each
    cv_rows: list[dict] = []
    baseline_runs: dict[str, str] = {}
    for cand in tune.baseline_candidates(target):
        res = tune.cross_validate(cand["fit_predict"], train, params, target)
        with tracking.start_run(cand["name"], params, tags={"kind": "baseline", "stage": "baseline"}) as run_:
            tracking.log_params({"model": cand["baseline"], "fitted_on": "train_split_labels", **rows_info})
            tracking.log_metrics({**{f"mae_cv_{k}": v for k, v in res["fold_mae"].items()},
                                  "mae_cv_mean": res["mae_cv_mean"]})
        baseline_runs[cand["baseline"]] = run_.info.run_id
        cv_rows.append(cv_row(cand["name"], res, train, target, kind="baseline", run_id=run_.info.run_id))
        log.info("baseline %-26s mae_cv_mean=%.4f", cand["name"], res["mae_cv_mean"])

    # ---- 2. Optuna over LightGBM l1, once per target mode (direct, residual); nested child runs per trial
    n_tr = n_trials or c["optuna_trials"]
    studies: dict[str, dict] = {}
    for mode, resid in (("direct", False), ("resid", True)):
        with tracking.start_run(f"optuna_lightgbm_l1_{mode}", params, tags={"kind": "optuna_study", "target_mode": mode}):
            tracking.log_params({"sampler": "TPE", "seed": seed, "n_trials": n_tr, "residual": resid,
                                 "objective": "mean rolling-CV MAE (train split)", **rows_info})
            best, trials = tune.run_optuna(train, params, target, n_trials=n_trials, residual=resid)
            best_trial = min(trials, key=lambda t: t["mae_cv_mean"])
            tracking.log_params({f"best_{k}": v for k, v in best.items()})
            tracking.log_metrics({"mae_cv_best_trial": best_trial["mae_cv_mean"]})
        studies[mode] = {"best_sampled_params": best, "best_trial_mae_cv_mean": best_trial["mae_cv_mean"],
                         "n_trials": len(trials), "trials": trials}

    candidates = tune.build_candidates(studies['direct']['best_sampled_params'],
                                       studies['resid']['best_sampled_params'], params, target)
    est_rows: list[dict] = []
    for cand in candidates:
        res = tune.cross_validate(tune.sk_fit_predict(cand["make"], target), train, params, target)
        with tracking.start_run(cand["name"], params, tags={"kind": "candidate", "stage": "candidate"}) as run_:
            tracking.log_params({"model": cand["model"], "residual": cand["residual"],
                                 "drop_columns": cand["drop_columns"], **cand["settings"], **rows_info})
            tracking.log_metrics({**{f"mae_cv_{k}": v for k, v in res["fold_mae"].items()},
                                  "mae_cv_mean": res["mae_cv_mean"]})
        row = cv_row(cand["name"], res, train, target, kind="candidate", model=cand["model"],
                     residual=cand["residual"], drop_columns=cand["drop_columns"], settings=cand["settings"],
                     run_id=run_.info.run_id)
        est_rows.append(row)
        cv_rows.append(row)
        log.info("candidate %-26s mae_cv_mean=%.4f", cand["name"], res["mae_cv_mean"])

    # ---- 3. select v1 by CV only, refit on ALL train rows
    best_row = select_v1(est_rows)
    cand = next(x for x in candidates if x["name"] == best_row["name"])
    est = cand["make"]()
    est.fit(train[FEATURE_COLUMNS], train[target])
    mae_train = mae(train[target], est.predict(train[FEATURE_COLUMNS]))

    # permutation importance on the last CV validation fold (CV data only)
    last = tune.cv_folds(train, params)[-1]
    f_tr, f_va = train.iloc[last["train_idx"]], train.iloc[last["valid_idx"]]
    max_rows = int(params["train"]["permutation"]["max_rows"])
    if len(f_va) > max_rows:
        f_va = f_va.sample(max_rows, random_state=seed)
    fold_est = cand["make"]().fit(f_tr[FEATURE_COLUMNS], f_tr[target])
    importance = permutation_importance(fold_est, f_va[FEATURE_COLUMNS], f_va[target],
                                        n_repeats=int(params["train"]["permutation"]["n_repeats"]), seed=seed)

    selection = {
        "selection_rule": "lowest mean rolling-origin CV MAE (3 expanding folds Jun/Jul/Aug 2018, 7-day embargo) "
                          "on the TRAIN split, among estimator candidates (models, residual/direct, with/without "
                          "planned_shows, LagBaselineRegressor). Baseline functions are CV'd but not registrable.",
        "selected": best_row["name"], "selected_mae_cv_mean": best_row["mae_cv_mean"],
        "selected_settings": cand["settings"], "selected_drop_columns": cand["drop_columns"],
        "selected_residual": cand["residual"],
        "ranking": [{"name": r["name"], "mae_cv_mean": r["mae_cv_mean"]}
                    for r in sorted(est_rows, key=lambda r: r["mae_cv_mean"])],
        "optuna": {"seed": seed, "space": params["train"]["lightgbm"]["space"], "studies": studies,
                   "note": "one TPE study per target mode, run with planned_shows; the without-planned_shows "
                           "candidates reuse the same settings; HistGB / Ridge use the fixed settings in params train"},
        "rows": rows_info, "labels_used_for_selection": "train split only",
    }
    if write_reports:
        _write_json(params["train"]["reports"]["model_selection"], selection)

    # ---- 4. final v1 run: log, register, alias champion
    with tracking.start_run(f"v1_{best_row['name']}", params,
                            tags={"kind": "final", "stage": "v1", "candidate": best_row["name"]}) as v1_run:
        tracking.log_params({"model": cand["model"], "candidate": best_row["name"], "residual": cand["residual"],
                             "drop_columns": cand["drop_columns"], "labels": "train split only", **cand["settings"],
                             **rows_info, "seed": seed})
        tracking.log_metrics({**{f"mae_cv_{k}": v for k, v in best_row["fold_mae"].items()},
                              "mae_cv_mean": best_row["mae_cv_mean"], "mae_train": mae_train})
        tracking.log_sklearn_model(est, train[FEATURE_COLUMNS].head(5), params)
    v1_run_id = v1_run.info.run_id
    version = tracking.register(v1_run_id, params, "v1")
    tracking.set_champion(version, params)
    log.info("registered %s as version %s (champion)", best_row["name"], version)

    # ======================= HOLDOUT: scored ONCE from here on =======================
    y_ho = holdout[target]
    X_ho = holdout[FEATURE_COLUMNS]
    pred_v1 = est.predict(X_ho)
    base_preds = bl.predict_baselines(train, holdout, target)
    holdout_tables = {"v1": mae_tables(holdout, y_ho, pred_v1)}
    for name, p in base_preds.items():
        holdout_tables[name] = mae_tables(holdout, y_ho, p)

    n_boot, ci = int(c["promotion"]["n_boot"]), float(c["promotion"]["ci"])
    boot_e = date_block_bootstrap_gain(holdout, y_ho, pred_v1, base_preds["baseline_e"], n_boot, seed, ci)
    boot_cin = date_block_bootstrap_gain(holdout, y_ho, pred_v1, base_preds["cinema_median"], n_boot, seed, ci)

    # shuffled-target control: same config, TRAIN target permuted
    rng = np.random.default_rng(seed)
    y_shuf = rng.permutation(train[target].to_numpy())
    shuf = cand["make"]().fit(train[FEATURE_COLUMNS], y_shuf)
    shuf_mae = mae(y_ho, shuf.predict(X_ho))
    shuffled = {"config": best_row["name"], "mae_holdout": shuf_mae}
    if cand["residual"] or cand["model"] == "lag_baseline":
        # diagnostic only (decided before scoring): a residual / lag config keeps the real anchor, so the control
        # is also run for the direct LightGBM counterpart that has no anchor
        direct = next(x for x in candidates if x["name"] == ("lightgbm" + ("_noplanned" if cand["drop_columns"] else "")))
        shuffled["direct_counterpart"] = {"config": direct["name"],
                                          "mae_holdout": mae(y_ho, direct["make"]().fit(train[FEATURE_COLUMNS], y_shuf)
                                                             .predict(X_ho))}

    global_mae = holdout_tables["global_median"]["overall"]
    cold = "cold_film"
    verdict = gate_verdict(holdout_tables["v1"]["overall"], boot_e,
                           holdout_tables["v1"]["hist_segment"][cold]["mae"],
                           holdout_tables["baseline_e"]["hist_segment"][cold]["mae"],
                           shuf_mae, global_mae, c["gate"])

    # log holdout metrics (v1 run and the baseline runs); metric names all start with mae_
    v1_metrics = {"mae_holdout": holdout_tables["v1"]["overall"], "mae_holdout_shuffled_target": shuf_mae,
                  "mae_holdout_bootstrap_gain_vs_baseline_e": boot_e["gain"]}
    for seg, v in holdout_tables["v1"]["hist_segment"].items():
        v1_metrics[f"mae_holdout_{seg}"] = v["mae"]
    for band, v in holdout_tables["v1"]["cinema_size_band"].items():
        v1_metrics[f"mae_holdout_band_{band}"] = v["mae"]
    with tracking.resume_run(v1_run_id):
        tracking.log_metrics(v1_metrics)
        mlflow.set_tags({"gate_passed": str(verdict["gate_passed"]), "stretch_goal_met": str(verdict["stretch_goal_met"])})
    for name, rid in baseline_runs.items():
        t = holdout_tables[name]
        with tracking.resume_run(rid):
            tracking.log_metrics({"mae_holdout": t["overall"],
                                  **{f"mae_holdout_{s}": v["mae"] for s, v in t["hist_segment"].items()}})

    # ---- export + reports
    model_path = None
    if export:
        model_path = tracking.export_champion(params)
        reloaded = joblib.load(model_path)
        assert np.allclose(reloaded.predict(X_ho.head(50)), pred_v1[:50]), "exported model does not match"

    evaluation = {
        "v1": {"version": version, "run_id": v1_run_id, "candidate": best_row["name"],
               "mae_cv_mean": best_row["mae_cv_mean"], "mae_train": mae_train},
        "holdout_scored_once": True,
        "cv_table": sorted(cv_rows, key=lambda r: r["mae_cv_mean"]),
        "ablation": _ablation(est_rows),
        "permutation_importance_last_cv_fold": {"fold": last["valid"], "candidate": best_row["name"],
                                                "importance_mae_increase": importance},
        "holdout": holdout_tables,
        "bootstrap": {"v1_vs_baseline_e": boot_e, "v1_vs_cinema_median": boot_cin},
        "shuffled_target_control": shuffled,
        "gate": verdict,
        "artifact_location": tracking.artifact_location_info(params),
        "data_sha256": tracking.data_sha256(params),
        "rows": rows_info, "runtime_seconds": round(time.perf_counter() - t_start, 1),
    }
    if write_reports:
        _write_json(params["train"]["reports"]["evaluation"], evaluation)
    return {"status": "trained", "version": version, "evaluation": evaluation, "selection": selection,
            "model_path": str(model_path) if model_path else None}


def _ablation(est_rows: list[dict]) -> list[dict]:
    """With vs without planned_shows for every model family (CV mean MAE)."""
    by = {r["name"]: r for r in est_rows}
    out = []
    for r in est_rows:
        if r["name"].endswith("_noplanned"):
            full = by.get(r["name"][: -len("_noplanned")])
            if full:
                out.append({"model": full["name"], "mae_cv_mean_with_planned_shows": full["mae_cv_mean"],
                            "mae_cv_mean_without_planned_shows": r["mae_cv_mean"],
                            "planned_shows_gain": full["mae_cv_mean"] - r["mae_cv_mean"]})
    return out


def _write_json(rel_path: str, obj: dict) -> None:
    path = resolve(rel_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2) + "\n", encoding="utf-8")
    log.info("wrote %s", path)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reset", action="store_true", help="delete mlflow.db and mlartifacts first")
    ap.add_argument("--trials", type=int, default=None, help="override contract.optuna_trials (development only)")
    args = ap.parse_args(argv)
    out = run(load_params(), reset=args.reset, n_trials=args.trials)
    if out["status"] == "trained":
        g = out["evaluation"]["gate"]
        log.info("holdout MAE %.4f | gate %s %s | stretch %s", g["values"]["mae_model"],
                 "PASSED" if g["gate_passed"] else "NOT PASSED", g["clauses"], g["stretch_goal_met"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
