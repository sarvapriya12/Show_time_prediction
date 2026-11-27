"""Stage 1+2: check the data, clean it, train v1 with MLflow, register it.

Run from the repo root:   python -m showtime.train [--reset]
`--reset` deletes mlflow.db and mlartifacts/ first (use it for a clean rerun).
"""
from __future__ import annotations

import argparse
import json
import logging

import mlflow
import pandas as pd

from showtime import modeling, tracking
from showtime.cleaning import clean_train
from showtime.config import load_params, resolve, sha256_of
from showtime.data_checks import run_all_checks

log = logging.getLogger("showtime.train")


def load_raw(params: dict):
    p = params["paths"]
    return (pd.read_csv(resolve(p["raw_train"])), pd.read_csv(resolve(p["raw_later"])),
            pd.read_csv(resolve(p["holdout"])))


def main(reset: bool = False) -> dict:
    params = load_params()
    cols, seed = params["columns"], params["seed"]
    train_raw, later, holdout = load_raw(params)

    issues = run_all_checks(train_raw, later, holdout, params)
    out = resolve("reports/data_issues.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(issues, indent=2, default=str), encoding="utf-8")

    clean = clean_train(train_raw, issues, cols)
    log.info("cleaned train: %d -> %d rows", len(train_raw), len(clean))
    fit_df, val_df = modeling.time_split(clean, cols["date"], params["validation"]["holdout_fraction"])
    X_cols = modeling.feature_columns(cols)

    data_sha = sha256_of(resolve(params["paths"]["raw_train"]))
    exp_id = tracking.setup_mlflow(params, reset=reset)

    results = []
    for exp in params["experiments"]:
        with mlflow.start_run(experiment_id=exp_id, run_name=exp["name"]) as run:
            mlflow.log_params({"data_sha256": data_sha, "model": exp["model"], "seed": seed,
                               "n_train_rows_clean": len(clean), "stage": "v1",
                               **{f"hp_{k}": v for k, v in exp["params"].items()}})
            # score on the newest 20% of train, then refit on everything
            pipe = modeling.build_pipeline(exp["model"], exp["params"], cols, seed).fit(fit_df[X_cols], fit_df[cols["target"]])
            mae_val = modeling.mae(pipe, val_df, cols)
            mlflow.log_metric("mae_val", mae_val)
            final = modeling.build_pipeline(exp["model"], exp["params"], cols, seed).fit(clean[X_cols], clean[cols["target"]])
            mlflow.log_metric("mae_train_full", modeling.mae(final, clean, cols))
            tracking.log_sklearn_model(final, clean[X_cols].head(5), params)
            results.append({"name": exp["name"], "run_id": run.info.run_id, "mae_val": mae_val})
            log.info("%-24s mae_val=%.4f run=%s", exp["name"], mae_val, run.info.run_id)

    best = min(results, key=lambda r: r["mae_val"])
    version = tracking.register(best["run_id"], params)      # first registration = version 1
    tracking.set_champion(version, params)
    path = tracking.export_champion(params)
    log.info("v1 = %s (run %s, version %s) -> %s", best["name"], best["run_id"], version, path)
    return {"best": best, "version": version, "issues": issues}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    main(ap.parse_args().reset)
