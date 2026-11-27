"""Stage 4: drift, retrain v2, the promotion rule, holdout predictions, findings.

Run after `python -m showtime.train`:   python -m showtime.monitor
"""
from __future__ import annotations

import json
import logging

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient

from showtime import modeling, tracking
from showtime.cleaning import clean_train, prepare_later
from showtime.config import load_params, resolve, sha256_of
from showtime.monitoring import decide, mae_by_group, psi_table
from showtime.report import build_findings, write_findings
from showtime.train import load_raw

log = logging.getLogger("showtime.monitor")


def main() -> dict:
    params = load_params()
    cols, seed, mon = params["columns"], params["seed"], params["monitoring"]
    X_cols = modeling.feature_columns(cols)
    train_raw, later_raw, holdout = load_raw(params)
    issues = json.loads(resolve("reports/data_issues.json").read_text(encoding="utf-8"))
    clean = clean_train(train_raw, issues, cols)
    later = prepare_later(later_raw, issues, cols)

    exp_id = tracking.setup_mlflow(params)
    client = MlflowClient()
    name = params["mlflow"]["registered_model_name"]

    # ---- v1 = registered version 1 -------------------------------------
    v1_mv = client.get_model_version(name, "1")
    v1_run = client.get_run(v1_mv.run_id) if v1_mv.run_id else None
    v1 = tracking.load_version("1", params)

    # ---- 1. PSI per numeric column (cleaned train vs later) -------------
    psis = psi_table(clean, later, cols["numeric"], mon["psi_bins"])
    most_drifted = max(psis, key=psis.get)

    # ---- 2. v1's MAE on later.csv, per location -------------------------
    pred_later = modeling.predict_clipped(v1, later[X_cols])
    by_group = mae_by_group(later[cols["target"]], pred_later, later[cols["group"]])
    worst = max(by_group, key=by_group.get)
    mae_v1_later = modeling.mae(v1, later, cols)

    # ---- 3. retrain v2 on train + first 70% of later; compare on last 30% -
    cut = int(len(later) * mon["later_train_fraction"])
    later_fit, later_check = later.iloc[:cut], later.iloc[cut:]
    combined = pd.concat([clean, later_fit], ignore_index=True)
    best_name = v1_run.info.run_name if v1_run else None
    cfg = next(e for e in params["experiments"] if e["name"] == best_name)   # same settings as v1
    v2 = modeling.build_pipeline(cfg["model"], cfg["params"], cols, seed).fit(combined[X_cols], combined[cols["target"]])
    mae_v1_check = modeling.mae(v1, later_check, cols)
    mae_v2_check = modeling.mae(v2, later_check, cols)

    with mlflow.start_run(experiment_id=exp_id, run_name=f"{cfg['name']}_v2_retrain") as run:
        mlflow.log_params({"data_sha256": sha256_of(resolve(params["paths"]["raw_train"])),
                           "later_sha256": sha256_of(resolve(params["paths"]["raw_later"])),
                           "model": cfg["model"], "seed": seed, "stage": "v2",
                           "n_train_rows": len(combined), "later_rows_used": len(later_fit),
                           **{f"hp_{k}": v for k, v in cfg["params"].items()}})
        mlflow.log_metrics({"mae_v1_on_check": mae_v1_check, "mae_v2_on_check": mae_v2_check,
                            "mae_later_v1_full": mae_v1_later})
        tracking.log_sklearn_model(v2, combined[X_cols].head(5), params)
        v2_run_id = run.info.run_id
    v2_version = tracking.register(v2_run_id, params)       # second registration = version 2

    # ---- 4. client's promotion rule -------------------------------------
    decision = decide(mae_v1_check, mae_v2_check, mon["promote_min_improvement"])
    if decision == "promote":
        tracking.set_champion(v2_version, params)
    champ = tracking.champion_version(params)
    model_path = tracking.export_champion(params)
    log.info("PSI %s", {k: round(v, 4) for k, v in psis.items()})
    log.info("MAE by group %s", {k: round(v, 3) for k, v in by_group.items()})
    log.info("check set: v1=%.4f v2=%.4f -> %s (champion = version %s)", mae_v1_check, mae_v2_check, decision, champ)

    # ---- 5. holdout predictions with the champion -----------------------
    champion = joblib.load(model_path)
    preds = modeling.predict_clipped(champion, holdout[X_cols])
    out = resolve(params["paths"]["predictions"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record_id": holdout[cols["id"]], "prediction": preds.round(4)}).to_csv(out, index=False)

    # ---- findings.yaml ---------------------------------------------------
    r = lambda x: round(float(x), 4)
    findings = build_findings(
        "G115", "MP307", issues,
        tracking={"experiment_name": params["mlflow"]["experiment_name"], "best_run_id": v1_mv.run_id,
                  "registered_model_name": name, "champion_version": int(champ)},
        monitoring={"psi": {k: r(v) for k, v in psis.items()}, "most_drifted_feature": most_drifted,
                    "mae_by_group": {k: r(v) for k, v in by_group.items()}, "worst_served_group": worst,
                    "mae_v1_on_check": r(mae_v1_check), "mae_v2_on_check": r(mae_v2_check),
                    "decision": decision})
    write_findings(findings, resolve(params["paths"]["findings"]))
    resolve(params["paths"]["monitoring_report"]).write_text(json.dumps(
        {**findings["monitoring"], "n_later_fit": len(later_fit), "n_check": len(later_check),
         "v2_run_id": v2_run_id, "v2_version": v2_version, "mae_v1_on_all_later": r(mae_v1_later)}, indent=2), encoding="utf-8")
    return findings


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
