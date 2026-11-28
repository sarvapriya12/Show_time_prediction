"""DVC stage `monitor` (`python -m showtime.monitor`): drift, v2 challenger, promotion rule, holdout predictions.

Steps (contract "Split A", "Promotion", "PSI"):
  a. PSI train vs later (train-quantile bins) for every numeric model feature + the target, missing-rate change;
  b. v1 (registry, stage tag v1) scored on `later`: overall, per cinema_size_band, per hist_segment;
  c. `later` is cut by date into later_fit (first 70%) and check (last 30%). v2 = the CV-best LEARNED estimator
     (settings from reports/model_selection.json, nothing is re-tuned) refit on train rows + later_fit rows;
     v2_embargo = same estimator on train rows + later rows dated <= check_start - 7 days (reported only);
  d. v1 and v2 on the check rows, date-block bootstrap of the gain, decision = monitoring.decide(...);
  e. MLflow run `v2_challenger`, registered as version 2 (tag stage=v2) either way; `promote` moves the alias
     `champion` to it, `keep` leaves it on v1. Idempotent: a stage=v2 version with the same data_sha256 and the same
     configuration fingerprint is reused (no new run, no new version);
  f. champion exported to models/model.joblib;
  g. holdout predictions of the champion -> predictions/holdout_predictions.csv (record_id,prediction). The holdout
     MAE of v1 and v2 is reported for the record only; nothing is tuned on it;
  h. reports/monitoring.json and reports/findings.yaml.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from showtime import monitoring, report, tracking, tune
from showtime.config import load_params, resolve
from showtime.eda import jsonable
from showtime.evaluate import date_block_bootstrap_gain, mae, mae_tables
from showtime.features import FEATURE_COLUMNS
from showtime.splits import later_fit_check
from showtime.train import load_frames

log = logging.getLogger("showtime.monitor")
FEATURES_PATH = "data/processed/features.parquet"
GROUP_ID, PROBLEM_ID = "G115", "MP307"
MIN_GROUP_ROWS = 100
FLAG_COLUMNS = ("film_is_new",)          # 0/1 flag: PSI is not meaningful
PSI_RULE_OF_THUMB = "PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift"


# ----------------------------------------------------------------------------- pieces
def psi_features() -> list[str]:
    return [c for c in FEATURE_COLUMNS if c not in FLAG_COLUMNS]


def drift_tables(train: pd.DataFrame, later: pd.DataFrame, target: str, bins: int) -> dict:
    feats = psi_features()
    psi_feat = monitoring.psi_table(train, later, feats, bins)
    psi_all = {**psi_feat, target: monitoring.psi(train[target], later[target], bins)}
    cols = FEATURE_COLUMNS + [target]
    change = monitoring.missing_rate_change(train, later, cols)
    return {
        "psi": psi_all, "psi_bins": bins, "psi_rule_of_thumb": PSI_RULE_OF_THUMB,
        "psi_skipped_flag_columns": list(FLAG_COLUMNS),
        "most_drifted_feature": monitoring.most_drifted(psi_feat),
        "missing_rate": {c: {"train": float(train[c].isna().mean()), "later": float(later[c].isna().mean()),
                             "change": change[c]} for c in cols},
        "n_train": int(len(train)), "n_later": int(len(later)),
    }


def worst_served(table: dict, min_rows: int = MIN_GROUP_ROWS) -> tuple[str, dict]:
    """Band with the largest MAE among cinema_size_band values with >= min_rows rows (others are listed, not ranked)."""
    ranked = {k: v for k, v in table.items() if v["n"] >= min_rows}
    if not ranked:
        raise ValueError(f"no cinema_size_band has >= {min_rows} rows")
    return max(ranked, key=lambda k: ranked[k]["mae"]), {k: v for k, v in table.items() if v["n"] < min_rows}


def pick_v2_candidate(selection: dict, params: dict, target: str) -> dict:
    """The CV-best estimator candidate that is NOT the lag baseline, rebuilt with its stored tuned settings."""
    ranking = [r["name"] for r in selection["ranking"]]
    name = next((n for n in ranking if n != "lag_baseline"), None)
    if name is None:
        raise ValueError("model_selection ranking has no learned candidate")
    studies = selection["optuna"]["studies"]
    cands = tune.build_candidates(studies["direct"]["best_sampled_params"], studies["resid"]["best_sampled_params"],
                                  params, target)
    return next(c for c in cands if c["name"] == name)


def fingerprint(cand: dict, fit_df: pd.DataFrame, target: str, params: dict, n_check: int) -> str:
    """Hash of everything that defines the v2 fit: estimator + settings + data hash + training rows and labels."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(fit_df[["record_id", target]], index=False).to_numpy().tobytes())
    cfg = {"estimator": cand["name"], "model": cand["model"], "residual": cand["residual"],
           "drop_columns": cand["drop_columns"], "settings": cand["settings"], "n_fit_rows": len(fit_df),
           "n_check_rows": n_check, "data_sha256": tracking.data_sha256(params), "seed": params["seed"],
           "later_train_fraction": params["contract"]["later_train_fraction"], "features": FEATURE_COLUMNS,
           "embargo_days": params["contract"]["embargo_days"]}
    h.update(json.dumps(cfg, sort_keys=True, default=str).encode())
    return h.hexdigest()


def find_reusable_v2(params: dict, fp: str):
    """A registered version tagged stage=v2 whose run carries the same data_sha256 and config fingerprint."""
    client = MlflowClient()
    sha = tracking.data_sha256(params)
    for v in sorted(tracking._versions(params), key=lambda v: -int(v.version)):
        if (v.tags or {}).get("stage") != "v2":
            continue
        p = client.get_run(v.run_id).data.params
        if p.get("data_sha256") == sha and p.get("config_fingerprint") == fp:
            return v
    return None


def record_ids(df: pd.DataFrame) -> pd.Series:
    """record_id = f"{film_code}_{cinema_code}_{date:%Y-%m-%d}" (same as the features table and the API)."""
    return (df["film_code"].astype(int).astype(str) + "_" + df["cinema_code"].astype(int).astype(str) + "_"
            + pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"))


def holdout_predictions(est, holdout: pd.DataFrame) -> pd.DataFrame:
    pred = np.clip(np.asarray(est.predict(holdout[FEATURE_COLUMNS]), dtype=float), 0.0, 100.0).round(4)
    out = pd.DataFrame({"record_id": record_ids(holdout).to_numpy(), "prediction": pred})
    assert not out["prediction"].isna().any(), "NaN in holdout predictions"
    assert len(out) == len(holdout), "row count differs from the holdout row count"
    return out


# ----------------------------------------------------------------------------- the pipeline
def run(params: dict, root=None, df: pd.DataFrame | None = None, selection: dict | None = None,
        issues: dict | None = None, write: bool = True, export: bool = True,
        min_group_rows: int = MIN_GROUP_ROWS) -> dict:
    """Run the whole monitor stage; returns the monitoring dict (what is written to reports/monitoring.json).

    Output paths come from params["paths"] (predictions, monitoring_report, findings, model_path); tests point them
    at a tmp dir. `df` is the features table (default: data/processed/features.parquet).
    """
    c = params["contract"]
    target = c["target"]
    seed = int(params["seed"])
    min_improvement = float(c["promotion"]["min_improvement"])
    tracking.setup_mlflow(params, reset=False, root=root)
    client = MlflowClient()
    model_name = params["mlflow"]["registered_model_name"]

    if df is None:
        df = pd.read_parquet(resolve(FEATURES_PATH))
    train, later, holdout = load_frames(params, df)
    if selection is None:
        selection = json.loads(resolve(params["train"]["reports"]["model_selection"]).read_text(encoding="utf-8"))
    if issues is None:
        issues = json.loads(resolve(c["paths"]["data_issues"]).read_text(encoding="utf-8"))

    # ---- a. drift
    drift = drift_tables(train, later, target, int(c["psi_bins"]))

    # ---- b. v1 on later
    v1_version = tracking.find_version_by_stage(params, "v1")
    if v1_version is None:
        raise RuntimeError("no registered version with tag stage=v1; run `python -m showtime.train` first")
    v1_run_id = client.get_model_version(model_name, v1_version).run_id
    v1 = tracking.load_version(v1_version, params)
    pred_v1_later = np.asarray(v1.predict(later[FEATURE_COLUMNS]), dtype=float)
    tab_v1_later = mae_tables(later, later[target], pred_v1_later)
    worst, small_groups = worst_served(tab_v1_later["cinema_size_band"], min_group_rows)

    # ---- c. split later, v2 candidate
    later_fit, check = later_fit_check(later, float(c["later_train_fraction"]))
    cand = pick_v2_candidate(selection, params, target)
    fit_df = pd.concat([train, later_fit], ignore_index=True)
    check_start = pd.to_datetime(check["date"]).min()
    emb_cut = check_start - pd.Timedelta(days=int(c["embargo_days"]))
    fp = fingerprint(cand, fit_df, target, params, len(check))
    reuse = find_reusable_v2(params, fp)
    log.info("v2 candidate %s (%s); fit rows %d (train %d + later_fit %d), check rows %d from %s",
             cand["name"], cand["settings"], len(fit_df), len(train), len(later_fit), len(check), check_start.date())

    if reuse is not None:
        v2_version = str(reuse.version)
        v2_run_id = reuse.run_id
        v2 = tracking.load_version(v2_version, params)
        mae_v2_embargo = client.get_run(v2_run_id).data.metrics["mae_v2_embargo"]
        log.info("reusing registered v2 (version %s, run %s): no new run", v2_version, v2_run_id)
    else:
        v2 = cand["make"]().fit(fit_df[FEATURE_COLUMNS], fit_df[target])
        emb_df = pd.concat([train, later[pd.to_datetime(later["date"]) <= emb_cut]], ignore_index=True)
        v2_emb = cand["make"]().fit(emb_df[FEATURE_COLUMNS], emb_df[target])
        mae_v2_embargo = mae(check[target], v2_emb.predict(check[FEATURE_COLUMNS]))
        n_embargo_rows = len(emb_df)

    # ---- d. check rows, bootstrap, decision
    y_chk = check[target].to_numpy()
    pred_v1_chk = np.asarray(v1.predict(check[FEATURE_COLUMNS]), dtype=float)
    pred_v2_chk = np.asarray(v2.predict(check[FEATURE_COLUMNS]), dtype=float)
    mae_v1_chk, mae_v2_chk = mae(y_chk, pred_v1_chk), mae(y_chk, pred_v2_chk)
    boot = date_block_bootstrap_gain(check, y_chk, pred_v2_chk, pred_v1_chk, int(c["promotion"]["n_boot"]), seed,
                                     float(c["promotion"]["ci"]))
    decision = monitoring.decide(mae_v1_chk, mae_v2_chk, min_improvement, boot["ci_low"])
    rule = (f"promote iff MAE(v2) <= (1 - {min_improvement}) x MAE(v1) on the check rows AND the lower bound of the "
            f"{int(float(c['promotion']['ci']) * 100)}% date-block bootstrap CI of the gain (1 - MAE_v2/MAE_v1) is > 0")
    mae_v1_later_all = tab_v1_later["overall"]
    log.info("check rows: MAE v1 %.4f, v2 %.4f (embargo %.4f), gain %.4f CI [%.4f, %.4f] -> %s",
             mae_v1_chk, mae_v2_chk, mae_v2_embargo, boot["gain"], boot["ci_low"], boot["ci_high"], decision)

    # ---- e. MLflow
    if reuse is None:
        with tracking.start_run("v2_challenger", params, tags={"kind": "final", "stage": "v2",
                                                                "candidate": cand["name"], "decision": decision}) as run_:
            tracking.log_params({
                "model": cand["model"], "candidate": cand["name"], "residual": cand["residual"],
                "drop_columns": cand["drop_columns"], **cand["settings"], "seed": seed,
                "labels": "train split + first later_train_fraction of later (by date)",
                "config_fingerprint": fp, "n_fit_rows": len(fit_df), "n_train_rows": len(train),
                "n_later_fit_rows": len(later_fit), "n_check_rows": len(check), "n_later_rows": len(later),
                "n_holdout_rows": len(holdout), "n_embargo_fit_rows": n_embargo_rows,
                "later_train_fraction": c["later_train_fraction"], "check_start": check_start.date(),
                "embargo_days": c["embargo_days"], "min_improvement": min_improvement,
                "n_boot": boot["n_boot"], "decision": decision})
            tracking.log_metrics({
                "mae_v1_on_check": mae_v1_chk, "mae_v2_on_check": mae_v2_chk, "mae_v2_embargo": mae_v2_embargo,
                "mae_v1_later_all": mae_v1_later_all, "mae_gain": boot["gain"],
                "mae_gain_ci_low": boot["ci_low"], "mae_gain_ci_high": boot["ci_high"]})
            tracking.log_sklearn_model(v2, fit_df[FEATURE_COLUMNS].head(5), params)
        v2_run_id = run_.info.run_id
        v2_version = tracking.register(v2_run_id, params, "v2")
        log.info("registered v2 as version %s", v2_version)

    champion = v2_version if decision == "promote" else v1_version
    tracking.set_champion(champion, params)
    champion_est = v2 if champion == v2_version else v1
    log.info("decision %s -> champion = version %s", decision, champion)

    # ---- f. export the champion
    model_path = None
    if export:
        model_path = tracking.export_champion(params)
        exported = joblib.load(model_path)
        probe = holdout[FEATURE_COLUMNS].head(200)
        assert np.allclose(exported.predict(probe), champion_est.predict(probe)), "exported model != champion"
        champion_est = exported

    # ---- g. holdout predictions (champion) + the holdout MAE of v1 and v2 for the record
    preds = holdout_predictions(champion_est, holdout)
    pred_path = resolve(params["paths"]["predictions"])
    y_ho = holdout[target].to_numpy()
    holdout_mae = {"v1": mae(y_ho, np.clip(v1.predict(holdout[FEATURE_COLUMNS]), 0, 100)),
                   "v2": mae(y_ho, np.clip(v2.predict(holdout[FEATURE_COLUMNS]), 0, 100)),
                   "champion": mae(y_ho, preds["prediction"].to_numpy()),
                   "champion_version": champion, "n": int(len(holdout)),
                   "note": "for the record only; the decision and the settings were fixed before the holdout was read"}
    if write:
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(pred_path, index=False, lineterminator="\n")

    # ---- h. reports
    tab_v1_chk = mae_tables(check, y_chk, pred_v1_chk)
    tab_v2_chk = mae_tables(check, y_chk, pred_v2_chk)
    monitoring_doc = {
        **drift,
        "mae_v1_later": {**tab_v1_later, "worst_served_group": worst,
                         "worst_served_rule": f"largest MAE among cinema_size_band values with >= {min_group_rows} rows",
                         "bands_below_min_rows_not_ranked": small_groups},
        "mae_by_group": {k: v["mae"] for k, v in tab_v1_later["cinema_size_band"].items()},
        "worst_served_group": worst,
        "mae_v1_on_check": mae_v1_chk, "mae_v2_on_check": mae_v2_chk, "mae_v2_embargo": mae_v2_embargo,
        "mae_v1_check_tables": tab_v1_chk, "mae_v2_check_tables": tab_v2_chk,
        "bootstrap_gain_v2_over_v1": boot,
        "decision": decision, "decision_rule": rule, "min_improvement": min_improvement,
        "threshold_mae_v2": mae_v1_chk * (1 - min_improvement),
        "n_later_fit": int(len(later_fit)), "n_check": int(len(check)), "n_fit_rows": int(len(fit_df)),
        "later_fit_dates": [str(pd.to_datetime(later_fit["date"]).min().date()),
                            str(pd.to_datetime(later_fit["date"]).max().date())],
        "check_dates": [str(check_start.date()), str(pd.to_datetime(check["date"]).max().date())],
        "embargo_cutoff_date": str(emb_cut.date()),
        "v2_estimator": {"name": cand["name"], "model": cand["model"], "residual": cand["residual"],
                         "drop_columns": cand["drop_columns"], "settings": cand["settings"],
                         "selection": "CV-best non-baseline estimator in reports/model_selection.json; not re-tuned"},
        "v1_version": v1_version, "v1_run_id": v1_run_id, "v2_version": v2_version, "v2_run_id": v2_run_id,
        "v2_reused_existing_run": reuse is not None, "champion_version": champion,
        "holdout_mae": holdout_mae, "holdout_predictions_rows": int(len(preds)),
        "data_sha256": tracking.data_sha256(params),
    }
    findings = report.build_findings(GROUP_ID, PROBLEM_ID, issues, {
        "experiment_name": params["mlflow"]["experiment_name"], "best_run_id": v1_run_id,
        "registered_model_name": model_name, "champion_version": champion,
    }, {
        "psi": drift["psi"], "most_drifted_feature": drift["most_drifted_feature"],
        "mae_by_group": monitoring_doc["mae_by_group"], "worst_served_group": worst,
        "mae_v1_on_check": mae_v1_chk, "mae_v2_on_check": mae_v2_chk, "decision": decision,
    })
    if write:
        mpath = resolve(params["paths"]["monitoring_report"])
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(jsonable(monitoring_doc), indent=2) + "\n", encoding="utf-8")
        report.write_findings(findings, resolve(params["paths"]["findings"]))
    monitoring_doc["_findings"] = findings
    monitoring_doc["_model_path"] = str(model_path) if model_path else None
    return monitoring_doc


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = run(load_params())
    ho = out["holdout_mae"]
    log.info("decision %s | champion version %s | holdout MAE (record only): v1 %.4f, v2 %.4f",
             out["decision"], out["champion_version"], ho["v1"], ho["v2"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
