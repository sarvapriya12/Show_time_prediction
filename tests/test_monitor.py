"""monitor.run end to end on a synthetic features frame (tmp sqlite DB, tmp output files; the repo files are untouched)."""
import copy
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient

from showtime import monitor, monitoring, tracking
from showtime.config import load_params
from showtime.estimators import LagBaselineRegressor
from showtime.features import FEATURE_COLUMNS
from tests.synth import make_feature_frame, with_split

SHA = "1" * 64
ISSUES = json.loads((Path(__file__).resolve().parents[1] / "reports" / "data_issues.json").read_text(encoding="utf-8"))
SELECTION = {
    "ranking": [{"name": "lag_baseline", "mae_cv_mean": 1.0}, {"name": "lightgbm_resid", "mae_cv_mean": 1.1},
                {"name": "ridge_a1", "mae_cv_mean": 2.0}],
    "optuna": {"studies": {m: {"best_sampled_params": {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7,
                                                        "min_child_samples": 5}} for m in ("direct", "resid")}},
}


@pytest.fixture
def env(monkeypatch, tmp_path):
    p = copy.deepcopy(load_params())
    monkeypatch.setattr(tracking, "data_sha256", lambda params: SHA)
    p["train"]["n_jobs"] = 2
    p["contract"]["promotion"]["n_boot"] = 100
    p["paths"].update({"predictions": str(tmp_path / "out" / "preds.csv"),
                       "monitoring_report": str(tmp_path / "out" / "monitoring.json"),
                       "findings": str(tmp_path / "out" / "findings.yaml"),
                       "model_path": str(tmp_path / "out" / "model.joblib")})
    old = mlflow.get_tracking_uri()
    root = tmp_path / "ml"
    tracking.setup_mlflow(p, reset=True, root=root)
    df = with_split(make_feature_frame(2500, seed=3, start="2018-02-21", end="2018-11-04"), p)
    # v1 = the lag rule trained on train rows, registered as version 1 / champion
    tr = df[df["split"] == "train"]
    v1 = LagBaselineRegressor().fit(tr[FEATURE_COLUMNS], tr["occu_perc"])
    with tracking.start_run("v1_lag_baseline", p, tags={"stage": "v1"}) as run:
        tracking.log_metrics({"mae_cv_mean": 1.0})
        tracking.log_sklearn_model(v1, tr[FEATURE_COLUMNS].head(3), p)
    assert tracking.register(run.info.run_id, p, "v1") == "1"
    tracking.set_champion("1", p)
    yield p, root, df, run.info.run_id
    mlflow.set_tracking_uri(old)
    mlflow.end_run()


def _go(p, root, df, **kw):
    return monitor.run(p, root=root, df=df, selection=SELECTION, issues=ISSUES, min_group_rows=20, **kw)


def _versions(p):
    return MlflowClient().search_model_versions(f"name='{p['mlflow']['registered_model_name']}'")


def _n_runs(p):
    c = MlflowClient()
    return len(c.search_runs([c.get_experiment_by_name(p["mlflow"]["experiment_name"]).experiment_id], max_results=1000))


@pytest.mark.parametrize("forced", ["promote", "keep"])
def test_monitor_registers_v2_is_idempotent_and_alias_follows_the_decision(env, monkeypatch, forced):
    p, root, df, v1_run = env
    monkeypatch.setattr(monitor.monitoring, "decide", lambda *a, **k: forced)
    out = _go(p, root, df)
    versions = _versions(p)
    assert sorted(int(v.version) for v in versions) == [1, 2]
    assert {str(v.version): v.tags["stage"] for v in versions} == {"1": "v1", "2": "v2"}
    champion = tracking.champion_version(p)
    assert champion == ("2" if forced == "promote" else "1") == out["champion_version"]
    assert out["decision"] == forced and out["v2_version"] == "2" and not out["v2_reused_existing_run"]
    v2_run = MlflowClient().get_run(out["v2_run_id"])
    assert v2_run.data.params["data_sha256"] == SHA and v2_run.data.tags["stage"] == "v2"
    assert v2_run.data.params["candidate"] == "lightgbm_resid"
    assert {"mae_v1_on_check", "mae_v2_on_check", "mae_v2_embargo", "mae_v1_later_all", "mae_gain",
            "mae_gain_ci_low", "mae_gain_ci_high"} <= set(v2_run.data.metrics)
    assert all(m.startswith("mae_") for m in v2_run.data.metrics)
    n_runs = _n_runs(p)

    preds_path = p["paths"]["predictions"]
    before = open(preds_path, "rb").read()
    again = _go(p, root, df)                                  # second run: nothing new
    assert sorted(int(v.version) for v in _versions(p)) == [1, 2]
    assert _n_runs(p) == n_runs
    assert again["v2_reused_existing_run"] and again["v2_run_id"] == out["v2_run_id"]
    assert tracking.champion_version(p) == champion
    assert again["mae_v2_on_check"] == out["mae_v2_on_check"] and again["mae_v2_embargo"] == out["mae_v2_embargo"]
    assert open(preds_path, "rb").read() == before

    # predictions file: exact columns, one row per holdout row, no NaN, in [0, 100]
    pr = pd.read_csv(preds_path)
    assert list(pr.columns) == ["record_id", "prediction"]
    assert len(pr) == int((df["split"] == "holdout").sum()) == out["holdout_predictions_rows"]
    assert not pr["prediction"].isna().any() and pr["prediction"].between(0, 100).all()
    ho = df[df["split"] == "holdout"].sort_values(["date", "record_id"], kind="stable")
    assert list(pr["record_id"]) == list(monitor.record_ids(ho))
    # the exported file is the champion estimator
    exported = joblib.load(p["paths"]["model_path"])
    champ = tracking.load_version(champion, p)
    X = df[FEATURE_COLUMNS].head(100)
    np.testing.assert_allclose(exported.predict(X), champ.predict(X))
    if forced == "keep":
        assert isinstance(exported, LagBaselineRegressor)

    # reports
    mon = json.loads(open(p["paths"]["monitoring_report"], encoding="utf-8").read())
    assert mon["decision"] == forced and set(mon["psi"]) == set(monitor.psi_features()) | {"occu_perc"}
    assert "film_is_new" not in mon["psi"]
    f = yaml.safe_load(open(p["paths"]["findings"], encoding="utf-8"))
    assert f["tracking"]["best_run_id"] == v1_run and f["tracking"]["champion_version"] == int(champion)
    assert f["monitoring"]["decision"] == forced
    assert set(f["monitoring"]["mae_by_group"]) == {"small", "medium", "large", "unknown"}


def test_decision_follows_the_literal_rule(env):
    p, root, df, _ = env
    out = _go(p, root, df)
    b = out["bootstrap_gain_v2_over_v1"]
    assert out["decision"] == monitoring.decide(out["mae_v1_on_check"], out["mae_v2_on_check"], 0.10, b["ci_low"])
    assert out["n_fit_rows"] == int((df["split"] == "train").sum()) + out["n_later_fit"]
    assert out["n_later_fit"] + out["n_check"] == int((df["split"] == "later").sum())
    assert out["v2_estimator"]["name"] == "lightgbm_resid"
    assert pd.Timestamp(out["embargo_cutoff_date"]) == pd.Timestamp(out["check_dates"][0]) - pd.Timedelta(days=7)


def test_changed_configuration_is_not_reused(env):
    p, root, df, _ = env
    _go(p, root, df)
    other = copy.deepcopy(SELECTION)
    other["optuna"]["studies"]["resid"]["best_sampled_params"]["n_estimators"] = 25
    out = monitor.run(p, root=root, df=df, selection=other, issues=ISSUES, min_group_rows=20)
    assert not out["v2_reused_existing_run"] and out["v2_version"] == "3"


def test_worst_served_ignores_small_bands():
    tab = {"a": {"mae": 5.0, "n": 500}, "b": {"mae": 9.0, "n": 300}, "unknown": {"mae": 50.0, "n": 10}}
    worst, small = monitor.worst_served(tab)
    assert worst == "b" and set(small) == {"unknown"}
