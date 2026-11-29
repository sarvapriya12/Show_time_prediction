"""MLflow tests use a tmp sqlite DB and artifact dir (SHOWTIME_MLFLOW_ROOT / root=); the repo's mlflow.db is not touched."""
import copy
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient

from showtime import tracking, train
from showtime.config import ROOT, load_params
from showtime.estimators import LagBaselineRegressor
from showtime.features import FEATURE_COLUMNS
from tests.synth import make_feature_frame, with_split

SHA = "0" * 64


@pytest.fixture
def params(monkeypatch):
    p = copy.deepcopy(load_params())
    monkeypatch.setattr(tracking, "data_sha256", lambda params: SHA)      # mock sha: no raw parquet needed
    return p


@pytest.fixture
def mlroot(tmp_path):
    old = mlflow.get_tracking_uri()
    yield tmp_path
    mlflow.set_tracking_uri(old)
    mlflow.end_run()


def _fitted():
    df = make_feature_frame(60, seed=5)
    return LagBaselineRegressor().fit(df[FEATURE_COLUMNS], df["occu_perc"]), df[FEATURE_COLUMNS]


def _log_model_run(params, name="r"):
    est, X = _fitted()
    with tracking.start_run(name, params) as run:
        tracking.log_metrics({"mae_cv_mean": 1.0})
        tracking.log_sklearn_model(est, X.head(3), params)
    return run.info.run_id, X


def test_setup_uses_tmp_root_and_leaves_repo_db_alone(params, mlroot):
    repo_db = ROOT / "mlflow.db"
    before = repo_db.stat().st_mtime_ns if repo_db.exists() else None
    tracking.setup_mlflow(params, reset=True, root=mlroot)
    assert (mlroot / "mlflow.db").exists()
    after = repo_db.stat().st_mtime_ns if repo_db.exists() else None
    assert before == after
    info = tracking.artifact_location_info(params)
    assert str(mlroot).replace("\\", "/") in info["artifact_location"].replace("\\", "/")


def test_register_twice_gives_one_version_and_stage_tag(params, mlroot):
    tracking.setup_mlflow(params, reset=True, root=mlroot)
    run_id, X = _log_model_run(params)
    v1 = tracking.register(run_id, params, "v1")
    v1_again = tracking.register(run_id, params, "v1")
    assert v1 == v1_again == "1"
    versions = MlflowClient().search_model_versions(f"name='{params['mlflow']['registered_model_name']}'")
    assert len(versions) == 1
    assert versions[0].tags["stage"] == "v1"
    assert MlflowClient().get_run(run_id).data.tags["stage"] == "v1"
    assert tracking.find_version_by_stage(params, "v1") == "1"
    assert tracking.find_version_by_stage(params, "v2") is None


def test_champion_alias_load_and_export(params, mlroot):
    tracking.setup_mlflow(params, reset=True, root=mlroot)
    run_id, X = _log_model_run(params)
    version = tracking.register(run_id, params, "v1")
    tracking.set_champion(version, params)
    assert tracking.champion_version(params) == version
    est = tracking.load_version(version, params)
    np.testing.assert_allclose(est.predict(X), _fitted()[0].predict(X))
    out = tracking.export_champion(params, path=mlroot / "m" / "model.joblib")
    assert np.allclose(joblib.load(out).predict(X), est.predict(X))


def test_register_rejects_unknown_stage(params, mlroot):
    tracking.setup_mlflow(params, reset=True, root=mlroot)
    run_id, _ = _log_model_run(params)
    with pytest.raises(ValueError):
        tracking.register(run_id, params, "v3")


def test_every_run_including_nested_logs_data_sha256(params, mlroot):
    tracking.setup_mlflow(params, reset=True, root=mlroot)
    with tracking.start_run("parent", params):
        with tracking.start_run("child", params, nested=True):
            tracking.log_metrics({"mae_cv_mean": 2.0})
    client = MlflowClient()
    exp = client.get_experiment_by_name(params["mlflow"]["experiment_name"])
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 2
    assert all(r.data.params["data_sha256"] == SHA for r in runs)


def test_metric_names_must_start_with_mae(params, mlroot):
    tracking.setup_mlflow(params, reset=True, root=mlroot)
    with tracking.start_run("m", params):
        with pytest.raises(ValueError):
            tracking.log_metrics({"rmse": 1.0})


def test_data_sha256_is_the_sha_of_the_raw_file(tmp_path):
    from showtime.config import sha256_of
    f = tmp_path / "raw.parquet"
    f.write_bytes(b"abc")
    import hashlib
    assert sha256_of(f) == hashlib.sha256(b"abc").hexdigest()


def _tiny_params(params):
    p = copy.deepcopy(params)
    p["train"]["lightgbm"]["space"]["n_estimators"] = {"type": "int", "low": 10, "high": 20}
    p["train"]["hist_gb"]["max_iter"] = 10
    p["train"]["ridge"]["alphas"] = [1.0]
    p["train"]["permutation"] = {"n_repeats": 1, "max_rows": 200}
    p["train"]["n_jobs"] = 2
    p["contract"]["promotion"]["n_boot"] = 50
    return p


def test_train_end_to_end_synthetic_is_idempotent_and_logs_sha_everywhere(params, mlroot):
    p = _tiny_params(params)
    df = with_split(make_feature_frame(1500, seed=11, start="2018-02-21", end="2018-11-04"), p)
    out = train.run(p, reset=True, root=mlroot, n_trials=2, df=df, write_reports=False, export=False)
    assert out["status"] == "trained" and out["version"] == "1"

    client = MlflowClient()
    exp = client.get_experiment_by_name(p["mlflow"]["experiment_name"])
    runs = client.search_runs([exp.experiment_id], max_results=1000)
    assert len(runs) >= 3 + 5 + 4                      # 5 baselines, 2 studies x 2 trials + parents, candidates, v1
    assert all(r.data.params["data_sha256"] == SHA for r in runs)
    assert all(m.startswith("mae_") for r in runs for m in r.data.metrics)
    assert str(client.get_model_version_by_alias(p["mlflow"]["registered_model_name"], "champion").version) == "1"

    ev = out["evaluation"]
    assert ev["holdout_scored_once"] and set(ev["gate"]["clauses"]) == {
        "mae_le_required", "bootstrap_ci_low_gt_0", "cold_film_not_worse_than_baseline_e",
        "shuffled_target_ge_0.95x_global_median"}
    assert {"v1", "global_median", "cinema_median", "film_median", "pair_last_cinema_median", "baseline_e"} <= set(ev["holdout"])

    # second run without reset: reuses v1 by its stage tag, creates nothing
    n_runs = len(runs)
    again = train.run(p, reset=False, root=mlroot, n_trials=2, df=df, write_reports=False, export=False)
    assert again == {"status": "reused", "version": "1"}
    versions = client.search_model_versions(f"name='{p['mlflow']['registered_model_name']}'")
    assert len(versions) == 1
    assert len(client.search_runs([exp.experiment_id], max_results=1000)) == n_runs


def test_train_never_uses_later_or_holdout_labels(params):
    """load_frames splits by the `split` column and the CV folds only see the train frame."""
    p = _tiny_params(params)
    df = with_split(make_feature_frame(1500, seed=2, start="2018-02-21", end="2018-11-04"), p)
    tr, later, ho = train.load_frames(p, df)
    assert tr["date"].max() <= np.datetime64(p["contract"]["split"]["train_end"])
    assert later["date"].min() >= np.datetime64(p["contract"]["split"]["later_start"])
    assert ho["date"].min() >= np.datetime64(p["contract"]["split"]["holdout_start"])
    assert set(tr["split"]) == {"train"}
