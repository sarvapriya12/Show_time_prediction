"""train_v3 on synthetic data: folds, gate logic, end-to-end run in a tmp root (MLflow DB included), single final scoring."""
import ast
import copy
import json
import re
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from showtime import tracking, train_v3
from showtime.config import load_params
from showtime.features_v3 import FEATURE_COLUMNS_V3
from tests.synth import make_v3_frame

SHA = "0" * 64
PARAMS = load_params()


def _tiny(params):
    p = copy.deepcopy(params)
    c = p["v3_train"]
    c["optuna_trials"] = 2
    c["n_jobs"] = 2
    c["lightgbm"]["space"]["n_estimators"] = {"type": "int", "low": 8, "high": 15}
    c["hit"].update({"n_estimators": 10, "num_leaves": 7, "min_child_samples": 5})
    c["promotion"]["n_boot"] = 50
    return p


# ----------------------------------------------------------------------------- folds
def test_four_folds_with_embargo_and_no_september_training_rows():
    df = train_v3.load_cv_frame(PARAMS, make_v3_frame(3000, seed=1))
    folds = train_v3.build_folds(df, PARAMS)
    assert [f["valid"] for f in folds] == ["2018-06", "2018-07", "2018-08", "2018-09"]
    date = pd.to_datetime(df["date"])
    embargo = pd.Timedelta(days=PARAMS["v3_train"]["cv"]["embargo_days"])
    assert embargo == pd.Timedelta(days=7)
    sizes = [len(f["train_idx"]) for f in folds]
    assert sizes == sorted(sizes) and len(set(sizes)) == 4
    for a, b in zip(folds, folds[1:]):
        assert set(a["train_idx"]) <= set(b["train_idx"])                    # expanding
    for f in folds:
        tr, va = df.iloc[f["train_idx"]], date.iloc[f["valid_idx"]]
        assert pd.to_datetime(tr["date"]).max() <= f["valid_start"] - embargo
        assert not ((pd.to_datetime(tr["date"]) > f["valid_start"] - embargo) & (pd.to_datetime(tr["date"]) < f["valid_start"])).any()
        assert (tr["split"] == "train").all()                                  # only TRAIN-split rows ever train
        assert va.min() >= f["valid_start"] and va.max() <= f["valid_end"]
        assert (va.dt.strftime("%Y-%m") == f["valid"]).all() and len(va) == (date.dt.strftime("%Y-%m") == f["valid"]).sum()
        assert set(f["train_idx"]).isdisjoint(f["valid_idx"])
    sept = folds[3]
    assert (df.iloc[sept["valid_idx"]]["split"] == "later").all()             # September rows validate the last fold only
    assert not (df.iloc[sept["train_idx"]]["date"] >= pd.Timestamp("2018-09-01")).any()
    assert (df.iloc[folds[0]["valid_idx"]]["split"] == "train").all()


def test_loader_never_returns_final_split_rows():
    full = make_v3_frame(2000, seed=2)
    assert (full["split"] == "holdout").any()
    df = train_v3.load_cv_frame(PARAMS, full)
    assert set(df["split"]) == {"train", "later"} and df["date"].max() <= pd.Timestamp("2018-09-30")


# ----------------------------------------------------------------------------- gate
GOOD = dict(cv_mae_v3=7.5, cv_mae_v1=8.0, ci_low=0.01, busy_recall_v3=0.4, busy_recall_v1=0.3,
            cold_mae_v3=10.0, cold_mae_v1=11.0, min_gain=0.03)


def test_gate_promotes_when_all_clauses_hold():
    g = train_v3.gate_v3(**GOOD)
    assert all(g["clauses"].values()) and len(g["clauses"]) == 4 and g["champion_verdict"] == "promote"
    assert g["values"]["required_cv_mae"] == pytest.approx(0.97 * 8.0)


@pytest.mark.parametrize("change, clause", [
    ({"cv_mae_v3": 7.9}, "a_cv_mae_le_required"),                  # 7.9 > 0.97 x 8.0 = 7.76
    ({"ci_low": 0.0}, "b_bootstrap_ci_low_gt_0"),
    ({"ci_low": -0.01}, "b_bootstrap_ci_low_gt_0"),
    ({"busy_recall_v3": 0.29}, "c_busy_recall_top10_not_worse_than_v1"),
    ({"cold_mae_v3": 11.01}, "d_cold_film_cv_mae_not_worse_than_v1"),
    ({"ci_low": float("nan")}, "b_bootstrap_ci_low_gt_0"),
    ({"busy_recall_v3": float("nan")}, "c_busy_recall_top10_not_worse_than_v1"),
])
def test_gate_keeps_when_exactly_one_clause_fails(change, clause):
    g = train_v3.gate_v3(**{**GOOD, **change})
    assert g["champion_verdict"] == "keep"
    assert [k for k, v in g["clauses"].items() if not v] == [clause]


def test_gate_boundaries_are_inclusive_where_the_protocol_says_so():
    assert train_v3.gate_v3(**{**GOOD, "cv_mae_v3": 0.97 * 8.0})["clauses"]["a_cv_mae_le_required"]
    assert train_v3.gate_v3(**{**GOOD, "busy_recall_v3": 0.3})["clauses"]["c_busy_recall_top10_not_worse_than_v1"]
    assert train_v3.gate_v3(**{**GOOD, "cold_mae_v3": 11.0})["clauses"]["d_cold_film_cv_mae_not_worse_than_v1"]


# ----------------------------------------------------------------------------- source scan: the final split is read in ONE function
def test_final_split_is_only_referenced_inside_score_holdout_once():
    path = Path(train_v3.__file__)
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "score_holdout_once")
    lines = src.splitlines()
    outside = "\n".join(l for i, l in enumerate(lines, 1) if not (fn.lineno <= i <= fn.end_lineno))
    assert not re.search("holdout", outside.replace("score_holdout_once", ""), re.IGNORECASE)
    last_defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert last_defs[-1] == "score_holdout_once"                                # defined last, after every other function


# ----------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(tracking, "data_sha256", lambda params: SHA)
    old_uri = mlflow.get_tracking_uri()
    root = tmp_path_factory.mktemp("v3root")
    p = _tiny(PARAMS)
    df = make_v3_frame(2400, seed=7)
    try:
        out = train_v3.run(p, root=root, df=df)
        yield {"root": root, "params": p, "df": df, "out": out}
    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(old_uri)
        mp.undo()


def test_run_writes_every_artifact_and_scores_the_final_split_after_them(pipeline):
    root, p, out = pipeline["root"], pipeline["params"], pipeline["out"]
    assert out["status"] == "trained" and out["gate"]["champion_verdict"] in ("promote", "keep")
    paths = {k: train_v3.out_path(p, k, root) for k in p["v3_train"]["paths"] if k != "features"}
    assert all(v.exists() for v in paths.values()), {k: v.exists() for k, v in paths.items()}
    marker_t = paths["final_marker"].stat().st_mtime_ns
    for k in ("model", "cv", "optuna_trials", "gate", "decision_metrics"):
        assert paths[k].stat().st_mtime_ns <= marker_t, f"{k} must be saved before the final split is scored"
    gate = json.loads(paths["gate"].read_text())
    assert set(gate["clauses"]) == {"a_cv_mae_le_required", "b_bootstrap_ci_low_gt_0", "c_busy_recall_top10_not_worse_than_v1",
                                    "d_cold_film_cv_mae_not_worse_than_v1"}
    assert gate["champion_verdict"] in ("promote", "keep") and gate["computed_before_final_split_scored"]
    hold = json.loads(paths["final_report"].read_text())
    assert "second look" in hold["label"] and hold["gate_verdict_saved_before_scoring"] == gate["champion_verdict"]
    marker = json.loads(paths["final_marker"].read_text())
    assert marker["status"] == "scored" and "second look" in marker["label"]
    df = pipeline["df"]
    assert hold["n_rows"] == int((df["split"] == "holdout").sum())
    assert set(hold["mae"]) == {"v3", "v1_rule"} and set(hold["conformal_coverage"]) == {"80", "90"}
    for key in ("overall", "hist_segment", "cinema_size_band", "film_unseen_in_train", "level_bin"):
        assert key in hold["mae"]["v3"]
    assert hold["conformal_coverage"]["90"]["overall"]["mean_width"] >= hold["conformal_coverage"]["80"]["overall"]["mean_width"]


def test_cv_report_has_every_candidate_and_the_plain_ablation_table(pipeline):
    cv = json.loads(train_v3.out_path(pipeline["params"], "cv", pipeline["root"]).read_text())
    assert [r["name"] for r in cv["table"]] == ["rule_v1", "control", "v3_all", "v3_no_G1", "v3_no_G2", "v3_no_G4"]
    for row in cv["table"]:
        assert {"mae_cv_mean", "cold_film", "warm_film_cold_pair", "warm_pair", "busy_60_100",
                "fold_2018-06", "fold_2018-09"} <= set(row)
        assert np.isclose(row["mae_cv_mean"], np.mean([row[f"fold_2018-0{m}"] for m in (6, 7, 8, 9)]))
    assert set(cv["ablation"]) == {"G1", "G2", "G4", "note"}
    assert cv["chosen"]["name"] in ("v3_all", "v3_no_G1", "v3_no_G2", "v3_no_G4")
    pool = {r["name"]: r["mae_cv_mean"] for r in cv["table"] if r["name"].startswith("v3_")}
    assert cv["chosen"]["mae_cv_mean"] == min(pool.values())
    assert len(cv["folds"]) == 4 and set(cv["hit_classifier_cv"]["pooled"]) >= {"auc", "precision_at_top", "recall_at_top"}
    trials = json.loads(train_v3.out_path(pipeline["params"], "optuna_trials", pipeline["root"]).read_text())
    assert trials["n_trials"] == 2 and {t["anchor"] for t in trials["trials"]} <= {"chain", "hier"}
    dec = json.loads(train_v3.out_path(pipeline["params"], "decision_metrics", pipeline["root"]).read_text())
    assert set(dec["scores"]) == {"v1_rule", "v3_point", "v3_hit_prob"}


def test_saved_model_predict_full(pipeline):
    model = joblib.load(train_v3.out_path(pipeline["params"], "model", pipeline["root"]))
    df = pipeline["df"]
    sept = df[df["split"] == "later"].head(30)
    full = model.predict_full(sept[FEATURE_COLUMNS_V3], sept["hist_segment"])
    assert list(full.columns) == ["prediction", "hit_probability", "lo_80", "hi_80", "lo_90", "hi_90"]
    assert (full["lo_90"] <= full["prediction"]).all() and (full["prediction"] <= full["hi_90"]).all()
    assert model.meta["stage"] == "v3" and model.meta["n_calibration_rows"] == int((df["split"] == "later").sum())


def test_mlflow_runs_version_and_champion_untouched(pipeline):
    p = pipeline["params"]
    client = MlflowClient()
    exp = client.get_experiment_by_name(p["mlflow"]["experiment_name"])
    runs = client.search_runs([exp.experiment_id], max_results=1000)
    names = sorted(r.info.run_name for r in runs)
    assert names == sorted(["v3_rule_reference", "v3_control", "v3_all", "v3_ablation_G1", "v3_ablation_G2", "v3_ablation_G4",
                            "v3_hit_classifier", "v3_final"])
    assert all(r.data.params["data_sha256"] == SHA for r in runs)
    assert all(m.startswith("mae_") for r in runs for m in r.data.metrics)
    name = p["mlflow"]["registered_model_name"]
    versions = client.search_model_versions(f"name='{name}'")
    assert len(versions) == 1 and versions[0].tags["stage"] == "v3"
    with pytest.raises(mlflow.exceptions.MlflowException):
        client.get_model_version_by_alias(name, "champion")                 # set_champion is never called by v3
    all_run = next(r for r in runs if r.info.run_name == "v3_all")
    assert any(a.path == "v3_optuna_trials.json" for a in client.list_artifacts(all_run.info.run_id))


def test_second_run_is_a_no_op_and_the_final_split_cannot_be_scored_twice(pipeline):
    root, p, df = pipeline["root"], pipeline["params"], pipeline["df"]
    hold_path = train_v3.out_path(p, "final_report", root)
    before = (hold_path.read_bytes(), hold_path.stat().st_mtime_ns)
    assert train_v3.run(p, root=root, df=df) == {"status": "already_scored"}
    assert train_v3.run(p, root=root, df=df, reset_v3=True) == {"status": "already_scored"}      # even with --reset-v3
    with pytest.raises(RuntimeError, match="already scored"):
        train_v3.score_holdout_once(p, root=root, df=df)
    assert (hold_path.read_bytes(), hold_path.stat().st_mtime_ns) == before


def test_score_refuses_without_the_earlier_artifacts_and_creates_no_marker(tmp_path):
    p = _tiny(PARAMS)
    with pytest.raises(RuntimeError, match="missing"):
        train_v3.score_holdout_once(p, root=tmp_path, df=make_v3_frame(300, seed=1))
    assert not train_v3.out_path(p, "final_marker", tmp_path).exists()
