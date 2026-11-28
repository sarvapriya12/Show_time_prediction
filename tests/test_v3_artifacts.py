"""Tests on the COMMITTED v3 candidate artifacts (model_v3.joblib, snapshot, mlflow.db, gate / holdout reports).

v3 is a registered CANDIDATE (MLflow version 3, stage tag v3); `@champion` stays on version 1 by deliberate decision.
No network, no DVC data and nothing from data/ is read. A missing artifact must fail loudly, so there are no skips.
The holdout split is never scored here: only the already committed report files are read.
"""
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from showtime.config import load_params
from showtime.features import assert_no_leak
from showtime.features_v3 import FEATURE_COLUMNS_V3, build_features_v3
from showtime.snapshot import load_snapshot

ROOT = Path(__file__).resolve().parents[1]
MODEL_V3 = ROOT / "models" / "model_v3.joblib"
SNAPSHOT_DIR = ROOT / "models"
MLFLOW_DB = ROOT / "mlflow.db"
GATE = ROOT / "reports" / "v3_gate.json"
HOLDOUT = ROOT / "reports" / "v3_holdout.json"
HOLDOUT_SCORED = ROOT / "reports" / "v3_holdout_scored.json"
MODEL_NAME = "mp307-occupancy-model"
FULL_COLUMNS = ["prediction", "hit_probability", "lo_80", "hi_80", "lo_90", "hi_90"]


def _require(path: Path) -> Path:
    assert path.is_file(), f"missing committed artifact {path}"
    return path


@pytest.fixture(scope="module")
def v3_model():
    return joblib.load(_require(MODEL_V3))


@pytest.fixture(scope="module")
def real_snapshot():
    _require(SNAPSHOT_DIR / "history_snapshot.parquet")
    _require(SNAPSHOT_DIR / "snapshot_meta.json")
    return load_snapshot(SNAPSHOT_DIR)


@pytest.fixture(scope="module")
def v3_features(real_snapshot):
    """Features for 6 real queries: 4 known pairs, one film_code None, one unknown cinema; dates asof+1 .. asof+28."""
    history, meta = real_snapshot
    asof = pd.Timestamp(meta["snapshot_asof"])
    recent = (history.sort_values(["date", "cinema_code", "film_code"])
              .drop_duplicates(["cinema_code", "film_code"], keep="last").tail(4))
    assert len(recent) == 4
    cinemas = recent["cinema_code"].astype(float).to_list()
    films = recent["film_code"].astype(float).to_list()
    unknown_cinema = float(history["cinema_code"].max() + 1)
    known_film = float(history["film_code"].iloc[-1])
    queries = pd.DataFrame({
        "cinema_code": cinemas + [cinemas[0], unknown_cinema],
        "film_code": films + [np.nan, known_film],
        "date": [asof + pd.Timedelta(days=d) for d in (1, 7, 14, 21, 28, 10)],
        "planned_shows": [3, 5, 2, 8, 4, 6],
    })
    assert queries["date"].min() == asof + pd.Timedelta(days=1)
    assert queries["date"].max() == asof + pd.Timedelta(days=28)
    params = load_params()
    feats = build_features_v3(history, queries, params)
    assert len(feats) == 6
    return feats, params


# (a) committed model + snapshot -> features -> predictions ----------------------------------------------------------

def test_v3_features_have_no_leak_columns(v3_features):
    feats, params = v3_features
    assert_no_leak(feats[FEATURE_COLUMNS_V3], params)
    forbidden = set(params["contract"]["leak_list"]) | {params["contract"]["target"]}
    assert not forbidden & set(FEATURE_COLUMNS_V3)
    assert not forbidden & set(feats[FEATURE_COLUMNS_V3].columns)


def test_v3_predict_full_columns_and_ranges(v3_model, v3_features):
    feats, _ = v3_features
    X = feats[FEATURE_COLUMNS_V3]
    out = v3_model.predict_full(X, feats["hist_segment"])
    assert list(out.columns) == FULL_COLUMNS
    assert len(out) == 6
    assert np.isfinite(out.to_numpy(dtype=float)).all()
    assert out["prediction"].between(0, 100).all()
    assert out["hit_probability"].between(0, 1).all()
    for col in ("lo_80", "hi_80", "lo_90", "hi_90"):
        assert out[col].between(0, 100).all(), col
    assert (out["lo_90"] <= out["lo_80"]).all()
    assert (out["lo_80"] <= out["prediction"]).all()
    assert (out["prediction"] <= out["hi_80"]).all()
    assert (out["hi_80"] <= out["hi_90"]).all()


def test_v3_predict_equals_predict_full_prediction(v3_model, v3_features):
    feats, _ = v3_features
    X = feats[FEATURE_COLUMNS_V3]
    point = np.asarray(v3_model.predict(X), dtype=float)
    full = v3_model.predict_full(X, feats["hist_segment"])["prediction"].to_numpy(dtype=float)
    np.testing.assert_array_equal(point, full)


# (b) mlflow.db, opened read-only ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mlflow_con():
    _require(MLFLOW_DB)
    con = sqlite3.connect(f"file:{MLFLOW_DB.as_posix()}?mode=ro", uri=True)
    yield con
    con.close()


def test_registry_has_versions_1_2_3_with_stage_tags(mlflow_con):
    versions = {int(v) for (v,) in mlflow_con.execute("SELECT version FROM model_versions WHERE name = ?", (MODEL_NAME,))}
    assert {1, 2, 3} <= versions, versions
    tags = {int(v): val for v, val in mlflow_con.execute(
        "SELECT version, value FROM model_version_tags WHERE name = ? AND key = 'stage'", (MODEL_NAME,))}
    for version, stage in ((1, "v1"), (2, "v2"), (3, "v3")):
        assert tags.get(version) == stage, f"version {version}: stage tag {tags.get(version)!r}, expected {stage!r}"


def test_champion_alias_stays_on_version_1(mlflow_con):
    aliases = {a: int(v) for a, v in mlflow_con.execute(
        "SELECT alias, version FROM registered_model_aliases WHERE name = ?", (MODEL_NAME,))}
    assert aliases.get("champion") == 1, (
        f"@champion points to {aliases.get('champion')!r}, expected version 1: v3 is a CANDIDATE by decision "
        "(the champion alias is deliberately not moved to version 3)")


def test_every_run_has_data_hash_and_metrics_are_mae_prefixed(mlflow_con):
    run_ids = [r[0] for r in mlflow_con.execute("SELECT run_uuid FROM runs")]
    assert len(run_ids) >= 3
    with_hash = {r[0] for r in mlflow_con.execute("SELECT run_uuid FROM params WHERE key = 'data_sha256'")}
    assert not (set(run_ids) - with_hash), "runs without a data_sha256 param"
    names = {r[0] for r in mlflow_con.execute("SELECT DISTINCT key FROM metrics")}
    names |= {r[0] for r in mlflow_con.execute("SELECT DISTINCT key FROM latest_metrics")}
    assert names, "no metrics logged"
    bad = sorted(n for n in names if not n.startswith("mae_"))
    assert not bad, f"metric names without the mae_ prefix: {bad}"


def test_version_3_run_has_mae_metrics(mlflow_con):
    row = mlflow_con.execute("SELECT run_id FROM model_versions WHERE name = ? AND version = 3", (MODEL_NAME,)).fetchone()
    assert row and row[0], "version 3 has no run_id"
    keys = [r[0] for r in mlflow_con.execute("SELECT key FROM latest_metrics WHERE run_uuid = ?", (row[0],))]
    assert any(k.startswith("mae_") for k in keys), f"version 3 run metrics: {keys}"


# (c) reports/v3_gate.json: recompute the four clauses ----------------------------------------------------------------

def test_gate_clauses_recomputed_from_values():
    gate = json.loads(_require(GATE).read_text(encoding="utf-8"))
    v = gate["values"]
    required = (1 - v["min_gain"]) * v["cv_mae_v1_rule"]
    assert abs(v["required_cv_mae"] - required) <= 1e-9, (v["required_cv_mae"], required)
    recomputed = {
        "a_cv_mae_le_required": v["cv_mae_v3"] <= v["required_cv_mae"],
        "b_bootstrap_ci_low_gt_0": v["bootstrap_ci_low"] > 0,
        "c_busy_recall_top10_not_worse_than_v1": v["busy_recall_top10_v3_hit_prob"] >= v["busy_recall_top10_v1_rule"],
        "d_cold_film_cv_mae_not_worse_than_v1": v["cold_film_cv_mae_v3"] <= v["cold_film_cv_mae_v1_rule"],
    }
    assert recomputed == gate["clauses"]
    assert gate["champion_verdict"] in ("promote", "keep")
    assert (gate["champion_verdict"] == "promote") == all(recomputed.values())
    assert gate["computed_before_final_split_scored"] is True


# (d) + (e) reports/v3_holdout.json and the scored marker --------------------------------------------------------------

def test_holdout_report_is_labelled_second_look_and_gate_was_saved_first():
    holdout = json.loads(_require(HOLDOUT).read_text(encoding="utf-8"))
    assert "second look" in holdout["label"]
    _require(HOLDOUT_SCORED)
    # the key records the gate verdict that was saved BEFORE the holdout was scored (a verdict string, not False/None)
    assert "gate_verdict_saved_before_scoring" in holdout
    saved = holdout["gate_verdict_saved_before_scoring"]
    assert saved not in (None, False, ""), saved
    gate = json.loads(_require(GATE).read_text(encoding="utf-8"))
    assert saved is True or saved == gate["champion_verdict"], (saved, gate["champion_verdict"])
