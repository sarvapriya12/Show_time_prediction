"""Smoke tests on the COMMITTED artifacts (model, history snapshot, mlflow.db, findings, holdout predictions).

No network, no DVC data and nothing from data/ is read. A missing artifact must fail loudly, so there are no skips.
"""
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from showtime.config import load_params
from showtime.features import FEATURE_COLUMNS, build_features
from showtime.snapshot import load_snapshot

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "model.joblib"
SNAPSHOT_DIR = ROOT / "models"
MLFLOW_DB = ROOT / "mlflow.db"
FINDINGS = ROOT / "reports" / "findings.yaml"
PREDICTIONS = ROOT / "predictions" / "holdout_predictions.csv"
MODEL_NAME = "mp307-occupancy-model"


@pytest.fixture(scope="module")
def real_snapshot():
    assert MODEL.is_file(), f"missing {MODEL}"
    return load_snapshot(SNAPSHOT_DIR)


# (a) committed model + snapshot -> features -> predictions -------------------------------------------------------

def test_committed_model_predicts_in_range_for_real_pairs(real_snapshot):
    history, meta = real_snapshot
    model = joblib.load(MODEL)
    asof = pd.Timestamp(meta["snapshot_asof"])
    # five real (cinema, film) pairs: the most recent rows of the snapshot, queried a week after the snapshot date
    recent = history.sort_values(["date", "cinema_code", "film_code"]).drop_duplicates(["cinema_code", "film_code"],
                                                                                         keep="last").tail(5)
    assert len(recent) == 5
    queries = pd.DataFrame({
        "cinema_code": recent["cinema_code"].astype(float).to_numpy(),
        "film_code": recent["film_code"].astype(float).to_numpy(),
        "date": asof + pd.Timedelta(days=7),
        "planned_shows": recent["show_time"].clip(lower=1, upper=60).astype(int).to_numpy(),
    }).reset_index(drop=True)
    feats = build_features(history, queries, load_params())
    assert len(feats) == 5
    pred = np.asarray(model.predict(feats[FEATURE_COLUMNS]), dtype=float)
    assert pred.shape == (5,)
    assert np.isfinite(pred).all()
    assert ((pred >= 0) & (pred <= 100)).all(), pred


# (b) the API served from the committed artifacts -----------------------------------------------------------------

def test_api_with_committed_artifacts(monkeypatch, real_snapshot):
    from app.main import app

    monkeypatch.delenv("MODEL_PATH", raising=False)          # use the defaults: models/model.joblib, models/
    monkeypatch.delenv("SNAPSHOT_DIR", raising=False)
    history, _ = real_snapshot
    last = history.sort_values("date").iloc[-1]
    ok = {"cinema_code": int(last["cinema_code"]), "film_code": int(last["film_code"]),
          "date": "2018-11-11", "planned_shows": 4}
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is True and health["snapshot_loaded"] is True
        r = client.post("/predict", json=ok)
        assert r.status_code == 200, r.text
        assert 0.0 <= r.json()["prediction"] <= 100.0
        assert client.post("/predict", json={**ok, "planned_shows": 61}).status_code == 422


# (c) mlflow.db, opened read-only -------------------------------------------------------------------------------

def test_mlflow_db_has_runs_with_data_hash_and_registered_versions():
    assert MLFLOW_DB.is_file(), f"missing {MLFLOW_DB}"
    con = sqlite3.connect(f"file:{MLFLOW_DB.as_posix()}?mode=ro", uri=True)
    try:
        run_ids = [r[0] for r in con.execute("SELECT run_uuid FROM runs")]
        assert len(run_ids) >= 3
        with_hash = {r[0] for r in con.execute("SELECT run_uuid FROM params WHERE key = 'data_sha256'")}
        assert not (set(run_ids) - with_hash), "runs without a data_sha256 param"
        versions = {int(r[0]) for r in con.execute("SELECT version FROM model_versions WHERE name = ?", (MODEL_NAME,))}
        assert {1, 2} <= versions
        aliases = dict(con.execute("SELECT alias, version FROM registered_model_aliases WHERE name = ?", (MODEL_NAME,)))
        assert "champion" in aliases and int(aliases["champion"]) in versions
    finally:
        con.close()


# (d) reports/findings.yaml ----------------------------------------------------------------------------------------

def test_findings_yaml_is_complete():
    assert FINDINGS.is_file(), f"missing {FINDINGS}"
    f = yaml.safe_load(FINDINGS.read_text(encoding="utf-8"))
    assert f["group_id"] == "G115" and f["problem_id"] == "MP307"
    issues = f["data_issues"]
    assert issues, "data_issues is empty"
    for name, entry in issues.items():
        assert isinstance(entry["present"], bool), name
        if entry["present"]:
            nulls = [k for k, v in entry.items() if v is None]
            assert not nulls, f"{name}: present is true but {nulls} are null"
    assert f["monitoring"]["decision"] in ("promote", "keep")


# (e) predictions/holdout_predictions.csv ------------------------------------------------------------------------------

def test_holdout_predictions_csv():
    assert PREDICTIONS.is_file(), f"missing {PREDICTIONS}"
    df = pd.read_csv(PREDICTIONS)
    assert list(df.columns) == ["record_id", "prediction"]
    assert len(df) > 0
    assert not df.isna().any().any()
    assert df["prediction"].between(0, 100).all()
    assert df["record_id"].is_unique
