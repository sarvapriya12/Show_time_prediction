"""API tests: schema bounds from params, 422s, API == offline features + model, cold start, JSON logs.
Tiny model and tiny snapshot are built in tmp_path (tests/conftest.py); the real parquet is never read."""
import json
import logging
import logging.config
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from showtime.features import FEATURE_COLUMNS, build_features
from showtime.logging_utils import LOG_CONFIG
from showtime.snapshot import load_snapshot

DAY = pd.Timedelta(days=1)


@pytest.fixture
def client(api_env):
    with TestClient(app) as c:        # `with` runs the lifespan that loads model and snapshot
        yield c


@pytest.fixture
def asof(snapshot_dir):
    return pd.Timestamp(load_snapshot(snapshot_dir)[1]["snapshot_asof"])


@pytest.fixture
def good(history, asof):
    """A valid request for a warm film x cinema pair: seen in the last days before the cutoff of D = asof + 7."""
    recent = history[(history["date"] <= asof) & (history["date"] > asof - 3 * DAY) & history["occu_perc"].notna()]
    row = recent.iloc[0]
    return {"cinema_code": int(row["cinema_code"]), "film_code": int(row["film_code"]),
            "date": f"{asof + 7 * DAY:%Y-%m-%d}", "planned_shows": 3}


def test_health_ok(client, asof):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "snapshot_loaded": True,
                        "snapshot_asof": f"{asof:%Y-%m-%d}"}


def test_valid_request_returns_percentage(client, good):
    r = client.post("/predict", json=good)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["prediction"] <= 100
    assert body["occupancy_pct"] == body["prediction"]
    assert body["cold_start"] is False and body["hist_segment"] == "warm_pair"
    assert body["model_file"] == "tiny_model.joblib" and body["snapshot_asof"]


@pytest.mark.parametrize("field,value,status", [
    ("planned_shows", 60, 200), ("planned_shows", 1, 200), ("planned_shows", 61, 422), ("planned_shows", 0, 422),
    ("cinema_code", 0, 422), ("cinema_code", 10001, 422), ("cinema_code", 10000, 200),
    ("film_code", 0, 422), ("film_code", 10001, 422), ("film_code", -3, 422),
    ("date", "2018-02-28", 422), ("date", "2018-03-01", 200), ("date", "not-a-date", 422),
    ("planned_shows", "many", 422), ("planned_shows", 2.5, 422),
])
def test_bounds(client, good, field, value, status):
    r = client.post("/predict", json={**good, field: value})
    assert r.status_code == status, r.text


def test_date_after_snapshot_plus_28_days_is_rejected(client, good, asof):
    last_ok = f"{asof + 28 * DAY:%Y-%m-%d}"
    assert client.post("/predict", json={**good, "date": last_ok}).status_code == 200
    r = client.post("/predict", json={**good, "date": f"{asof + 29 * DAY:%Y-%m-%d}"})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["body", "date"] and "after" in err["msg"] and f"{asof:%Y-%m-%d}" in err["msg"]


def test_date_before_date_min_message(client, good):
    r = client.post("/predict", json={**good, "date": "2018-02-01"})
    assert r.status_code == 422 and "2018-03-01" in r.text


def test_extra_or_missing_fields_are_rejected(client, good):
    assert client.post("/predict", json={**good, "ticket_price": 5}).status_code == 422
    for field in good:
        bad = dict(good)
        bad.pop(field)
        assert client.post("/predict", json=bad).status_code == 422, field


def test_film_null_is_cold_start(client, good):
    r = client.post("/predict", json={**good, "film_code": None})
    assert r.status_code == 200
    assert r.json()["cold_start"] is True and r.json()["hist_segment"] == "cold_film"
    assert 0 <= r.json()["prediction"] <= 100


def test_unknown_film_is_cold_start(client, good):
    r = client.post("/predict", json={**good, "film_code": 9999})
    assert r.status_code == 200 and r.json()["cold_start"] is True


def test_unknown_cinema_still_answers(client, good):
    r = client.post("/predict", json={**good, "cinema_code": 9999})
    assert r.status_code == 200 and 0 <= r.json()["prediction"] <= 100


def test_api_equals_offline_features_and_model(client, history, fitted_model, snapshot_dir, params, asof):
    """For many (cinema, film, date) the API number == build_features(full snapshot history) + model.predict."""
    snap, _ = load_snapshot(snapshot_dir)
    rng = np.random.default_rng(0)
    pairs = history.dropna(subset=["occu_perc"]).sample(25, random_state=1)
    cases = [(int(r.cinema_code), int(r.film_code)) for r in pairs.itertuples()]
    cases += [(11, None), (12, 9999), (9999, 101)]
    segments = set()
    for cin, film in cases:
        date = asof + int(rng.integers(0, 29)) * DAY
        shows = int(rng.integers(1, 9))
        r = client.post("/predict", json={"cinema_code": cin, "film_code": film,
                                          "date": f"{date:%Y-%m-%d}", "planned_shows": shows})
        assert r.status_code == 200, r.text
        query = pd.DataFrame({"cinema_code": [cin], "film_code": [np.nan if film is None else float(film)],
                              "date": [date], "planned_shows": [shows]})
        feats = build_features(snap, query, params)
        offline = float(fitted_model.predict(feats[FEATURE_COLUMNS])[0])
        assert r.json()["prediction"] == pytest.approx(offline, abs=1e-4), (cin, film, date)
        assert r.json()["hist_segment"] == feats["hist_segment"].iloc[0]
        segments.add(r.json()["hist_segment"])
    assert {"cold_film", "warm_pair"} <= segments


def test_each_prediction_is_one_json_log_line(client, good, capsys):
    capsys.readouterr()
    client.post("/predict", json=good)
    client.post("/predict", json={**good, "planned_shows": 61})          # rejected: must not log a prediction
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    records = [json.loads(ln) for ln in lines]                           # every stdout line is JSON
    preds = [r for r in records if r.get("event") == "predict"]
    assert len(preds) == 1
    rec = preds[0]
    assert rec["level"] == "INFO" and rec["latency_ms"] >= 0 and rec["hist_segment"] == "warm_pair"
    assert {"cinema_code", "film_code", "date", "planned_shows", "prediction", "model_file"} <= set(rec)
    assert rec["cinema_code"] == good["cinema_code"] and rec["date"] == good["date"]


def test_503_when_model_or_snapshot_missing(monkeypatch, tmp_path, snapshot_dir, model_path, good):
    cases = [(tmp_path / "missing.joblib", snapshot_dir, (False, True)),
             (model_path, tmp_path / "no_snapshot", (True, False))]
    for model, snap, (m_ok, s_ok) in cases:
        monkeypatch.setenv("MODEL_PATH", str(model))
        monkeypatch.setenv("SNAPSHOT_DIR", str(snap))
        with TestClient(app) as c:
            r = c.get("/health")
            h = r.json()
            assert h["model_loaded"] is m_ok and h["snapshot_loaded"] is s_ok
            assert r.status_code == 503 and h["status"] == "unavailable"   # probes must see a failing pod
            assert c.post("/predict", json=good).status_code == 503


def test_schema_follows_params(params):
    """The pydantic bounds are the ones in params.yaml (contract.api)."""
    from app.main import PredictRequest
    api = params["contract"]["api"]
    schema = PredictRequest.model_json_schema()["properties"]
    assert schema["planned_shows"]["minimum"] == api["planned_shows"]["ge"]
    assert schema["planned_shows"]["maximum"] == api["planned_shows"]["le"]
    assert schema["cinema_code"]["exclusiveMinimum"] == api["cinema_code"]["gt"]
    assert schema["cinema_code"]["maximum"] == api["cinema_code"]["le"]
    film = [s for s in schema["film_code"]["anyOf"] if s.get("type") == "integer"][0]
    assert film["exclusiveMinimum"] == api["film_code"]["gt"] and film["maximum"] == api["film_code"]["le"]


# ----------------------------------------------------------------------------- uvicorn JSON log config
def test_log_config_file_matches_the_dict():
    path = Path(__file__).resolve().parents[1] / "app" / "log_config.json"
    assert json.loads(path.read_text(encoding="utf-8")) == LOG_CONFIG


def test_uvicorn_access_logger_emits_json(capsys):
    names = ("uvicorn", "uvicorn.error", "uvicorn.access")
    saved = {n: (list(logging.getLogger(n).handlers), logging.getLogger(n).propagate) for n in names}
    try:
        logging.config.dictConfig(LOG_CONFIG)
        # the same call uvicorn makes for each request
        logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "GET", "/health", "1.1", 200)
        logging.getLogger("uvicorn.error").info("Started server process [%d]", 1,
                                                extra={"color_message": "Started \x1b[32m[%d]\x1b[0m"})
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    finally:
        for n, (handlers, prop) in saved.items():
            lg = logging.getLogger(n)
            lg.handlers[:] = handlers
            lg.propagate = prop
    assert len(lines) == 2
    access, started = [json.loads(ln) for ln in lines]
    assert access["logger"] == "uvicorn.access" and access["message"] == '127.0.0.1:5000 - "GET /health HTTP/1.1" 200'
    assert access["level"] == "INFO" and "ts" in access
    assert started["message"] == "Started server process [1]" and "color_message" not in started

