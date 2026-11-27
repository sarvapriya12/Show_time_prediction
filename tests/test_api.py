import json

import pytest
from fastapi.testclient import TestClient

GOOD = {"ticket_price_rs": 300, "days_since_release": 10, "star_rating": 4.0, "show_hour": 18,
        "screen_seats": 200, "distance_to_metro_km": 2.5, "language": "hindi", "location": "Mall"}


@pytest.fixture
def client(tiny_model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tiny_model_path))
    from app.main import app
    with TestClient(app) as c:        # `with` runs the startup that loads the model
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_percentage(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert 0 <= r.json()["prediction"] <= 100


def test_price_above_800_is_rejected(client):
    assert client.post("/predict", json={**GOOD, "ticket_price_rs": 801}).status_code == 422
    assert client.post("/predict", json={**GOOD, "ticket_price_rs": 800}).status_code == 200


def test_negative_distance_is_rejected(client):
    assert client.post("/predict", json={**GOOD, "distance_to_metro_km": -0.1}).status_code == 422
    assert client.post("/predict", json={**GOOD, "distance_to_metro_km": 0}).status_code == 200


def test_missing_extra_or_unknown_fields_are_rejected(client):
    bad = dict(GOOD)
    bad.pop("star_rating")
    assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/predict", json={**GOOD, "tickets_scanned_pct": 50}).status_code == 422
    assert client.post("/predict", json={**GOOD, "location": "Moon"}).status_code == 422


def test_each_prediction_is_one_json_log_line(client, capsys):
    client.post("/predict", json=GOOD)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if '"event": "predict"' in ln]
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["level"] == "INFO" and "latency_ms" in rec and "occupancy_pct" in rec
