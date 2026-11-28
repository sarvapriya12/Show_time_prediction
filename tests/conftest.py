"""Shared fixtures for the API tests. Everything is built in tmp_path from synthetic data: no real parquet."""
import joblib
import pandas as pd
import pytest

from showtime.config import load_params
from showtime.estimators import make_hist_gb
from showtime.features import FEATURE_COLUMNS, build_features
from showtime.snapshot import export_snapshot
from tests.test_features import make_history     # random cleaned-like history with gaps, NaNs and duplicate keys

PARAMS = load_params()
DAY = pd.Timedelta(days=1)


@pytest.fixture(scope="session")
def params():
    return PARAMS


@pytest.fixture(scope="session")
def history() -> pd.DataFrame:
    """Synthetic cleaned history 2018-05-01 .. 2018-07-14 (6 films x 8 cinemas)."""
    return make_history(seed=3)


@pytest.fixture(scope="session")
def snapshot_dir(tmp_path_factory, history):
    path = tmp_path_factory.mktemp("snapshot")
    export_snapshot(history, PARAMS, path)
    return path


@pytest.fixture(scope="session")
def fitted_model(history):
    """A tiny HistGB fitted through the real estimators module on features of the synthetic history."""
    rows = history.dropna(subset=["occu_perc"])
    rows = rows[rows["date"] >= rows["date"].min() + 20 * DAY].sample(400, random_state=0)
    queries = pd.DataFrame({"film_code": rows["film_code"], "cinema_code": rows["cinema_code"],
                            "date": rows["date"], "planned_shows": rows["show_time"]})
    X = build_features(history, queries, PARAMS)[FEATURE_COLUMNS]
    model = make_hist_gb({"max_iter": 20, "min_samples_leaf": 5}, seed=0)
    return model.fit(X, rows["occu_perc"].clip(0, 100).to_numpy())


@pytest.fixture
def model_path(tmp_path, fitted_model):
    path = tmp_path / "tiny_model.joblib"
    joblib.dump(fitted_model, path)
    return path


@pytest.fixture
def api_env(monkeypatch, model_path, snapshot_dir):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("SNAPSHOT_DIR", str(snapshot_dir))
    return model_path, snapshot_dir
