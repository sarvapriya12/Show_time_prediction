"""model_access: no leak, bounds, equality with the repo's own (API) pipeline, v2 loading is read-only."""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import model_access as M
import simulator as S
from showtime.features import FEATURE_COLUMNS, SEGMENT_COLUMN, build_features
from showtime.snapshot import history_for_query

REPO = M.REPO
HERE = Path(__file__).resolve().parents[1]
MODELS = [M.V1, M.V2]


@pytest.fixture(scope="module")
def v2_ok():
    ok, msg = M.model_status()[M.V2]
    if not ok:
        pytest.skip(f"v2 not loadable: {msg}")


def _sim(name="Festival week", **kw):
    sc = S.scenario_from_preset(name, **kw)
    return sc, S.generate_history(sc), S.queries_for(sc, S.default_planned_shows(sc))


def _api_value(history, cinema, film, date, shows, model):
    """The repo's own API computation for ONE query (app/main.py predict), without the 4-decimal rounding."""
    params = M.get_params()
    q = pd.DataFrame({"cinema_code": [cinema], "film_code": [np.nan if film is None else float(film)],
                      "date": [pd.Timestamp(date)], "planned_shows": [shows]})
    feats = build_features(history_for_query(history, cinema, film), q, params)
    return float(np.clip(model.predict(feats[FEATURE_COLUMNS])[0], 0.0, 100.0)), str(feats[SEGMENT_COLUMN].iloc[0])


# ---------------------------------------------------------------- no leak
@pytest.mark.parametrize("name", MODELS)
def test_changing_history_after_the_cutoff_does_not_change_the_prediction(name, v2_ok):
    sc, hist, queries = _sim(history_days=60)
    base = M.predict_queries(hist, queries, name)["prediction"].to_numpy()
    rng = np.random.default_rng(0)
    for i in (0, 3, 6, 7, 10, 13):
        D = pd.Timestamp(queries["date"].iloc[i])
        cutoff = D - pd.Timedelta(days=7)
        tampered = hist.copy()
        late = tampered["date"] > cutoff                       # existing rows the model must not look at (none for i >= 7)
        tampered.loc[late, "occu_perc"] = rng.uniform(0, 100, int(late.sum()))
        tampered.loc[late, "ticket_price"] = rng.uniform(50, 500, int(late.sum()))
        tampered.loc[late, "show_time"] = 9
        tampered.loc[late, "capacity"] = 9 * 33.0
        extra_days = pd.date_range(max(cutoff, hist["date"].max()) + pd.Timedelta(days=1), D, freq="D")   # rows from the future
        extra = pd.concat([hist.iloc[:1].assign(date=d, occu_perc=float(rng.uniform(0, 100)), film_code=f)
                           for d in extra_days for f in (S.SIM_FILM, S.SIM_BG_FILM)], ignore_index=True)
        tampered = pd.concat([tampered, extra.astype(hist.dtypes.to_dict())], ignore_index=True)
        assert late.any() or len(extra) > 0
        again = M.predict_queries(tampered, queries.iloc[[i]], name)["prediction"].iloc[0]
        assert again == base[i], (name, i)


def test_changing_history_before_the_cutoff_does_change_v1():
    """Control for the test above: the check is not vacuous."""
    sc, hist, queries = _sim(history_days=60)
    D = pd.Timestamp(queries["date"].iloc[0])
    last_ok = hist["date"][hist["date"] <= D - pd.Timedelta(days=7)].max()
    tampered = hist.copy()
    tampered.loc[(tampered["date"] == last_ok) & (tampered["film_code"] == S.SIM_FILM), "occu_perc"] = 99.0
    a = M.predict_queries(hist, queries.iloc[[0]], M.V1)["prediction"].iloc[0]
    b = M.predict_queries(tampered, queries.iloc[[0]], M.V1)["prediction"].iloc[0]
    assert b == 99.0 and a != b


# ---------------------------------------------------------------- bounds
@pytest.mark.parametrize("name", MODELS)
def test_predictions_are_within_0_100_and_finite(name, v2_ok):
    for preset in S.PRESETS:
        _, hist, queries = _sim(preset, seed=11)
        p = M.predict_queries(hist, queries, name)
        assert np.isfinite(p["prediction"]).all() and p["prediction"].between(0, 100).all()
        assert len(p) == len(queries) and set(p["hist_segment"]) <= {"warm_pair", "warm_film_cold_pair", "cold_film"}
    extreme = hist.assign(occu_perc=100.0)       # even an always-full hall cannot give more than 100
    assert M.predict_queries(extreme, queries, name)["prediction"].between(0, 100).all()


def test_bad_input_is_rejected_cleanly():
    _, hist, queries = _sim()
    with pytest.raises(ValueError, match="lack columns"):
        M.predict_queries(hist, queries.drop(columns=["planned_shows"]), M.V1)
    with pytest.raises(ValueError, match="unknown model"):
        M.predict_queries(hist, queries, "v9")
    assert len(M.predict_queries(hist, queries.iloc[0:0], M.V1)) == 0
    # a film the history has never seen is a cold start, not an error
    cold = queries.assign(film_code=np.nan)
    p = M.predict_queries(hist, cold, M.V1)
    assert p["cold_start"].all() and (p["hist_segment"] == "cold_film").all()


# ---------------------------------------------------------------- equals the repo pipeline
def _five_real_queries(history):
    asof = M.snapshot_asof()
    last = history[history["date"] > asof - pd.Timedelta(days=20)]
    picks = [last.iloc[10], last.iloc[4000], last.iloc[8000], last.iloc[12000]]
    rows = [(int(r["cinema_code"]), int(r["film_code"]), r["date"], int(r["show_time"])) for r in picks]
    rows.append((int(picks[0]["cinema_code"]), None, picks[0]["date"], 2))                 # cold start: no film
    return rows


@pytest.mark.parametrize("name", MODELS)
def test_equals_the_repo_pipeline_for_five_real_queries(name, v2_ok):
    history, _ = M.get_snapshot()
    model = M.get_model(name)
    rows = _five_real_queries(history)
    assert len(rows) == 5 and len({r[0] for r in rows}) >= 3
    queries = pd.DataFrame(rows, columns=["cinema_code", "film_code", "date", "planned_shows"])
    got = M.predict_queries(history, queries, name)
    for i, (cin, film, date, shows) in enumerate(rows):
        want, segment = _api_value(history, cin, film, date, shows, model)
        assert got["prediction"].iloc[i] == pytest.approx(want, abs=1e-9, rel=0), (name, i)
        assert got["hist_segment"].iloc[i] == segment
        one = M.predict_queries(history, queries.iloc[[i]], name)["prediction"].iloc[0]       # alone, like the API
        assert one == pytest.approx(want, abs=1e-9, rel=0)
    assert (got["hist_segment"] == "cold_film").iloc[4] and got["cold_start"].iloc[4]


def test_future_dates_up_to_28_days_after_the_snapshot_also_match():
    history, _ = M.get_snapshot()
    model = M.get_model(M.V1)
    cin = 32
    film = int(history[history["cinema_code"] == cin]["film_code"].iloc[-1])
    dates = M.snapshot_asof() + pd.to_timedelta([1, 7, 8, 28], unit="D")
    queries = pd.DataFrame({"cinema_code": cin, "film_code": float(film), "date": dates, "planned_shows": 3})
    got = M.predict_queries(history, queries, M.V1)["prediction"].to_numpy()
    want = [_api_value(history, cin, film, d, 3, model)[0] for d in dates]
    np.testing.assert_allclose(got, want, atol=1e-9, rtol=0)


def test_data_freshness():
    _, hist, queries = _sim(history_days=30, forecast_days=14)
    f = M.data_freshness(hist, queries["date"], cinema=S.SIM_CINEMA)
    last = hist["date"].max()
    assert f["age_days"].iloc[:7].eq(0).all()                 # days 1..7 after the history: cutoff is inside the history
    assert f["last_day_used"].iloc[0] == last - pd.Timedelta(days=6)
    assert f["age_days"].iloc[-1] == 7 and f["last_day_used"].iloc[-1] == last
    none = M.data_freshness(hist, [hist["date"].min()], cinema=S.SIM_CINEMA)       # cutoff before the first history day
    assert np.isnan(none["age_days"].iloc[0]) and pd.isna(none["last_day_used"].iloc[0])


# ---------------------------------------------------------------- v2 loading is read-only
def _repo_files():
    out = {}
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".venv", ".git", "owner_app", "proofs")]    # the app folder is this code itself
        for f in files:
            p = Path(root) / f
            out[str(p)] = (p.stat().st_size, p.stat().st_mtime_ns)
    return out


def _git_status():
    r = subprocess.run(["git", "-C", str(REPO), "status", "--short"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""          # not a git repository (or no git): nothing to compare


def test_loading_v2_does_not_touch_the_repo():
    db = REPO / "mlflow.db"
    before_hash, before_files, before_git = hashlib.sha256(db.read_bytes()).hexdigest(), _repo_files(), _git_status()
    code = ("import sys; sys.dont_write_bytecode = True; sys.path.insert(0, " + repr(str(HERE)) + "); "
            "import model_access as M; m = M.get_model('v2'); print(type(m).__name__); "
            "from mlflow import MlflowClient; c = MlflowClient(); "
            "print(sum(len(c.search_runs([e.experiment_id])) for e in c.search_experiments()))")
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    first = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(HERE))
    assert first.returncode == 0, first.stderr[-2000:]
    assert first.stdout.split()[0] == "ResidualRegressor"
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before_hash
    assert _repo_files() == before_files          # no file created, removed, resized or touched
    assert _git_status() == before_git             # loading v2 changes nothing (the app folder may itself be uncommitted)


def test_models_are_the_expected_types():
    assert type(M.get_model(M.V1)).__name__ == "LagBaselineRegressor"
    if M.model_status()[M.V2][0]:
        assert type(M.get_model(M.V2)).__name__ == "ResidualRegressor"
