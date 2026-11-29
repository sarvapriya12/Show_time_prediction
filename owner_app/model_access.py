"""Access to the project that contains this folder (the repo root): params, history snapshot, the two models, predictions.

Nothing here writes to the repo. The repo's `src` folder is put on sys.path (no install, no HTTP), bytecode writing
is switched off so importing it leaves no __pycache__ behind, and the v2 model is loaded read-only from MLflow.

    predict_queries(history, queries, model_name) -> DataFrame   same maths as app/main.py (POST /predict)
    data_freshness(history, dates)                               how stale the history is for each forecast date
"""
from __future__ import annotations

import os
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
sys.dont_write_bytecode = True          # importing the repo must not create __pycache__ folders inside it

REPO = Path(os.environ.get("SHOWTIME_REPO") or Path(__file__).resolve().parents[1])     # owner_app/ sits directly in the repo root
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import joblib                                           # noqa: E402
import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

from showtime.config import load_params                 # noqa: E402
from showtime.features import FEATURE_COLUMNS, SEGMENT_COLUMN, assert_no_leak, build_features  # noqa: E402
from showtime.snapshot import load_snapshot             # noqa: E402

V1, V2 = "v1", "v2"
MODEL_LABELS = {V1: "v1 champion (rule-based, the submitted model)", V2: "v2 challenger (LightGBM)"}
V2_REGISTRY_VERSION = "2"
V2_LAST_FIT_DAY = pd.Timestamp("2018-09-18")   # v2 was fitted on train plus 2018-09-01..09-18 (MODEL_CARD section 11)
QUERY_COLUMNS = ["cinema_code", "film_code", "date", "planned_shows"]


@lru_cache(maxsize=1)
def get_params() -> dict:
    return load_params(REPO / "params.yaml")


@lru_cache(maxsize=1)
def get_snapshot() -> tuple[pd.DataFrame, dict]:
    """(history, meta) exactly as the API loads them (sha256 checked)."""
    return load_snapshot(REPO / "models")


def snapshot_asof() -> pd.Timestamp:
    return pd.Timestamp(get_snapshot()[1]["snapshot_asof"])


@lru_cache(maxsize=1)
def _v1():
    return joblib.load(REPO / get_params()["paths"]["model_path"])


def _check_v2_registered(params: dict) -> None:
    """Read-only look at mlflow.db: refuse to continue (and so never let MLflow create anything) if it is not there."""
    db = REPO / "mlflow.db"
    if not db.exists():
        raise FileNotFoundError(f"{db} not found")
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        exp = con.execute("select 1 from experiments where name = ?", (params["mlflow"]["experiment_name"],)).fetchone()
        ver = con.execute("select 1 from model_versions where name = ? and version = ?",
                          (params["mlflow"]["registered_model_name"], int(V2_REGISTRY_VERSION))).fetchone()
    finally:
        con.close()
    if exp is None or ver is None:
        raise LookupError("MLflow registry has no experiment / model version 2")


@lru_cache(maxsize=1)
def _v2():
    from showtime import tracking
    params = get_params()
    _check_v2_registered(params)
    tracking.setup_mlflow(params, root=REPO)      # experiment exists (checked above): this only points MLflow at mlflow.db
    return tracking.load_version(V2_REGISTRY_VERSION, params)


def get_model(name: str):
    if name == V1:
        return _v1()
    if name == V2:
        return _v2()
    raise ValueError(f"unknown model {name!r}; use 'v1' or 'v2'")


def model_status() -> dict[str, tuple[bool, str]]:
    """{'v1': (ok, message), 'v2': (ok, message)}: tries to load each model once (cached)."""
    out = {}
    for name in (V1, V2):
        try:
            get_model(name)
            out[name] = (True, "ready")
        except Exception as exc:                         # never crash the app: report and disable the choice
            out[name] = (False, f"{type(exc).__name__}: {str(exc)[:200]}")
    return out


def _subset(history: pd.DataFrame, cinema, films) -> pd.DataFrame:
    """Rows of `cinema` UNION rows of `films` (same rule as snapshot.history_for_query, for several films at once)."""
    mask = history["cinema_code"].to_numpy() == cinema
    films = [f for f in films if pd.notna(f)]
    if films:
        mask = mask | history["film_code"].isin(films).to_numpy()
    return history[mask]


def predict_queries(history: pd.DataFrame, queries: pd.DataFrame, model_name: str = V1, params: dict | None = None,
                    extra_features: tuple = ()) -> pd.DataFrame:
    """Predicted occupancy (percent, clipped to [0, 100]) for each query, aligned to queries.index.

    Same path as the API: build_features (only history rows dated <= D-7), assert_no_leak on the model input, the
    model, clip to [0, 100]. The history is narrowed per cinema to that cinema's rows plus the rows of the queried
    films, which cannot change a feature (see snapshot.history_for_query); results equal the API's one-query-at-a-time
    values up to float rounding (about 1e-12). The API additionally rounds to 4 decimals; this function does not.

    Returns columns prediction, hist_segment, cold_start, plus any model-input feature named in `extra_features`
    (read-only look at the features the model had, e.g. "pair_last_age" for the evidence-strength table).
    """
    params = params or get_params()
    missing = [c for c in QUERY_COLUMNS if c not in queries.columns]
    if missing:
        raise ValueError(f"queries lack columns: {missing}")
    if not queries.index.is_unique:
        raise ValueError("queries must have a unique index")
    model = get_model(model_name)
    if len(queries) == 0:
        empty = pd.DataFrame({"prediction": pd.Series(dtype=float), "hist_segment": pd.Series(dtype=object),
                              "cold_start": pd.Series(dtype=bool)}, index=queries.index)
        for name in extra_features:
            empty[name] = pd.Series(dtype=float, index=queries.index)
        return empty
    q = queries[QUERY_COLUMNS].copy()
    q["film_code"] = pd.to_numeric(q["film_code"], errors="coerce").astype(float)
    q["date"] = pd.to_datetime(q["date"])
    preds = pd.Series(np.nan, index=q.index, dtype=float)
    segs = pd.Series("", index=q.index, dtype=object)
    extras = {name: pd.Series(np.nan, index=q.index, dtype=float) for name in extra_features}
    for cinema, grp in q.groupby("cinema_code", sort=False):
        feats = build_features(_subset(history, cinema, grp["film_code"].unique()), grp, params)
        X = feats[FEATURE_COLUMNS]
        assert_no_leak(X, params)
        preds.loc[grp.index] = np.clip(np.asarray(model.predict(X), dtype=float), 0.0, 100.0)
        segs.loc[grp.index] = feats[SEGMENT_COLUMN].astype(str).to_numpy()
        for name in extra_features:
            extras[name].loc[grp.index] = feats[name].to_numpy(dtype=float)
    if not np.isfinite(preds.to_numpy()).all():
        raise ValueError("the model returned a non-finite prediction")
    return pd.DataFrame({"prediction": preds, "hist_segment": segs, "cold_start": (segs == "cold_film"), **extras}, index=q.index)


def data_freshness(history: pd.DataFrame, dates, cinema=None, horizon: int | None = None) -> pd.DataFrame:
    """For each query date D: cutoff = D - horizon, last history day used (<= cutoff), and days between them.

    `age_days` = 0 means the model sees the day right at the cutoff; larger means the information is staler
    (a date more than `horizon` days after the last history day is forecast from old data). NaN = no history at all.
    """
    horizon = int(horizon if horizon is not None else get_params()["contract"]["horizon_days"])
    h = history if cinema is None else history[history["cinema_code"] == cinema]
    days = np.sort(pd.to_datetime(h["date"]).dt.normalize().unique())
    dts = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    cutoff = dts - pd.Timedelta(days=horizon)
    if len(days) == 0:
        last = pd.Series(pd.NaT, index=range(len(dts)), dtype="datetime64[ns]")
    else:
        pos = np.searchsorted(days, cutoff.to_numpy(), side="right") - 1
        last = pd.Series(pd.to_datetime(days[np.maximum(pos, 0)])).where(pos >= 0)
    age = (pd.Series(cutoff) - last).dt.days.astype(float)
    return pd.DataFrame({"date": dts, "cutoff": cutoff, "last_day_used": last.to_numpy(), "age_days": age.to_numpy()})
