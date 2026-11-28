"""FastAPI service for the real-data cinema occupancy model: POST /predict and GET /health.

A request is (cinema_code, film_code | null, date, planned_shows). The features are computed at request time by the
SAME `showtime.features.build_features` used in training, from the history snapshot shipped with the model
(models/history_snapshot.parquet). For a request dated D only history rows dated <= D - 7 are used.

Request bounds come from params.yaml (`contract.api`), so the schema follows the config. A film that is null or not in
the history is a cold-start film (`cold_start` true in the response).
"""
from __future__ import annotations

import datetime as dt
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from showtime.config import load_params
from showtime.features import FEATURE_COLUMNS, SEGMENT_COLUMN, assert_no_leak, build_features
from showtime.logging_utils import get_json_logger
from showtime.snapshot import history_for_query, load_snapshot

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "model.joblib"
DEFAULT_SNAPSHOT_DIR = ROOT / "models"

PARAMS = load_params()
API = PARAMS["contract"]["api"]
DATE_MIN = dt.date.fromisoformat(str(API["date_min"]))
DATE_MAX_DAYS = int(API["date_max_days_after_snapshot"])


def _bounds(cfg: dict) -> dict:
    """gt / ge / lt / le entries of a params block, as Field keyword arguments."""
    return {k: cfg[k] for k in ("gt", "ge", "lt", "le") if k in cfg}


logger = get_json_logger("showtime-api")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")      # exactly these fields, nothing else

    cinema_code: int = Field(..., description="Cinema code", **_bounds(API["cinema_code"]))
    film_code: int | None = Field(..., description="Film code; null or unknown = cold-start film",
                                  **_bounds(API["film_code"]))
    date: dt.date = Field(..., description=f"Show date, from {DATE_MIN} to snapshot_asof + {DATE_MAX_DAYS} days")
    planned_shows: int = Field(..., description="Number of showings planned that day", **_bounds(API["planned_shows"]))

    @field_validator("date")
    @classmethod
    def _date_not_too_early(cls, v: dt.date) -> dt.date:
        if v < DATE_MIN:
            raise ValueError(f"date {v} is before the first supported date {DATE_MIN}")
        return v


class PredictResponse(BaseModel):
    prediction: float          # predicted occupancy, percent of seats filled, in [0, 100]
    occupancy_pct: float       # same number under the target's own name
    cold_start: bool           # hist_segment == "cold_film": no history of the film at the cutoff
    hist_segment: str
    model_file: str
    snapshot_asof: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = app.state.history = None
    app.state.model_path = app.state.snapshot_asof = None
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL))
    snap_dir = Path(os.environ.get("SNAPSHOT_DIR", DEFAULT_SNAPSHOT_DIR))
    try:
        app.state.model = joblib.load(model_path)
        app.state.model_path = model_path.name
        logger.info("model loaded", extra={"event": "startup", "model_file": model_path.name})
    except Exception as exc:          # the service starts anyway: /health reports it, /predict answers 503
        logger.error("model not loaded", extra={"event": "startup_error", "model_file": str(model_path), "error": repr(exc)})
    try:
        app.state.history, meta = load_snapshot(snap_dir)
        app.state.snapshot_asof = meta["snapshot_asof"]
        logger.info("snapshot loaded", extra={"event": "startup", "snapshot_asof": meta["snapshot_asof"],
                                              "n_rows": meta["n_rows"]})
    except Exception as exc:
        logger.error("snapshot not loaded", extra={"event": "startup_error", "snapshot_dir": str(snap_dir), "error": repr(exc)})
    yield


app = FastAPI(title="Cinema Show Occupancy", version="2.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    """200 {"status": "ok"} only when the model AND the history snapshot are loaded; otherwise 503.

    Kubernetes readiness/liveness and the Docker HEALTHCHECK only look at the status code, so a pod that
    started without its model must not be reported healthy.
    """
    state = request.app.state
    model_loaded = getattr(state, "model", None) is not None
    snapshot_loaded = getattr(state, "history", None) is not None
    ok = model_loaded and snapshot_loaded
    return JSONResponse(status_code=200 if ok else 503,
                        content={"status": "ok" if ok else "unavailable", "model_loaded": model_loaded,
                                 "snapshot_loaded": snapshot_loaded,
                                 "snapshot_asof": getattr(state, "snapshot_asof", None)})


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    start = time.perf_counter()
    state = request.app.state
    model, history = getattr(state, "model", None), getattr(state, "history", None)
    if model is None or history is None:
        raise HTTPException(status_code=503, detail="model or history snapshot not loaded")

    asof = dt.date.fromisoformat(state.snapshot_asof)
    date_max = asof + dt.timedelta(days=DATE_MAX_DAYS)
    if body.date > date_max:
        raise RequestValidationError([{
            "type": "value_error", "loc": ("body", "date"), "input": body.date.isoformat(),
            "msg": f"Value error, date {body.date} is after {date_max} (snapshot_asof {asof} + {DATE_MAX_DAYS} days)"}])

    query = pd.DataFrame({"cinema_code": [body.cinema_code],
                          "film_code": [np.nan if body.film_code is None else float(body.film_code)],
                          "date": [pd.Timestamp(body.date)], "planned_shows": [body.planned_shows]})
    feats = build_features(history_for_query(history, body.cinema_code, body.film_code), query, PARAMS)
    X = feats[FEATURE_COLUMNS]
    assert_no_leak(X, PARAMS)
    segment = str(feats[SEGMENT_COLUMN].iloc[0])
    value = round(float(np.clip(model.predict(X)[0], 0.0, 100.0)), 4)

    # one JSON line per prediction; only business inputs, no personal data exists here
    logger.info("prediction", extra={
        "event": "predict", "cinema_code": body.cinema_code, "film_code": body.film_code, "date": body.date.isoformat(),
        "planned_shows": body.planned_shows, "prediction": value, "hist_segment": segment,
        "latency_ms": round((time.perf_counter() - start) * 1000, 3), "model_file": state.model_path})
    return PredictResponse(prediction=value, occupancy_pct=value, cold_start=segment == "cold_film",
                           hist_segment=segment, model_file=state.model_path, snapshot_asof=state.snapshot_asof)
