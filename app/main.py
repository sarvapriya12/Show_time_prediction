"""FastAPI service for MP307: POST /predict and GET /health.

The client's two rules live in the request schema, so a bad request gets
status 422 and never reaches the model:
  1. ticket_price_rs above 800 is impossible  -> le=800
  2. distance_to_metro_km below 0 is a typo   -> ge=0
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from showtime.logging_utils import get_json_logger

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
FEATURES = ["ticket_price_rs", "days_since_release", "star_rating", "show_hour",
            "screen_seats", "distance_to_metro_km", "language", "location"]

logger = get_json_logger("mp307-api")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")      # exactly these fields, nothing else

    ticket_price_rs: float = Field(..., ge=0, le=800, description="Ticket price in rupees (max 800)")
    days_since_release: float = Field(..., ge=0, le=365)
    star_rating: float = Field(..., ge=0, le=5)
    show_hour: float = Field(..., ge=0, le=23)
    screen_seats: float = Field(..., gt=0, le=2000)
    distance_to_metro_km: float = Field(..., ge=0, le=100, description="Distance in km (not below 0)")
    language: Literal["hindi", "regional", "english"]
    location: Literal["City Centre", "Mall", "Highway"]


class PredictResponse(BaseModel):
    prediction: float          # predicted occupancy, percent of seats filled
    occupancy_pct: float       # same number under the target's own name
    model_file: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL))
    app.state.model = joblib.load(path)
    app.state.model_path = path.name
    logger.info("model loaded", extra={"event": "startup", "model_file": path.name})
    yield


app = FastAPI(title="MP307 Cinema Show Occupancy", version="1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "model")}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    start = time.perf_counter()
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    row = pd.DataFrame([body.model_dump()], columns=FEATURES)
    value = float(np.clip(model.predict(row)[0], 0.0, 100.0))
    # one JSON line per prediction; only business inputs, no personal data exists here
    logger.info("prediction", extra={"event": "predict", **body.model_dump(),
                                     "occupancy_pct": round(value, 3),
                                     "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                                     "model_file": request.app.state.model_path})
    return PredictResponse(prediction=round(value, 3), occupancy_pct=round(value, 3),
                           model_file=request.app.state.model_path)
