"""Shared fixtures. Tests build tiny data themselves: the CSVs are not in git."""
import joblib
import numpy as np
import pandas as pd
import pytest

from showtime import modeling

COLS = {
    "id": "record_id", "date": "date", "target": "occupancy_pct", "group": "location",
    "numeric": ["ticket_price_rs", "days_since_release", "star_rating", "show_hour",
                "screen_seats", "distance_to_metro_km"],
    "categorical": ["language", "location"],
}
CHECKS = {
    "sentinel_candidates": [-1, -999, 999, 9999, -9999, 99999], "sentinel_min_count": 3,
    "unit_factors": [10, 12, 60, 100, 1000], "unit_ratio_threshold": 5.0,
    "stuck_min_run": 8, "leak_corr_threshold": 0.95, "target_max_pct": 100.0,
}


def make_frame(n=120, seed=0) -> pd.DataFrame:
    """A small clean frame shaped like train.csv (no leak column)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(n)],
        "date": pd.date_range("2026-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "ticket_price_rs": rng.integers(100, 500, n),
        "days_since_release": rng.integers(0, 40, n),
        "star_rating": rng.uniform(1, 5, n).round(1),
        "show_hour": rng.integers(9, 23, n),
        "screen_seats": rng.integers(80, 400, n),
        "distance_to_metro_km": rng.uniform(0.1, 5, n).round(2),
        "language": rng.choice(["hindi", "regional", "english"], n),
        "location": rng.choice(["City Centre", "Mall", "Highway"], n),
    })
    df["occupancy_pct"] = (95 - 0.1 * df["ticket_price_rs"] + rng.normal(0, 2, n)).clip(5, 99).round(1)
    return df


@pytest.fixture
def frame():
    return make_frame()


@pytest.fixture
def tiny_model_path(tmp_path, frame):
    """A real fitted pipeline saved to a temp file for the API tests."""
    pipe = modeling.build_pipeline("ridge", {"alpha": 1.0}, COLS, 0)
    pipe.fit(frame[modeling.feature_columns(COLS)], frame[COLS["target"]])
    path = tmp_path / "model.joblib"
    joblib.dump(pipe, path)
    return path
