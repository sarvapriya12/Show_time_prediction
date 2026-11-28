"""History snapshot shipped with the model: the cleaned rows the API needs to compute features at request time.

    export_snapshot(clean_df, params, path_dir)   writes history_snapshot.parquet + snapshot_meta.json
    load_snapshot(path_dir) -> (history_df, meta)
    history_for_query(history, cinema_code, film_code)   rows needed for ONE query (latency optimisation)

The snapshot holds ALL cleaned rows (only the columns `features.build_features` reads, sorted by
date, cinema, film, with compact integer dtypes; floats stay float64 so the features are bit-identical to training).

`history_for_query` keeps the rows of the query's cinema UNION the rows of the query's film. Every feature is built
from one of three row sets: the film (film_age_days, film_breadth_7d, film_occ_7d, film_trend), the cinema
(cin_*, cin_nfilms_7d, cin_seats_per_show) or the film x cinema pair (a subset of both). So the union gives the same
features as the full history. This is a speed-up only; tests/test_snapshot.py proves the equality.

    python -m showtime.snapshot      builds both files in models/ from data/processed/cinema_clean.parquet
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from showtime.config import ROOT, load_params, resolve, sha256_of
from showtime.features import HISTORY_COLUMNS

SNAPSHOT_FILE = "history_snapshot.parquet"
META_FILE = "snapshot_meta.json"

_DTYPES = {"film_code": "int16", "cinema_code": "int16", "show_time": "int16"}


def export_snapshot(clean_df: pd.DataFrame, params: dict, path_dir) -> dict:
    """Write the snapshot parquet and its meta json into `path_dir`; return the meta dict."""
    missing = [c for c in HISTORY_COLUMNS if c not in clean_df.columns]
    if missing:
        raise ValueError(f"clean frame lacks columns: {missing}")
    df = clean_df[HISTORY_COLUMNS].copy()
    if df[["film_code", "cinema_code", "date", "show_time"]].isna().any().any():
        raise ValueError("film_code, cinema_code, date and show_time must not be missing")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("film_code", "cinema_code"):
        if int(df[col].min()) <= 0 or int(df[col].max()) > int(params["contract"]["api"]["cinema_code"]["le"]):
            raise ValueError(f"{col} outside the API range")
    df = df.astype(_DTYPES)
    for col in ("occu_perc", "capacity", "ticket_price"):
        df[col] = df[col].astype("float64")
    df = df.sort_values(["date", "cinema_code", "film_code"], kind="stable").reset_index(drop=True)

    path_dir = Path(path_dir)
    path_dir.mkdir(parents=True, exist_ok=True)
    parquet = path_dir / SNAPSHOT_FILE
    df.to_parquet(parquet, index=False, compression="zstd")
    meta = {
        "snapshot_asof": f"{df['date'].max():%Y-%m-%d}",
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "sha256_of_parquet": sha256_of(parquet),
    }
    (path_dir / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_snapshot(path_dir) -> tuple[pd.DataFrame, dict]:
    """Read the snapshot parquet and meta; raise if the parquet does not match the recorded sha256."""
    path_dir = Path(path_dir)
    meta = json.loads((path_dir / META_FILE).read_text(encoding="utf-8"))
    parquet = path_dir / SNAPSHOT_FILE
    if sha256_of(parquet) != meta["sha256_of_parquet"]:
        raise ValueError(f"{parquet} does not match sha256_of_parquet in {META_FILE}")
    history = pd.read_parquet(parquet)
    history["date"] = pd.to_datetime(history["date"])
    return history, meta


def history_for_query(history: pd.DataFrame, cinema_code, film_code) -> pd.DataFrame:
    """Rows of `cinema_code` UNION rows of `film_code` (None / NaN film: the cinema rows only)."""
    mask = history["cinema_code"].to_numpy() == cinema_code
    if film_code is not None and not (isinstance(film_code, float) and np.isnan(film_code)):
        mask = mask | (history["film_code"].to_numpy() == film_code)
    return history[mask]


def main() -> None:
    params = load_params()
    clean = resolve(params["contract"]["paths"]["clean"])
    if not clean.exists():
        raise SystemExit(f"{clean} is missing: run `python -m showtime.clean_data` first")
    meta = export_snapshot(pd.read_parquet(clean), params, ROOT / "models")
    json.dump(meta, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
