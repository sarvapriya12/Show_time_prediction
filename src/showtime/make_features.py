"""DVC stage `features`: cleaned parquet -> point-in-time features for every row (`python -m showtime.make_features`).

History = all cleaned rows; every row is also a query (planned_shows = show_time). The split only decides
which rows supply labels; features never look at rows dated after D - horizon.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from showtime.config import load_params, resolve
from showtime.eda import jsonable
from showtime.features import FEATURE_COLUMNS, SEGMENT_COLUMN, SEGMENTS, assert_no_leak, build_features
from showtime.groups import cinema_seats_per_show, fit_size_band_edges, size_band
from showtime.splits import SPLITS, assign_split

log = logging.getLogger("showtime.make_features")

FEATURES_PATH = "data/processed/features.parquet"
REPORT_PATH = "reports/features_report.json"
ID_COLUMNS = ["record_id", "date", "film_code", "cinema_code"]


def make_features_frame(df: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, dict]:
    """Feature table + report dict for a cleaned frame."""
    c = params["contract"]
    target = c["target"]
    split = assign_split(df, params)
    train = df[split == "train"]

    t0 = time.perf_counter()
    queries = df[["record_id", "cinema_code", "film_code", "date"]].assign(planned_shows=df["show_time"])
    feats = build_features(df, queries, params)
    runtime = time.perf_counter() - t0
    assert_no_leak(feats[FEATURE_COLUMNS], params)

    edges = fit_size_band_edges(train)
    per_cinema = cinema_seats_per_show(train)
    out = pd.concat([
        df[ID_COLUMNS].reset_index(drop=True),
        pd.DataFrame({"split": split.to_numpy()}),
        df[[target, "target_clipped"]].reset_index(drop=True),
        feats.drop(columns="record_id").reset_index(drop=True),
    ], axis=1)
    out["film_unseen_in_train"] = ~df["film_code"].isin(train["film_code"].unique()).to_numpy()
    out[c["group_column"]] = size_band(df["cinema_code"].map(per_cinema), edges).to_numpy()

    report = {
        "rows": int(len(out)),
        "rows_per_split": {s: int((out["split"] == s).sum()) for s in SPLITS},
        "runtime_seconds": round(runtime, 2),
        "horizon_days": int(c["horizon_days"]),
        "size_band_edges_train": [edges[0], edges[1]],
        "size_band_counts_train_rows": out.loc[out["split"] == "train", c["group_column"]].value_counts().to_dict(),
        "nan_rate_per_feature": {
            s: {f: round(float(out.loc[out["split"] == s, f].isna().mean()), 4) for f in FEATURE_COLUMNS}
            for s in SPLITS},
        "hist_segment_share": {
            s: {seg: round(float((out.loc[out["split"] == s, SEGMENT_COLUMN] == seg).mean()), 4) for seg in SEGMENTS}
            for s in SPLITS},
        "film_unseen_in_train_share": {
            s: round(float(out.loc[out["split"] == s, "film_unseen_in_train"].mean()), 4) for s in SPLITS},
    }
    return out, report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = load_params()
    df = pd.read_parquet(resolve(params["contract"]["paths"]["clean"]))
    out, report = make_features_frame(df, params)

    path = resolve(FEATURES_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    rep = resolve(REPORT_PATH)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(jsonable(report), indent=2) + "\n", encoding="utf-8")
    log.info("features for %d rows in %.1fs -> %s, %s", len(out), report["runtime_seconds"], path, rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
