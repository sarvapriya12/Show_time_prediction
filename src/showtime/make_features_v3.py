"""DVC stage `features_v3`: features.parquet + cleaned parquet -> features_v3.parquet (`python -m showtime.make_features_v3`).

History = all cleaned rows; every row is also a query (planned_shows = show_time), exactly as in make_features. The G0 columns
are recomputed through `build_features_v3` and asserted equal to the stored ones (1e-9); the new groups G1 / G2 / G4 are added.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from showtime.config import load_params, resolve
from showtime.eda import jsonable
from showtime.features import FEATURE_COLUMNS, SEGMENT_COLUMN, SEGMENTS, assert_no_leak
from showtime.features_v3 import COUNT_COLUMNS, FEATURE_COLUMNS_V3, FEATURE_GROUPS, NEW_COLUMNS, build_features_v3
from showtime.splits import SPLITS

log = logging.getLogger("showtime.make_features_v3")

FEATURES_PATH = "data/processed/features.parquet"
FEATURES_V3_PATH = "data/processed/features_v3.parquet"
REPORT_PATH = "reports/features_v3_report.json"


def make_features_v3_frame(df: pd.DataFrame, stored: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, dict]:
    """`stored` = features.parquet (same rows, same order as the cleaned frame `df`). Returns (table, report)."""
    if not stored["record_id"].equals(df["record_id"].reset_index(drop=True)):
        raise ValueError("features.parquet and the cleaned parquet do not list the same rows in the same order")
    queries = df[["record_id", "cinema_code", "film_code", "date"]].assign(planned_shows=df["show_time"])

    t0 = time.perf_counter()
    feats = build_features_v3(df, queries, params).reset_index(drop=True)
    runtime = time.perf_counter() - t0
    assert_no_leak(feats[FEATURE_COLUMNS_V3], params)

    # G0 must be exactly what the v1 pipeline stored
    g0_diff = 0.0
    for col in FEATURE_COLUMNS:
        a, b = feats[col].to_numpy(dtype=float), stored[col].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"G0 column {col}: NaN pattern differs from features.parquet")
        diff = np.abs(a - b)
        col_max = float(diff[~np.isnan(diff)].max()) if (~np.isnan(diff)).any() else 0.0
        if col_max > 1e-9:
            raise AssertionError(f"G0 column {col} differs from features.parquet (max abs diff {col_max:.3g})")
        g0_diff = max(g0_diff, col_max)
    if not (feats[SEGMENT_COLUMN].to_numpy() == stored[SEGMENT_COLUMN].to_numpy()).all():
        raise AssertionError("hist_segment differs from features.parquet")

    out = pd.concat([stored.reset_index(drop=True), feats[NEW_COLUMNS]], axis=1)
    split = out["split"]
    report = {
        "rows": int(len(out)),
        "rows_per_split": {s: int((split == s).sum()) for s in SPLITS},
        "runtime_seconds": round(runtime, 2),
        "horizon_days": int(params["contract"]["horizon_days"]),
        "constants": {k: v for k, v in params["v3"].items()},
        "feature_groups": FEATURE_GROUPS,
        "new_columns": NEW_COLUMNS,
        "g0_max_abs_diff_vs_stored": g0_diff,
        "nan_rate_per_feature_by_split": {
            s: {f: round(float(out.loc[split == s, f].isna().mean()), 4) for f in NEW_COLUMNS} for s in SPLITS},
        "nan_rate_per_feature_by_hist_segment": {
            seg: {f: round(float(out.loc[out[SEGMENT_COLUMN] == seg, f].isna().mean()), 4) for f in NEW_COLUMNS}
            for seg in SEGMENTS},
        "rows_per_hist_segment": {seg: int((out[SEGMENT_COLUMN] == seg).sum()) for seg in SEGMENTS},
        "count_columns_note": f"{list(COUNT_COLUMNS)} are counts (0, never NaN)",
    }
    return out, report


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = load_params()
    df = pd.read_parquet(resolve(params["contract"]["paths"]["clean"]))
    stored = pd.read_parquet(resolve(FEATURES_PATH))
    out, report = make_features_v3_frame(df, stored, params)

    path = resolve(FEATURES_V3_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    rep = resolve(REPORT_PATH)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(jsonable(report), indent=2) + "\n", encoding="utf-8")
    log.info("v3 features for %d rows in %.1fs -> %s, %s", len(out), report["runtime_seconds"], path, rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
