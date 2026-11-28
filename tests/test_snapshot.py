"""History snapshot: export/load round trip and the proof that pre-filtering history per query changes nothing."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from showtime.features import HISTORY_COLUMNS, build_features
from showtime.snapshot import META_FILE, SNAPSHOT_FILE, export_snapshot, history_for_query, load_snapshot
from tests.test_features import make_history, make_queries

CHECK = dict(check_dtype=False, rtol=0, atol=0)      # exact (NaN == NaN)
# window sums use cumulative sums over the loaded rows, so a different row subset changes the last bits (about 1e-13)
FEATURE_CHECK = dict(check_dtype=False, rtol=1e-9, atol=1e-9)


def test_export_load_round_trip(tmp_path, history, params):
    meta = export_snapshot(history, params, tmp_path)
    loaded, meta2 = load_snapshot(tmp_path)
    assert meta == meta2 == json.loads((tmp_path / META_FILE).read_text())
    assert meta["snapshot_asof"] == f"{history['date'].max():%Y-%m-%d}"
    assert meta["n_rows"] == len(history) == len(loaded)
    assert meta["columns"] == HISTORY_COLUMNS == list(loaded.columns)
    assert meta["sha256_of_parquet"] == hashlib.sha256((tmp_path / SNAPSHOT_FILE).read_bytes()).hexdigest()
    # same rows (sorted), values unchanged, compact integer dtypes
    key = ["date", "cinema_code", "film_code", "occu_perc", "show_time", "capacity", "ticket_price"]
    want = history.sort_values(key).reset_index(drop=True)[HISTORY_COLUMNS]
    got = loaded.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(got, want, **CHECK)
    assert loaded["date"].is_monotonic_increasing
    assert loaded["film_code"].dtype == np.int16 and loaded["cinema_code"].dtype == np.int16


def test_load_detects_a_changed_parquet(tmp_path, history, params):
    export_snapshot(history, params, tmp_path)
    export_snapshot(history.head(50), params, tmp_path / "other")
    (tmp_path / SNAPSHOT_FILE).write_bytes((tmp_path / "other" / SNAPSHOT_FILE).read_bytes())
    with pytest.raises(ValueError, match="sha256"):
        load_snapshot(tmp_path)


def test_export_rejects_missing_columns_and_bad_codes(tmp_path, history, params):
    with pytest.raises(ValueError, match="lacks columns"):
        export_snapshot(history.drop(columns=["capacity"]), params, tmp_path)
    bad = history.copy()
    bad.loc[bad.index[0], "cinema_code"] = 10001
    with pytest.raises(ValueError, match="outside the API range"):
        export_snapshot(bad, params, tmp_path)


def test_history_for_query_is_cinema_union_film(history):
    sub = history_for_query(history, 12, 103)
    assert set(sub.index) == set(history.index[(history["cinema_code"] == 12) | (history["film_code"] == 103)])
    only_cin = history_for_query(history, 12, None)
    assert set(only_cin.index) == set(history.index[history["cinema_code"] == 12])
    assert history_for_query(history, 12, float("nan")).equals(only_cin)
    assert len(history_for_query(history, 9999, 9999)) == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_prefilter_does_not_change_features(seed, params):
    """build_features on the per-query pre-filtered history == build_features on the full history (equal up to float rounding, 1e-9; the segment and the count features exactly)."""
    history = make_history(seed=seed)
    queries = make_queries(history, n=120, seed=seed + 10)
    full = build_features(history, queries, params)
    parts = []
    for i in range(len(queries)):
        q = queries.iloc[[i]]
        hist = history_for_query(history, q["cinema_code"].iloc[0], q["film_code"].iloc[0])
        parts.append(build_features(hist, q, params))
    pd.testing.assert_frame_equal(pd.concat(parts), full, **FEATURE_CHECK)
    exact = ["hist_segment", "film_is_new", "film_breadth_7d", "pair_ndays_7d", "cin_nfilms_7d", "dow",
             "cin_seats_per_show", "pair_last", "pair_last_age", "film_age_days"]
    pd.testing.assert_frame_equal(pd.concat(parts)[exact], full[exact], **CHECK)
    assert (full["hist_segment"] == "cold_film").any() and (full["hist_segment"] == "warm_pair").any()
