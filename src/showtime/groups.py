"""Group column `cinema_size_band`: tertile of the per-cinema seats_per_show estimate, edges fixed on train."""
from __future__ import annotations

import numpy as np
import pandas as pd

from showtime.features import seat_rows_mask, seats_per_show_rows

BANDS = ("small", "medium", "large")
UNKNOWN = "unknown"
DEFAULT_MIN_OCC = 5.0   # same threshold as params contract.data_checks.unit_min_occu_for_seats


def cinema_seats_per_show(df: pd.DataFrame, min_occ: float = DEFAULT_MIN_OCC) -> pd.Series:
    """Per-cinema mode of round(capacity / show_time) over rows with occu_perc >= min_occ (ties -> smaller value)."""
    rows = df[seat_rows_mask(df, min_occ)]
    tab = pd.DataFrame({"cinema_code": rows["cinema_code"].to_numpy(), "spp": seats_per_show_rows(rows).to_numpy()})
    counts = tab.groupby(["cinema_code", "spp"]).size().rename("n").reset_index()
    counts = counts.sort_values(["cinema_code", "n", "spp"], ascending=[True, False, True], kind="stable")
    best = counts.drop_duplicates("cinema_code")
    return pd.Series(best["spp"].to_numpy(dtype=float), index=best["cinema_code"].to_numpy(), name="seats_per_show")


def fit_size_band_edges(train_history: pd.DataFrame, min_occ: float = DEFAULT_MIN_OCC) -> tuple[float, float]:
    """(q33, q66) of the per-cinema seats_per_show estimate, using the TRAIN rows passed in only."""
    per_cinema = cinema_seats_per_show(train_history, min_occ)
    if per_cinema.empty:
        raise ValueError("no cinema has a seats_per_show estimate in the train rows")
    q33, q66 = np.quantile(per_cinema.to_numpy(), [1 / 3, 2 / 3])
    return float(q33), float(q66)


def size_band(seats_per_show: pd.Series, edges: tuple[float, float]) -> pd.Series:
    """'small' (<= q33), 'medium' (<= q66), 'large' (> q66); 'unknown' where the estimate is NaN."""
    q33, q66 = edges
    x = pd.to_numeric(seats_per_show, errors="coerce")
    band = np.where(x.isna(), UNKNOWN, np.where(x <= q33, "small", np.where(x <= q66, "medium", "large")))
    return pd.Series(band, index=seats_per_show.index, dtype=object, name="cinema_size_band")
