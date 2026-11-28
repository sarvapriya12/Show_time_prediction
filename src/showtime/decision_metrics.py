"""Decision metrics (V3_PROTOCOL.md change 13): can the model find the busy and the empty shows, and rank them?

busy = actual >= T_HIT (params v3.T_HIT, the train p85); empty = actual <= 5. Ranking metrics are computed PER DATE (each
date's rows are ranked on their own: top ceil(frac * n) rows) and then pooled over dates. Ties are broken by row order.
Actual-level bins (right-open, the last one closed): 0-10, 10-30, 30-60, 60-100.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

LEVEL_LABELS = ("0-10", "10-30", "30-60", "60-100")
LEVEL_CUTS = (10.0, 30.0, 60.0)


def level_index(y) -> np.ndarray:
    """0..3: index of the actual-level bin of each value."""
    return np.digitize(np.asarray(y, dtype=float), LEVEL_CUTS)


def level_labels(y) -> np.ndarray:
    return np.asarray(LEVEL_LABELS, dtype=object)[level_index(y)]


def _ceil_k(frac: float, n: int) -> int:
    """ceil(frac * n) without float noise (0.1 * 30 is 3.0000000000000004)."""
    return int(math.ceil(round(frac * n, 9)))


def _top_mask(dates, score, frac: float, largest: bool) -> np.ndarray:
    """True for the top (largest) / bottom ceil(frac * n) rows of every date, ranked by `score` (NaN ranks last)."""
    score = np.asarray(score, dtype=float)
    key = np.where(np.isnan(score), -np.inf if largest else np.inf, score)
    if largest:
        key = -key
    codes = np.unique(pd.to_datetime(pd.Series(np.asarray(dates))).dt.normalize().to_numpy(), return_inverse=True)[1]
    order = np.lexsort((np.arange(len(score)), key, codes))        # by date, then key, then original position
    sorted_codes = codes[order]
    n_per = np.bincount(codes)
    starts = np.cumsum(n_per) - n_per
    rank_in_date = np.arange(len(score)) - starts[sorted_codes]
    k = np.array([_ceil_k(frac, int(n)) for n in n_per])
    keep = rank_in_date < k[sorted_codes]
    mask = np.zeros(len(score), dtype=bool)
    mask[order[keep]] = True
    return mask


def busy_auc(score, y_bool) -> float:
    """ROC AUC of `score` for the boolean label over all rows (NaN if only one class is present)."""
    y = np.asarray(y_bool, dtype=bool)
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(score, dtype=float)))


def precision_recall_at_top(dates, score, y_bool, frac: float = 0.10) -> dict:
    """Pooled over dates: per date take the top ceil(frac * n) rows by `score`; precision = hits / selected,
    recall = hits / all positive rows."""
    y = np.asarray(y_bool, dtype=bool)
    sel = _top_mask(dates, score, frac, largest=True)
    hits = int((sel & y).sum())
    n_pos = int(y.sum())
    return {"precision": hits / int(sel.sum()) if sel.any() else float("nan"),
            "recall": hits / n_pos if n_pos else float("nan"),
            "n_selected": int(sel.sum()), "n_positive": n_pos, "n_hits": hits, "frac": float(frac)}


def empty_recall_at_bottom(dates, score, empty_bool, frac: float = 0.20) -> dict:
    """Pooled over dates: per date take the BOTTOM ceil(frac * n) rows by `score`; recall of the empty rows."""
    e = np.asarray(empty_bool, dtype=bool)
    sel = _top_mask(dates, score, frac, largest=False)
    hits = int((sel & e).sum())
    n_pos = int(e.sum())
    return {"recall": hits / n_pos if n_pos else float("nan"), "precision": hits / int(sel.sum()) if sel.any() else float("nan"),
            "n_selected": int(sel.sum()), "n_positive": n_pos, "n_hits": hits, "frac": float(frac)}


def spearman_overall(score, y) -> float:
    s, a = np.asarray(score, dtype=float), np.asarray(y, dtype=float)
    if len(s) < 2 or np.ptp(s) == 0 or np.ptp(a) == 0:
        return float("nan")
    return float(spearmanr(s, a).statistic)


def spearman_within_cinema(cinemas, score, y, min_rows: int = 30) -> dict:
    """Mean Spearman correlation over cinemas with >= `min_rows` rows (constant columns are skipped)."""
    df = pd.DataFrame({"c": np.asarray(cinemas), "s": np.asarray(score, dtype=float), "y": np.asarray(y, dtype=float)})
    vals = []
    for _, g in df.groupby("c"):
        if len(g) >= min_rows:
            r = spearman_overall(g["s"].to_numpy(), g["y"].to_numpy())
            if np.isfinite(r):
                vals.append(r)
    return {"mean": float(np.mean(vals)) if vals else float("nan"), "n_cinemas": len(vals), "min_rows": int(min_rows)}


def _deciles(x, n: int = 10) -> np.ndarray:
    """Decile index 0..n-1 by rank of x (equal-size groups, ties broken by position)."""
    r = pd.Series(np.asarray(x, dtype=float)).rank(method="first").to_numpy()
    return np.minimum(((r - 1) * n / len(r)).astype(int), n - 1)


def calibration_deciles(pred, y, n_bins: int = 10) -> list[dict]:
    """Mean predicted vs mean actual per predicted decile (lowest predictions first)."""
    pred, y = np.asarray(pred, dtype=float), np.asarray(y, dtype=float)
    d = _deciles(pred, n_bins)
    return [{"decile": i + 1, "n": int((d == i).sum()), "mean_pred": float(pred[d == i].mean()),
             "mean_actual": float(y[d == i].mean())} for i in range(n_bins) if (d == i).any()]


def hit_prob_calibration(prob, busy, n_bins: int = 10) -> list[dict]:
    """Mean predicted probability vs observed busy rate per decile of the probability."""
    prob, busy = np.asarray(prob, dtype=float), np.asarray(busy, dtype=float)
    d = _deciles(prob, n_bins)
    return [{"decile": i + 1, "n": int((d == i).sum()), "mean_prob": float(prob[d == i].mean()),
             "observed_rate": float(busy[d == i].mean())} for i in range(n_bins) if (d == i).any()]


def bias_by_level(pred, y) -> dict:
    """Per actual-level bin: n, MAE and bias = mean(pred - actual) (negative = under-prediction)."""
    pred, y = np.asarray(pred, dtype=float), np.asarray(y, dtype=float)
    idx = level_index(y)
    out = {}
    for i, label in enumerate(LEVEL_LABELS):
        m = idx == i
        out[label] = {"n": int(m.sum()), "mae": float(np.abs(pred[m] - y[m]).mean()) if m.any() else float("nan"),
                      "bias": float((pred[m] - y[m]).mean()) if m.any() else float("nan")}
    return out


def score_metrics(score, y, dates, cinemas, top_frac: float = 0.10, bottom_frac: float = 0.20, t_hit: float = 46.79,
                  empty_threshold: float = 5.0, min_cinema_rows: int = 30) -> dict:
    """Ranking metrics of ONE score (higher = busier): busy AUC, precision/recall at the top, empty recall at the
    bottom, Spearman overall and within cinema."""
    y = np.asarray(y, dtype=float)
    busy, empty = y >= t_hit, y <= empty_threshold
    return {
        "busy_auc": busy_auc(score, busy),
        "busy_at_top": precision_recall_at_top(dates, score, busy, top_frac),
        "empty_at_bottom": empty_recall_at_bottom(dates, score, empty, bottom_frac),
        "spearman_overall": spearman_overall(score, y),
        "spearman_within_cinema": spearman_within_cinema(cinemas, score, y, min_cinema_rows),
        "n": int(len(y)), "n_busy": int(busy.sum()), "n_empty": int(empty.sum()),
    }


def compare(scores: dict, y, dates, cinemas, prob_keys=("v3_hit_prob",), top_frac: float = 0.10,
            bottom_frac: float = 0.20, t_hit: float = 46.79, empty_threshold: float = 5.0,
            min_cinema_rows: int = 30) -> dict:
    """One table of decision metrics per score: e.g. {"v1_rule": point, "v3_point": point, "v3_hit_prob": probability}.

    Keys in `prob_keys` are probabilities of busy (calibration table vs the observed busy rate); the other scores are
    point predictions (MAE, calibration deciles and bias by level).
    """
    y = np.asarray(y, dtype=float)
    out = {}
    for name, score in scores.items():
        score = np.asarray(score, dtype=float)
        row = score_metrics(score, y, dates, cinemas, top_frac, bottom_frac, t_hit, empty_threshold, min_cinema_rows)
        if name in prob_keys:
            row["kind"] = "probability"
            row["hit_prob_calibration"] = hit_prob_calibration(score, y >= t_hit)
        else:
            row["kind"] = "point"
            row["mae"] = float(np.abs(score - y).mean())
            row["calibration_deciles"] = calibration_deciles(score, y)
            row["bias_by_level"] = bias_by_level(score, y)
        out[name] = row
    return out
