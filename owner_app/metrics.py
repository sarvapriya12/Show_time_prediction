"""Scoring helpers for the owner app (pure functions: numpy / pandas only, no Streamlit).

The model predicts a NUMBER (occupancy in percent of seats sold). It reports no probability and no confidence.
So the usual classification scores (accuracy, precision, recall, F1) are computed AFTER turning both the real and the
predicted occupancy into classes (bands, or busy / not busy, or empty / not empty). Which thresholds are used is a choice
made here, not something the model knows.

    to_band(values, edges, labels)                   occupancy -> band label
    classification_report_bands(actual, predicted)   accuracy, confusion matrix, per-band P/R/F1, macro / weighted averages
    binary_report(actual, predicted, threshold, positive)   busy (>= T) or empty (< E): accuracy, P, R, F1, TP/FP/FN/TN
    regression_report(actual, predicted)             MAE, median error, RMSE, R2, bias, share within N points
    certainty_categories(actual, predicted, ...)     Sure / Unsure / Wrong by how close the prediction was
    evidence_strength(df, ...)                       Strong / Medium / Weak from the features the model had
    category_table(df, ...)                          counts and shares overall, by segment, by actual band, by evidence
    measure_latency / batch_throughput               in-process compute time of the single-query and the batch path
    full_metrics_panel(df, params)                   everything above in one dict

Zero-division convention: precision, recall and F1 are 0.0 when their denominator is 0 (as scikit-learn's zero_division=0),
and R2 is NaN when the actual values are all equal.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

DEFAULT_EDGES = (10.0, 30.0, 60.0)
DEFAULT_BUSY = 30.0
DEFAULT_EMPTY = 5.0
DEFAULT_SURE = 5.0
DEFAULT_UNSURE = 10.0
DEFAULT_STRONG_AGE = 7.0
WITHIN_POINTS = (2, 5, 10, 20)
CATEGORIES = ("Sure", "Unsure", "Wrong")
EVIDENCE = ("Strong", "Medium", "Weak")
LATENCY_NOTE = "In-process compute time: the HTTP API adds network and JSON overhead on top."


def _num(x) -> str:
    return f"{x:g}"


def default_labels(edges) -> list[str]:
    """['Low (<10%)', 'Medium (10-30%)', 'High (30-60%)', 'Very high (60%+)'] for the default edges; generic names otherwise."""
    e = [float(v) for v in edges]
    names = {1: ["Low", "High"], 2: ["Low", "Medium", "High"], 3: ["Low", "Medium", "High", "Very high"]}.get(
        len(e), [f"Band {i + 1}" for i in range(len(e) + 1)])
    out = [f"{names[0]} (<{_num(e[0])}%)"]
    out += [f"{names[i]} ({_num(e[i - 1])}-{_num(e[i])}%)" for i in range(1, len(e))]
    out.append(f"{names[-1]} ({_num(e[-1])}%+)")
    return out


def _check_edges(edges) -> list[float]:
    e = [float(v) for v in edges]
    if not e:
        raise ValueError("give at least one band edge")
    if any(b <= a for a, b in zip(e, e[1:])):
        raise ValueError("band edges must be strictly increasing")
    if e[0] <= 0 or e[-1] > 100:
        raise ValueError("band edges must lie between 0 and 100")
    return e


def to_band(values, edges=DEFAULT_EDGES, labels=None) -> pd.Series:
    """Band label of each value: value < edges[0] -> first band; edges[i-1] <= value < edges[i] -> band i; >= edges[-1] -> last."""
    e = _check_edges(edges)
    labels = list(labels) if labels is not None else default_labels(e)
    if len(labels) != len(e) + 1:
        raise ValueError(f"need {len(e) + 1} labels for {len(e)} edges")
    v = np.asarray(values, dtype=float)
    idx = np.digitize(v, e, right=False)
    s = pd.Series(pd.Categorical.from_codes(idx, categories=labels, ordered=True))
    if isinstance(values, pd.Series):
        s.index = values.index
    return s


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return float(p), float(r), float(f)


def _pair(actual, predicted) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(actual, dtype=float).ravel()
    p = np.asarray(predicted, dtype=float).ravel()
    if a.shape != p.shape:
        raise ValueError("actual and predicted must have the same length")
    if len(a) and not (np.isfinite(a).all() and np.isfinite(p).all()):
        raise ValueError("actual and predicted must be finite")
    return a, p


def classification_report_bands(actual, predicted, edges=DEFAULT_EDGES, labels=None) -> dict:
    """Occupancy turned into bands; accuracy = share of shows whose predicted band equals the actual band.

    Returns dict: n, edges, labels, accuracy, confusion (DataFrame, rows = actual band, columns = predicted band),
    per_band (precision, recall, f1, support per band), macro (unweighted mean over ALL bands, empty ones count as 0 like
    scikit-learn with labels=...), weighted (weighted by support).
    """
    a, p = _pair(actual, predicted)
    e = _check_edges(edges)
    labels = list(labels) if labels is not None else default_labels(e)
    ai, pi = np.digitize(a, e), np.digitize(p, e)
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (ai, pi), 1)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    support = cm.sum(axis=1)
    rows = [_prf(tp[i], fp[i], fn[i]) for i in range(k)]
    per = pd.DataFrame(rows, columns=["precision", "recall", "f1"], index=labels)
    per["support"] = support
    n = int(cm.sum())
    macro = {c: float(per[c].mean()) for c in ("precision", "recall", "f1")}
    w = support / n if n else np.zeros(k)
    weighted = {c: float((per[c].to_numpy() * w).sum()) for c in ("precision", "recall", "f1")}
    conf = pd.DataFrame(cm, index=pd.Index(labels, name="actual"), columns=pd.Index(labels, name="predicted"))
    return {"n": n, "edges": e, "labels": labels, "accuracy": float(tp.sum() / n) if n else 0.0, "confusion": conf,
            "per_band": per, "macro": macro, "weighted": weighted}


def binary_report(actual, predicted, threshold: float | None = None, positive: str = "busy") -> dict:
    """Two-class view. busy: actual >= T vs predicted >= T (default T = 30). empty: actual < E vs predicted < E (default E = 5).

    Positive class = busy (or empty). precision = TP / (TP + FP), recall = TP / (TP + FN), F1 their harmonic mean;
    a zero denominator gives 0.0. support = number of actually positive shows.
    """
    if positive not in ("busy", "empty"):
        raise ValueError("positive must be 'busy' or 'empty'")
    if threshold is None:
        threshold = DEFAULT_BUSY if positive == "busy" else DEFAULT_EMPTY
    a, p = _pair(actual, predicted)
    if positive == "busy":
        ya, yp = a >= threshold, p >= threshold
        definition = f"busy = occupancy >= {_num(threshold)}%"
    else:
        ya, yp = a < threshold, p < threshold
        definition = f"empty = occupancy < {_num(threshold)}%"
    tp, fp = int((ya & yp).sum()), int((~ya & yp).sum())
    fn, tn = int((ya & ~yp).sum()), int((~ya & ~yp).sum())
    prec, rec, f1 = _prf(tp, fp, fn)
    n = len(a)
    return {"positive": positive, "threshold": float(threshold), "definition": definition, "n": n,
            "accuracy": (tp + tn) / n if n else 0.0, "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "support": tp + fn, "prevalence": (tp + fn) / n if n else 0.0}


def regression_report(actual, predicted) -> dict:
    """MAE, median absolute error, RMSE, R2, bias (mean predicted - mean actual) and share within 2/5/10/20 points (<=)."""
    a, p = _pair(actual, predicted)
    n = len(a)
    if n == 0:
        nan = float("nan")
        return {"n": 0, "mae": nan, "median_ae": nan, "rmse": nan, "r2": nan, "bias": nan,
                **{f"within_{w}": nan for w in WITHIN_POINTS}}
    err = p - a
    ae = np.abs(err)
    sst = float(((a - a.mean()) ** 2).sum())
    out = {"n": n, "mae": float(ae.mean()), "median_ae": float(np.median(ae)), "rmse": float(np.sqrt((err ** 2).mean())),
           "r2": float(1.0 - (err ** 2).sum() / sst) if sst > 0 else float("nan"), "bias": float(err.mean())}
    for w in WITHIN_POINTS:
        out[f"within_{w}"] = float((ae <= w).mean())
    return out


def certainty_categories(actual, predicted, sure_max: float = DEFAULT_SURE, unsure_max: float = DEFAULT_UNSURE) -> pd.Series:
    """'Sure' (abs error <= sure_max), 'Unsure' (sure_max < abs error <= unsure_max), 'Wrong' (abs error > unsure_max).

    This describes how close the prediction turned out to be to the real value AFTER the fact. It is NOT a confidence
    score reported by the model (the model has none): it cannot be known before the day.
    """
    if sure_max < 0 or unsure_max < sure_max:
        raise ValueError("need 0 <= sure_max <= unsure_max")
    a, p = _pair(actual, predicted)
    ae = np.abs(p - a)
    codes = np.where(ae <= sure_max, 0, np.where(ae <= unsure_max, 1, 2))
    s = pd.Series(pd.Categorical.from_codes(codes, categories=list(CATEGORIES), ordered=True))
    if isinstance(actual, pd.Series):
        s.index = actual.index
    return s


def evidence_strength(df: pd.DataFrame, strong_max_age: float = DEFAULT_STRONG_AGE) -> pd.Series:
    """How much the model had to go on, from the features it was given (not from the outcome).

    Strong: hist_segment == 'warm_pair' (this film was already shown at this cinema before the cutoff) AND the pair's last
            known day is at most `strong_max_age` days (default 7) before the cutoff (column pair_last_age).
    Medium: warm_pair with older data (age > strong_max_age, or the age is unknown), OR 'warm_film_cold_pair'
            (the film is known elsewhere but not yet at this cinema).
    Weak:   'cold_film' (the film is unknown at the cutoff) and anything else.
    """
    seg = df["hist_segment"].astype(str)
    age = pd.to_numeric(df["pair_last_age"], errors="coerce") if "pair_last_age" in df.columns else pd.Series(np.nan, index=df.index)
    warm = seg == "warm_pair"
    strong = warm & (age <= strong_max_age)
    medium = (warm & ~strong) | (seg == "warm_film_cold_pair")
    out = np.where(strong, "Strong", np.where(medium, "Medium", "Weak"))
    return pd.Series(pd.Categorical(out, categories=list(EVIDENCE), ordered=True), index=df.index)


def _breakdown(group: pd.Series, category: pd.Series, order=None) -> pd.DataFrame:
    ct = pd.crosstab(group, category).reindex(columns=list(CATEGORIES), fill_value=0)
    if order is not None:
        ct = ct.reindex([o for o in order])
        ct = ct.fillna(0).astype(int)
    ct.index.name = None
    ct.columns.name = None
    n = ct.sum(axis=1)
    out = ct.copy()
    out.insert(0, "n", n)
    for c in CATEGORIES:
        out[f"{c} %"] = np.where(n > 0, ct[c] / n.where(n > 0, 1) * 100.0, np.nan)
    return out


def category_table(df: pd.DataFrame, edges=DEFAULT_EDGES, sure_max: float = DEFAULT_SURE, unsure_max: float = DEFAULT_UNSURE,
                   strong_max_age: float = DEFAULT_STRONG_AGE) -> dict:
    """Sure / Unsure / Wrong counts and shares, computed from df (columns actual, predicted, hist_segment, pair_last_age).

    Returns dict: overall (count, share per category), by_segment, by_band (actual level), by_evidence (the cross-tab of
    category x evidence strength, from the data), plus the per-row Series 'category', 'evidence' and 'band'.
    """
    cat = certainty_categories(df["actual"].to_numpy(), df["predicted"].to_numpy(), sure_max, unsure_max)
    cat.index = df.index
    ev = evidence_strength(df, strong_max_age)
    band = to_band(df["actual"].to_numpy(dtype=float), edges)
    band.index = df.index
    n = len(df)
    counts = cat.value_counts().reindex(list(CATEGORIES), fill_value=0)
    overall = pd.DataFrame({"count": counts.astype(int), "share": counts / n if n else np.nan})
    overall.index = list(CATEGORIES)
    segs = [s for s in ("warm_pair", "warm_film_cold_pair", "cold_film") if s in set(df["hist_segment"].astype(str))]
    return {"overall": overall,
            "by_segment": _breakdown(df["hist_segment"].astype(str), cat, segs),
            "by_band": _breakdown(band.astype(str), cat, list(band.cat.categories)),
            "by_evidence": _breakdown(ev.astype(str), cat, list(EVIDENCE)),
            "category": cat, "evidence": ev, "band": band}


# ------------------------------------------------------------------------------------------------ speed
def measure_latency(fn, queries: pd.DataFrame, n: int = 200, seed: int = 0) -> dict:
    """Time `fn(one_row_frame)` on n random rows of `queries` (one call per row); milliseconds.

    `fn` should be the same single-query path the API uses (the app passes model_access.predict_queries bound to the
    history and the model). `queries` is never modified: each call gets a fresh one-row copy.
    """
    if len(queries) == 0:
        raise ValueError("no queries to time")
    rng = np.random.default_rng(seed)
    pos = rng.choice(len(queries), size=n, replace=n > len(queries))
    times = np.empty(n)
    for k, i in enumerate(pos):
        q = queries.iloc[[int(i)]].copy()
        t0 = time.perf_counter()
        fn(q)
        times[k] = (time.perf_counter() - t0) * 1000.0
    return {"n": int(n), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "mean_ms": float(times.mean()), "max_ms": float(times.max()), "note": LATENCY_NOTE}


def batch_throughput(fn_batch, queries: pd.DataFrame) -> dict:
    """Rows per second of ONE vectorised call over all `queries`."""
    t0 = time.perf_counter()
    fn_batch(queries)
    sec = max(time.perf_counter() - t0, 1e-9)
    return {"rows": int(len(queries)), "seconds": float(sec), "rows_per_second": float(len(queries) / sec), "note": LATENCY_NOTE}


# ------------------------------------------------------------------------------------------------ everything
@dataclass(frozen=True)
class PanelParams:
    edges: tuple = DEFAULT_EDGES
    busy_threshold: float = DEFAULT_BUSY
    empty_threshold: float = DEFAULT_EMPTY
    sure_max: float = DEFAULT_SURE
    unsure_max: float = DEFAULT_UNSURE
    strong_max_age: float = DEFAULT_STRONG_AGE


def validate_params(params: dict) -> list[str]:
    """Plain-language problems with the control values (empty list = fine)."""
    p = {**asdict(PanelParams()), **(params or {})}
    problems = []
    try:
        _check_edges(p["edges"])
    except ValueError as exc:
        problems.append(f"Band edges: {exc}.")
    if not 0 < float(p["busy_threshold"]) <= 100:
        problems.append("The busy threshold must be between 0 and 100.")
    if not 0 < float(p["empty_threshold"]) <= 100:
        problems.append("The empty threshold must be between 0 and 100.")
    if float(p["sure_max"]) < 0 or float(p["unsure_max"]) < float(p["sure_max"]):
        problems.append("The 'Sure' limit must be 0 or more and not larger than the 'Unsure' limit.")
    return problems


def full_metrics_panel(df: pd.DataFrame, params: dict | None = None) -> dict:
    """Every score for the rendering code. df needs actual and predicted (percent) and hist_segment; pair_last_age is optional.

    params keys (all optional): edges, busy_threshold, empty_threshold, sure_max, unsure_max, strong_max_age.
    """
    p = {**asdict(PanelParams()), **(params or {})}
    problems = validate_params(p)
    if problems:
        raise ValueError(" ".join(problems))
    for col in ("actual", "predicted"):
        if col not in df.columns:
            raise ValueError(f"results lack the column {col!r}")
    if "hist_segment" not in df.columns:
        df = df.assign(hist_segment="cold_film")
    a, pr = df["actual"].to_numpy(dtype=float), df["predicted"].to_numpy(dtype=float)
    cats = category_table(df, p["edges"], p["sure_max"], p["unsure_max"], p["strong_max_age"])
    return {"n": int(len(df)), "params": p,
            "bands": classification_report_bands(a, pr, p["edges"]),
            "busy": binary_report(a, pr, p["busy_threshold"], "busy"),
            "empty": binary_report(a, pr, p["empty_threshold"], "empty"),
            "regression": regression_report(a, pr),
            "categories": cats}
