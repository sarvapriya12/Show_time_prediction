"""Evaluation helpers: MAE, MAE by segment, date-block bootstrap of the gain, permutation importance."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT_COLUMNS = ("hist_segment", "cinema_size_band", "film_unseen_in_train")


def mae(y, pred) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float))))


def mae_by(df: pd.DataFrame, y, pred, col: str) -> dict[str, dict]:
    """MAE and row count per value of df[col]: {value: {"mae": ..., "n": ...}} (keys as strings)."""
    err = pd.Series(np.abs(np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)), index=df.index)
    g = err.groupby(df[col].astype(str))
    return {str(k): {"mae": float(v.mean()), "n": int(len(v))} for k, v in g}


def mae_tables(df: pd.DataFrame, y, pred, columns=SEGMENT_COLUMNS) -> dict:
    """Overall MAE plus the by-column tables."""
    out = {"overall": mae(y, pred), "n": int(len(df))}
    for col in columns:
        out[col] = mae_by(df, y, pred, col)
    return out


def date_block_bootstrap_gain(df: pd.DataFrame, y, pred_model, pred_base, n_boot: int = 2000, seed: int = 42,
                              ci: float = 0.95, date_col: str = "date") -> dict:
    """Gain = 1 - MAE_model / MAE_base, resampling WHOLE DATES with replacement (rows of one date are correlated).

    Returns the point estimate on the full sample and the central `ci` interval over `n_boot` resamples.
    """
    y = np.asarray(y, dtype=float)
    em = np.abs(y - np.asarray(pred_model, dtype=float))
    eb = np.abs(y - np.asarray(pred_base, dtype=float))
    dates = pd.to_datetime(df[date_col]).dt.normalize().to_numpy()
    codes, inv = np.unique(dates, return_inverse=True)
    n_dates = len(codes)
    sum_m = np.bincount(inv, weights=em, minlength=n_dates)
    sum_b = np.bincount(inv, weights=eb, minlength=n_dates)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=n_boot)   # (n_boot, n_dates)
    # each resample draws n_dates dates with replacement; a date's weight is how often it was drawn, so the
    # resampled MAE is a ratio of weighted error sums over weighted row counts (the counts cancel in the gain ratio)
    boot_m = counts @ sum_m
    boot_b = counts @ sum_b
    with np.errstate(divide="ignore", invalid="ignore"):
        gains = 1.0 - boot_m / boot_b
    gains = gains[np.isfinite(gains)]
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(gains, [alpha, 1.0 - alpha])
    mm, mb = float(em.mean()), float(eb.mean())
    return {
        "gain": float(1.0 - mm / mb) if mb > 0 else float("nan"),
        "ci_low": float(lo), "ci_high": float(hi), "ci": float(ci),
        "n_boot": int(n_boot), "n_dates": int(n_dates), "seed": int(seed),
        "mae_model": mm, "mae_base": mb,
    }


def permutation_importance(estimator, X: pd.DataFrame, y, n_repeats: int = 3, seed: int = 42) -> dict[str, dict]:
    """MAE increase when one column is shuffled (fitted `estimator`, evaluation frame X, y). Larger = more important."""
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    base = mae(y, estimator.predict(X))
    out = {}
    for col in X.columns:
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = Xp[col].to_numpy()[rng.permutation(len(Xp))]
            deltas.append(mae(y, estimator.predict(Xp)) - base)
        out[col] = {"mean": float(np.mean(deltas)), "std": float(np.std(deltas))}
    return out


def gate_verdict(mae_model: float, bootstrap: dict, cold_model: float, cold_base: float, shuffled_mae: float,
                 global_median_mae: float, gate: dict) -> dict:
    """Holdout gate of the contract, one boolean per clause (+ the stretch goal)."""
    clauses = {
        "mae_le_required": bool(mae_model <= gate["required_mae"]),
        "bootstrap_ci_low_gt_0": bool(bootstrap["ci_low"] > 0),
        "cold_film_not_worse_than_baseline_e": bool(cold_model <= cold_base),
        "shuffled_target_ge_0.95x_global_median": bool(shuffled_mae >= gate["shuffled_target_min_ratio"] * global_median_mae),
    }
    return {
        "clauses": clauses,
        "values": {
            "mae_model": mae_model, "required_mae": gate["required_mae"], "bootstrap_ci_low": bootstrap["ci_low"],
            "cold_film_mae_model": cold_model, "cold_film_mae_baseline_e": cold_base,
            "shuffled_target_mae": shuffled_mae,
            "shuffled_threshold": gate["shuffled_target_min_ratio"] * global_median_mae,
        },
        "gate_passed": bool(all(clauses.values())),
        "stretch_goal_met": bool(mae_model <= gate["stretch_mae"]), "stretch_mae": gate["stretch_mae"],
    }
