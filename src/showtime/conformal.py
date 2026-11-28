"""Mondrian split conformal prediction intervals on absolute residuals (V3_PROTOCOL.md change 14).

Calibration rows: (prediction, actual, hist_segment). Groups = hist_segment x predicted-level tercile; the tercile edges
are fixed on the calibration predictions (`np.quantile(pred, [1/3, 2/3])`) and reused at prediction time. For a group of
n >= `min_group_rows` calibration rows the half-width is the finite-sample quantile of |y - pred|:

    k = ceil((n + 1) * (1 - alpha)),  q = k-th smallest residual   (= quantile level ceil((n+1)(1-alpha))/n)

(k is capped at n: with fewer than 1/alpha rows the exact rule would give an infinite interval; groups that small are
merged anyway). A group with fewer rows is merged into its hist_segment's quantile (all calibration rows of the segment),
and a segment with fewer rows into the global quantile; an unseen segment also uses the global quantile.
Intervals are pred -/+ q clipped to [0, 100].
"""
from __future__ import annotations

import math

import numpy as np

from showtime.decision_metrics import LEVEL_LABELS, level_labels


def conformal_quantile(residuals, alpha: float) -> float:
    """Finite-sample conformal quantile of absolute residuals: the ceil((n+1)(1-alpha))-th smallest (capped at n)."""
    r = np.sort(np.asarray(residuals, dtype=float))
    n = len(r)
    if n == 0:
        return float("nan")
    k = int(math.ceil(round((n + 1) * (1.0 - alpha), 9)))
    return float(r[min(max(k, 1), n) - 1])


class MondrianConformal:
    def __init__(self, min_group_rows: int = 30, n_level_groups: int = 3):
        self.min_group_rows = int(min_group_rows)
        self.n_level_groups = int(n_level_groups)

    # ------------------------------------------------------------------ fit
    def _groups(self, pred, seg) -> np.ndarray:
        lvl = np.digitize(np.asarray(pred, dtype=float), self.edges_)
        return np.array([f"{s}|{int(l)}" for s, l in zip(np.asarray(seg, dtype=object), lvl)], dtype=object)

    def fit(self, pred, y, hist_segment, alphas=(0.2, 0.1)):
        pred = np.asarray(pred, dtype=float)
        res = np.abs(np.asarray(y, dtype=float) - pred)
        seg = np.asarray(hist_segment, dtype=object)
        self.alphas = [float(a) for a in alphas]
        qs = np.arange(1, self.n_level_groups) / self.n_level_groups
        self.edges_ = np.quantile(pred, qs)
        grp = self._groups(pred, seg)
        self.n_calibration_ = int(len(pred))
        self.table_: dict = {}
        for alpha in self.alphas:
            glob = conformal_quantile(res, alpha)
            seg_q, grp_q, grp_src = {}, {}, {}
            for s in np.unique(seg):
                m = seg == s
                seg_q[s] = conformal_quantile(res[m], alpha) if m.sum() >= self.min_group_rows else glob
            for g in np.unique(grp):
                m = grp == g
                s = g.rsplit("|", 1)[0]
                if m.sum() >= self.min_group_rows:
                    grp_q[g], grp_src[g] = conformal_quantile(res[m], alpha), "group"
                else:
                    grp_q[g] = seg_q[s]
                    grp_src[g] = "segment" if (seg == s).sum() >= self.min_group_rows else "global"
            self.table_[alpha] = {"global": glob, "segment": seg_q, "group": grp_q, "source": grp_src}
        self.group_sizes_ = {g: int((grp == g).sum()) for g in np.unique(grp)}
        return self

    # ------------------------------------------------------------------ predict
    def _check_alpha(self, alpha: float) -> float:
        for a in self.alphas:
            if abs(a - alpha) < 1e-12:
                return a
        raise ValueError(f"alpha {alpha} was not fitted (fitted: {self.alphas})")

    def halfwidth(self, pred, hist_segment, alpha: float) -> np.ndarray:
        t = self.table_[self._check_alpha(alpha)]
        grp = self._groups(pred, hist_segment)
        seg = np.asarray(hist_segment, dtype=object)
        out = np.empty(len(grp))
        for i, (g, s) in enumerate(zip(grp, seg)):
            out[i] = t["group"].get(g, t["segment"].get(s, t["global"]))
        return out

    def interval(self, pred, hist_segment, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) = pred -/+ half-width, clipped to [0, 100]; lo <= pred <= hi whenever pred is in [0, 100]."""
        pred = np.asarray(pred, dtype=float)
        q = self.halfwidth(pred, hist_segment, alpha)
        return np.clip(pred - q, 0.0, 100.0), np.clip(pred + q, 0.0, 100.0)

    def describe(self) -> dict:
        """JSON-friendly summary of the fitted table (edges, group sizes, quantiles and where each came from)."""
        return {"n_calibration": self.n_calibration_, "level_edges": [float(e) for e in self.edges_],
                "min_group_rows": self.min_group_rows, "group_sizes": self.group_sizes_,
                "alphas": {str(a): {"global": t["global"], "segment": t["segment"], "group": t["group"],
                                    "group_source": t["source"]} for a, t in self.table_.items()}}


def coverage_report(conformal: MondrianConformal, pred, y, hist_segment, alpha: float) -> dict:
    """Empirical coverage and mean width at one alpha: overall, by hist_segment, by actual-level bin."""
    pred, y = np.asarray(pred, dtype=float), np.asarray(y, dtype=float)
    seg = np.asarray(hist_segment, dtype=object)
    lo, hi = conformal.interval(pred, seg, alpha)
    cover = (y >= lo) & (y <= hi)
    width = hi - lo

    def block(m):
        return {"n": int(m.sum()), "coverage": float(cover[m].mean()) if m.any() else float("nan"),
                "mean_width": float(width[m].mean()) if m.any() else float("nan")}

    lvl = level_labels(y)
    return {"nominal": float(1.0 - alpha), "overall": block(np.ones(len(y), dtype=bool)),
            "by_hist_segment": {str(s): block(seg == s) for s in np.unique(seg)},
            "by_level_bin": {lab: block(lvl == lab) for lab in LEVEL_LABELS}}
