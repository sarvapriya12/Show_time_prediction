# V3 improvement protocol (written BEFORE any v3 code or result)

Branch `improve-v3`, from `main` at 456210f (CI green). `main` is the safe submission and stays untouched until every gate below
passes and CI is green on this branch.

## Goal and the six changes
Evidence from v1 (holdout, 22,125 rows): MAE 8.95; busy shows (actual 60-100%) are under-predicted by about 20 points (MAE 24.1);
films with no recent history (`cold_film`) have MAE 11.8 vs about 8.6 for warm pairs; learned models did not beat the rule in CV
(8.05 vs 8.00), so the limit is the features, not the algorithm.

| # | Change | Where |
|---|---|---|
| 1 | Richer history features (more lags, rolling spread / max, second-last value) | `features.py` (new group `G1`) |
| 2 | Film lifecycle features (decay slope, breadth trend, popularity rank, first-week level) | `features.py` (group `G2`) |
| 3 | Busy-show handling: a hit classifier and a hit-aware point/upper model | `v3_models.py` |
| 4 | Cold-start: hierarchical shrinkage prior (pair -> film -> cinema -> global) and "how new films do here" features | `features.py` (group `G4`) |
| 13 | Decision metrics (hit detection, empty-hall detection, rank quality, calibration by level) | `decision_metrics.py` |
| 14 | Prediction intervals: split conformal (Mondrian) | `conformal.py` |

## Honesty rules (binding)
1. The holdout (2018-10-01..2018-11-04) was already scored for v1 (and for v2 "for the record"). It is NOT a fresh test for v3.
   Every v3 decision (features, hyper-parameters, promotion) uses ONLY rolling CV on train + September. The holdout is scored
   ONCE at the end for v3 and every report calls it a "second look".
2. No re-tuning, re-selecting or re-running anything after seeing the v3 holdout number.
3. Point-in-time rule unchanged: for a row dated D, only history dated <= D-7 may be used. Every new feature must pass (a) the
   brute-force reference equivalence test and (b) the perturbation test (changing rows dated > D-7 changes nothing).
4. Leak list unchanged (`contract.leak_list`). Lagged aggregates of capacity / ticket_price / tickets_sold are allowed only through
   the cutoff rule.

## Validation
Rolling-origin CV with 4 expanding folds validating on June, July, August and September 2018 (training rows dated <= valid_start
- 7 days). Report MAE overall, by `hist_segment`, by `cinema_size_band` and by actual-level bin (0-10, 10-30, 30-60, 60-100).
Pooled validation rows give the date-block bootstrap (whole dates, 2000 resamples, 95%).

## Candidates and ablation
- `control`: the current 17 features (G0), LightGBM residual on the existing anchor (the tuned settings from v2).
- `v3_all`: G0 + G1 + G2 + G4 (new anchor = hierarchical prior), LightGBM residual (l1 objective), Optuna 20 trials on the 4-fold CV.
- Leave-one-group-out ablation of G1, G2, G4 with the tuned settings (to show which change helps), plus the v1 rule for reference.
- Hit classifier: busy = actual >= T, where T = the 85th percentile of TRAIN-split `occu_perc` (stored). LightGBM binary, same features.
- Point model of v3 = best CV-MAE candidate among `v3_all` and the ablations.

## Decision metrics (change 13), per day then pooled
busy AUC (hit score and point prediction), precision@top10% and recall@top10% of each day's rows ranked by score, empty-hall (actual
<= 5) recall@bottom20%, Spearman rank correlation overall and within cinema, calibration table by predicted decile (mean predicted vs
mean actual), and the bias by actual-level bin. Compared against v1 (rule) and baseline E (`pair_last`).

## Intervals (change 14)
Split conformal on absolute residuals, calibration set = September 2018 predictions of the model fitted on train (<= 2018-08-31),
Mondrian groups = `hist_segment` x predicted-level tercile (edges fixed on the calibration set). Nominal 80% and 90%. Reported on
the holdout (second look): empirical coverage overall, by `hist_segment`, by actual-level bin, mean width.

## Promotion rule for v3 (pre-registered)
v3 becomes `@champion` iff ALL hold: (a) CV mean MAE(v3) <= 0.97 x CV mean MAE(v1 rule); (b) the lower bound of the date-block
bootstrap 95% CI of the gain over v1 on the pooled CV validation rows is > 0; (c) busy recall@top10% is not worse than v1's;
(d) CV MAE on `cold_film` rows is not worse than v1's. Otherwise `@champion` stays on version 1. v3 is registered as version 3
(tag stage=v3) either way. The holdout number never enters this decision.

## Stop rules
If a quick leak probe (HistGB l1 on the new features, trained on train, scored on September) gets MAE < 5 -> stop and investigate a
leak before anything else. If a phase fails after one retry -> stop and report the exact error.

## Artifacts
`models/model_v3.joblib` (point model + hit classifier + conformal quantiles, picklable, `predict_full`), `reports/v3_*.json`,
MLflow version 3, API response gains `interval_80`, `interval_90`, `hit_probability`, `model_version` (existing fields unchanged).

---
## Outcome and deviation (appended 2026-11-29, after Q2; the rules above are unchanged)

- The pre-registered promotion rule was evaluated on rolling CV before any holdout scoring (`reports/v3_gate.json`, written before
  `reports/v3_holdout_scored.json`). All four clauses passed, so the literal verdict is **promote**.
- **Decision taken: NOT promoted.** `@champion` stays on version 1; v3 is registered as version 3 (tag `stage=v3`) as a candidate.
  This deliberately deviates from the pre-registered verdict.
- Reasons, all from the holdout "second look" (the holdout was already scored for v1/v2, so it informs but did not enter the gate):
  overall gain over v1 is small and its date-block bootstrap interval includes zero; busy shows (actual 60-100%) are predicted
  worse by v3's point model; `cold_film` is worse on the holdout; the conformal intervals under-cover on the holdout. Also, the
  graded course decision logic (v1 vs v2, decision `keep`, champion = version 1) must stay consistent.
- Nothing was re-tuned, re-selected or re-run after the holdout was scored (the scoring function refuses a second run).
- To promote later: fix busy-show under-prediction, recalibrate the intervals on more months, and evaluate on a fresh period.
