# V3 report: candidate, not the champion

Branch `improve-v3`. Pre-registered rules: [V3_PROTOCOL.md](V3_PROTOCOL.md). Model card section: [MODEL_CARD.md](MODEL_CARD.md) section 15.

**Status in one paragraph.** v3 is a candidate. It is registered as MLflow version 3 (tag `stage=v3`) with model file
`models/model_v3.joblib`. It is **not** the champion: `@champion` stays on version 1 (the rule-based
`LagBaselineRegressor`). The pre-registered promotion rule passed all four clauses on rolling CV, so its literal verdict is
**promote**. The group deliberately did not promote, for the reasons in section 9. This is a documented deviation from the
pre-registered verdict. The API still serves v1 only: `app/main.py` has no v3 code.

## 1. Goal and the six changes

Starting point (v1 holdout, 22,125 rows): MAE 8.95. Busy shows (actual 60-100%) are under-predicted by about 20 points
(MAE 24.1). Films with no recent history (`cold_film`) have MAE 11.8. Learned models did not beat the rule in CV (8.05 vs 8.00),
so the limit was thought to be the features, not the algorithm (V3_PROTOCOL.md).

| # | Change | What was built | Module |
|---|---|---|---|
| 1 | Richer history features | Group `G1`: second-latest pair value and its age, 14-day pair mean / max / std / row count, pair delta, cinema 28-day p90 and std, cinema hit rate (share of rows >= T_HIT), 7-day cinema max | `features_v3.py` |
| 2 | Film lifecycle features | Group `G2`: film 3-day mean, film 7-day max, 14-day slope of the film's daily mean, breadth trend (distinct cinemas last 7 days minus the 7 days before), first-7-day level | `features_v3.py` |
| 3 | Busy-show handling | LightGBM binary hit classifier (busy = actual >= T_HIT = 46.79, the train-split 85th percentile of `occu_perc`), fixed settings, not tuned; output `hit_prob` | `v3_models.py` (`HitClassifier`, `V3Model`) |
| 4 | Cold-start prior | Shrinkage prior `hier_prior` (cinema 56d -> film 14d -> pair 14d) and "how new films do at this cinema" features (`cin_newfilm_occ_56d`, `cin_newfilm_n_56d`) | `features_v3.py` (`G4`), `v3_models.py` (anchor) |
| 13 | Decision metrics | busy AUC, precision and recall at the top 10% of each date, empty-hall recall at the bottom 20%, Spearman overall and within cinema, calibration by decile, bias by actual-level bin | `decision_metrics.py` |
| 14 | Prediction intervals | Split conformal, Mondrian groups = `hist_segment` x predicted-level tercile, nominal 80% and 90% | `conformal.py` |

Pipeline: `make_features_v3.py` (DVC stage `features_v3`) builds `data/processed/features_v3.parquet`; `train_v3.py`
(DVC stage `train_v3`) runs CV, Optuna, the hit classifier, the decision metrics, the gate and the one-time holdout scoring.
Point-in-time rule: for a row dated D only history dated <= D-7 is used. The G0 columns recomputed by `build_features_v3`
differ from the stored ones by 0.0 (`reports/features_v3_report.json`, `g0_max_abs_diff_vs_stored`).

**Deviation from the protocol text, stated plainly.** V3_PROTOCOL.md change 2 lists a "popularity rank" feature. The built
`G2` group does **not** contain a popularity-rank feature (its columns are the five listed above). No rank feature was added.

## 2. Honesty rules (how this was kept honest)

- The holdout (2018-10-01 to 2018-11-04) was already scored for v1 and v2 before v3 existed. It is **not** a fresh test.
  Every v3 holdout number in this report is labelled a **second look**.
- Every v3 decision (features, hyper-parameters, anchor, promotion gate) uses only rolling-origin CV on train plus September 2018.
- The gate verdict was computed and saved to `reports/v3_gate.json` before the final split was scored.
- `score_holdout_once` (in `train_v3.py`) writes the marker `reports/v3_holdout_scored.json` exclusively before it reads the
  holdout rows, and refuses to run a second time. The marker file is present, so the holdout has been scored once.
- Nothing was re-tuned, re-selected or re-run after the holdout numbers were read.
- Leak probe (stop rule: HistGB l1 scoring MAE < 5 on September): the probe result is not stored in any file read for this
  report, so this report makes no claim about it. The v3 CV MAEs above are all above 5.

## 3. Rolling-origin CV: 4 folds, every candidate

Four expanding folds validate on June, July, August and September 2018. Training rows are dated <= valid_start - 7 days (the
embargo). Fold training sizes: 44,639 (June), 62,154 (July), 82,027 (August), 101,494 (September). Validation sizes: 17,198,
19,647, 19,716 and 14,660. Pooled out-of-fold rows: 120,116 (`reports/v3_cv.json`, `rows`).

MAE in percentage points. `busy 60-100` is the MAE of rows whose actual level is 60-100.

| Candidate | Mean CV MAE | Jun | Jul | Aug | Sep | cold_film | warm_film_cold_pair | warm_pair | busy 60-100 |
|---|---|---|---|---|---|---|---|---|---|
| rule_v1 (v1 champion, reference) | 7.9225 | 7.8283 | 7.8845 | 8.2754 | 7.7016 | 9.7237 | 7.8837 | 7.7510 | 20.8371 |
| control (G0, chain anchor, v2 settings) | 7.7994 | 8.4930 | 7.7407 | 7.9100 | 7.0537 | 9.2480 | 7.5200 | 7.7153 | 22.9452 |
| **v3_all (G0+G1+G2+G4, hier anchor): v3 point model** | **7.2304** | 7.1656 | 8.3214 | 7.4180 | 6.0164 | 9.4270 | 6.5627 | 7.1952 | 28.8729 |
| v3_no_G1 (ablation) | 7.3258 | 7.2064 | 8.5145 | 7.5113 | 6.0712 | 9.2787 | 6.5209 | 7.3445 | 29.0160 |
| v3_no_G2 (ablation) | 7.2633 | 7.1314 | 8.4266 | 7.4321 | 6.0631 | 9.4959 | 6.4158 | 7.2528 | 29.0999 |
| v3_no_G4 (ablation, chain anchor) | 7.7939 | 8.6731 | 8.1207 | 7.8955 | 6.4865 | 8.9430 | 7.9162 | 7.7247 | 24.1632 |

Reading the table:

- **The v3 point model beats v1 on the mean (7.2304 vs 7.9225) and in three of four folds.** The July fold is the exception:
  v3_all is 8.3214 against 7.8845 for v1 and 7.7407 for control. v3 beats control in June, August and September.
- The gain is concentrated in warm segments. Warm pairs go from 7.75 to 7.20 and warm film / cold pair from 7.88 to 6.56.
- **Busy shows get worse.** The 60-100 bin goes from 20.84 (v1) to 28.87 (v3_all). This is visible in CV already, before the holdout.
- `cold_film` improves on v1 in CV (9.43 vs 9.72), but the best `cold_film` CV value in the table is the one without G4 (8.94).

### Ablation verdict (leave one group out, tuned settings kept)

`delta_mae` = CV MAE without the group minus CV MAE of v3_all. Positive means the group helped (`reports/v3_cv.json`, `ablation`).

| Group | CV MAE without it | Delta | Verdict |
|---|---|---|---|
| G1 (richer history) | 7.3258 | +0.0955 | helped |
| G2 (film lifecycle) | 7.2633 | +0.0329 | helped, marginal |
| G4 (cold-start prior, hier anchor) | 7.7939 | +0.5636 | helped most |

**Caveat on G4.** The `v3_no_G4` ablation also reverts the anchor from the hierarchical prior to the chain (G4 contains
`hier_prior`, which the anchor uses). So the 0.5636 mixes the group and the anchor change. Without G4 and with the chain
anchor, the result (7.7939) is close to the control (7.7994). The data shows that G4 and the hier anchor together are what
help; it does not separate G4 from the anchor.

## 4. Chosen settings and the hierarchical anchor

- **Search:** Optuna TPE, 20 trials, seed 42, objective = mean 4-fold CV MAE, anchor searched together with the
  hyper-parameters (`reports/v3_optuna_trials.json`). The best trial was **trial 17**, anchor `hier`, CV MAE 7.2304.
- **Chosen LightGBM (residual, l1 objective, bagging_freq 1):** 345 trees, learning rate 0.01102, 67 leaves,
  min_child_samples 30, feature_fraction 0.5137, bagging_fraction 0.7453, lambda_l2 1.7204.
- **Control settings:** the v2 tuned settings, 232 trees, learning rate 0.01115, 15 leaves (`reports/model_selection.json`).
- **Hit classifier (fixed, no tuning):** 400 trees, learning rate 0.03, 31 leaves, min_child_samples 50, feature_fraction 0.8,
  bagging_fraction 0.8 (`params.yaml`, `v3_train.hit`).

**The hierarchical anchor in plain words.** The base model does not learn the occupancy level from zero. It learns the
residual `y - anchor`. The `hier` anchor is a chain of shrinkage estimates. A cinema's 56-day level is the starting point.
The film's 14-day level is pulled towards that cinema level, with weight `K_FILM` = 20 pseudo-rows. The film-at-cinema pair's
14-day level is then pulled towards that film level, with weight `K_PAIR` = 3 pseudo-rows. A group with no rows takes the
level of the group above it. The global prior `GLOBAL_PRIOR` = 21.165 (the train mean of `occu_perc`) is the last resort.
If the prior is NaN, the anchor falls back to the chain (`pair_last`, then `cin_day_last`, then `cin_occ_28d`, then the global
median). The formula is in `features_v3.py` `_hier_prior`. Constants are in `params.yaml` under `v3:`.

## 5. The four gate clauses (rolling CV only)

Source: `reports/v3_gate.json`. Clause (a) uses the mean of the 4 fold MAEs. Clauses (b) to (d) use the pooled out-of-fold rows.

| Clause (V3_PROTOCOL.md) | Required | Observed | Result |
|---|---|---|---|
| (a) CV mean MAE v3 <= (1 - 0.03) x CV mean MAE v1 | <= 7.6848 (0.97 x 7.9225) | 7.2304 | pass |
| (b) lower bound of the date-block bootstrap 95% CI of the gain > 0 | > 0 | +0.0413 (relative gain 0.0785, i.e. 7.9% lower MAE; CI of the relative gain [0.0413, 0.1136]; 118 dates, 2,000 resamples, seed 42) | pass |
| (c) busy recall@top10% not worse than v1 | v1 0.4563 | v3 (hit_prob) 0.4715 | pass |
| (d) cold_film CV MAE not worse than v1 | <= 9.7237 | 9.4270 | pass |

All four pass, so the literal verdict is `champion_verdict: promote` (candidate `v3_all`, anchor `hier`). See section 9.

## 6. Decision metrics on pooled CV (change 13)

Pooled out-of-fold rows (n = 71,221, 6,763 busy rows, 27,657 empty rows, 118 dates). Ranking metrics are computed per date
and pooled. `v1 rule` = the v1 rule; `v3 point` = the v3_all point model; `v3 hit_prob` = the hit classifier's probability.
Source: `reports/v3_decision_metrics.json`, `scores`, and `reports/v3_cv.json`, `hit_classifier_cv`.

| Metric | v1 rule | v3 point | v3 hit_prob |
|---|---|---|---|
| MAE (point models only) | 7.9415 | 7.3178 | - |
| Busy AUC | 0.9241 | 0.9293 | 0.9298 |
| Busy precision @ top 10% | 0.4302 | 0.4488 | 0.4446 |
| Busy recall @ top 10% | 0.4563 | 0.4760 | 0.4715 |
| Empty recall @ bottom 20% | 0.4157 | 0.4284 | 0.4051 |
| Empty precision @ bottom 20% | 0.8046 | 0.8292 | 0.7840 |
| Spearman, overall | 0.7599 | 0.7802 | 0.7299 |
| Spearman, mean within cinema (226 cinemas) | 0.5143 | 0.5293 | 0.4210 |

**Plain reading.** In the top 10% of each day by score, about 47% of the busy shows are caught by the hit probability, and
about 44% of the rows selected in that top 10% are busy (precision). The v1 rule catches about 46% of them. The gain is small.
For the point model, the busy AUC is 0.929 against 0.924 for v1. The hit classifier's AUC is about the same (0.930), so the
classifier has a good ranking, but its within-cinema Spearman is lower than v1's (0.421 vs 0.514).

Hit classifier by fold (`hit_classifier_cv.per_fold`): AUC 0.915 (June), 0.935 (July), 0.944 (August), 0.945 (September).
Precision at top 10% per fold: 0.305, 0.540, 0.578, 0.301. These swing because the busy share differs by month
(957, 2,501, 2,509 and 796 busy rows per fold).

**Bias by actual-level bin (pooled CV, mean of prediction minus actual; MAE in brackets).**

| Actual bin | v1 rule | v3 point |
|---|---|---|
| 0-10 | +2.95 (4.28) | +2.12 (3.34) |
| 10-30 | +1.74 (9.80) | -1.66 (7.62) |
| 30-60 | -4.66 (15.42) | -11.94 (15.55) |
| 60-100 | -16.10 (20.84) | -28.37 (28.87) |

The v3 point model is an l1 (median) model. It under-predicts the busy tail badly (bias -28.4 in the 60-100 bin). That is the
main weakness, and it is why the hit classifier was added. The hit classifier's probability is not a point forecast, so it is not in this bias table.

## 7. Holdout second look (22,125 rows, scored once)

Every number below is a **second look**, scored once after all v3 decisions were fixed. The holdout was already scored for v1
and v2. `reports/v3_holdout.json`. Gate verdict saved before scoring: `promote`.

**Overall.** v1 8.9478, v3 8.6908. The gain is a **relative** gain, (8.9478 - 8.6908) / 8.9478 = **0.0287** (2.9% lower MAE,
which is 0.2570 MAE points). Date-block bootstrap 95% CI of that relative gain on 35 dates: **[-0.0111, 0.0715]** (about -1.1% to +7.2%).
The interval includes zero.

**By `hist_segment` (MAE, n).**

| Segment | v1 | v3 | n |
|---|---|---|---|
| cold_film | 11.7579 | 12.9440 | 2,131 |
| warm_film_cold_pair | 8.9123 | 8.4328 | 3,020 |
| warm_pair | 8.6014 | 8.2027 | 16,974 |

**By `cinema_size_band` (MAE, n).** large 4.6979 (v1) vs 4.6896 (v3), n 4,404; medium 8.6956 vs 8.2480, n 6,549; small 10.8344
vs 10.6110, n 10,749; unknown 9.1620 vs 8.4079, n 423.

**By `film_unseen_in_train` (MAE, n).** False: 10.9716 vs 10.6912 (n 4,048). True: 8.4947 vs 8.2429 (n 18,077).

**By actual-level bin (MAE, n; bias in brackets).**

| Actual bin | v1 | v3 | n |
|---|---|---|---|
| 0-10 | 3.9633 (+2.39) | 3.3192 (+1.90) | 11,018 |
| 10-30 | 9.5656 (+0.67) | 8.2214 (-1.43) | 5,974 |
| 30-60 | 16.2723 (-5.53) | 15.8832 (-10.71) | 3,393 |
| 60-100 | 24.1075 (-19.63) | 30.2914 (-29.50) | 1,740 |

**Decision metrics on the holdout (second look).**

| Metric | v1 rule | v3 point | v3 hit_prob |
|---|---|---|---|
| Busy AUC | 0.9075 | 0.9107 | 0.9310 |
| Busy precision @ top 10% | 0.5251 | 0.5363 | 0.5399 |
| Busy recall @ top 10% | 0.4008 | 0.4093 | 0.4120 |
| Empty recall @ bottom 20% | 0.4610 | 0.4770 | 0.4604 |
| Spearman, overall | 0.7752 | 0.7913 | 0.7804 |
| Spearman, within cinema | 0.5642 | 0.5772 | 0.5174 |

**Conformal intervals (holdout second look).** Calibration set: September 2018 predictions of the model fitted on train
(n = 14,660). Coverage is the share of holdout rows whose actual value falls inside the interval. Nominal is 80% or 90%.

| Slice | 80%: coverage (mean width) | 90%: coverage (mean width) |
|---|---|---|
| Overall (n 22,125) | **0.7407** (20.37) | **0.8481** (27.91) |
| cold_film (2,131) | 0.6678 (25.66) | 0.8156 (34.02) |
| warm_film_cold_pair (3,020) | 0.6974 (15.71) | 0.8036 (21.24) |
| warm_pair (16,974) | 0.7576 (20.54) | 0.8601 (28.33) |
| actual 0-10 (11,018) | 0.8561 (11.23) | 0.9391 (14.97) |
| actual 10-30 (5,974) | 0.7057 (25.88) | 0.8139 (35.04) |
| actual 30-60 (3,393) | 0.6369 (32.82) | 0.7961 (46.23) |
| actual 60-100 (1,740) | **0.3328** (35.12) | **0.4908** (49.67) |

**Under-coverage, stated plainly.** The intervals under-cover on the holdout. At the nominal 80% level the overall coverage is
74.1%. At the nominal 90% level it is 84.8%. The busy bin is much worse: 33% at 80% and 49% at 90%. The under-coverage follows
the point model's bias. Intervals are centred on predictions that are 29.5 points too low in the 60-100 bin. The calibration
set (one month) is not the holdout period, so the Mondrian groups do not transfer to later months.

**WORSE THAN v1 on the holdout (list, all from the tables above).**

1. `cold_film` MAE: 12.94 (v3) vs 11.76 (v1), +1.19.
2. Actual 60-100 bin MAE: 30.29 vs 24.11, +6.18. Bias -29.50 vs -19.63.
3. Hit probability, mean within-cinema Spearman: 0.517 vs 0.564 (v1). Hit probability, empty recall @ bottom 20%: 0.4604 vs 0.4610, a tie.
4. Overall relative gain: 0.0287 (2.9%, 0.26 MAE points), with a CI that includes zero (not better in a statistically clear sense).
5. Conformal coverage is below nominal in every slice except actual 0-10 (0.856 at 80%, 0.939 at 90%, both above nominal).

Holdout points where v3 is better (for balance): overall MAE, warm segments, the 0-10, 10-30 and 30-60 bins, medium and unknown
cinemas, and the point model's Spearman overall and within cinema.

## 8. Limitations of v3

- The gain over v1 is small on the second look and its interval includes zero (section 7).
- Busy shows are under-predicted by the point model (bias -28.4 in CV and -29.5 on the holdout). The hit classifier is not
  a point forecast, so the busy problem is not solved in the point output.
- `cold_film` is worse on the holdout (12.94 vs 11.76), even though CV says it is better.
- Intervals under-cover on the holdout (section 7). They were calibrated on one month (September).
- One year of data, and only one holdout month of new evaluation (the holdout was already read once).
- The API does not serve v3. The protocol's API fields (`interval_80`, `interval_90`, `hit_probability`, `model_version`) are
  not in `app/main.py`.

## 9. Decision and deviation from the pre-registered verdict

- **Pre-registered verdict (V3_PROTOCOL.md, `reports/v3_gate.json`): promote.** All four clauses passed on rolling CV.
- **Decision taken: NOT promoted.** `@champion` stays on version 1. v3 is registered as MLflow version 3 (tag `stage=v3`).
  **This deliberately deviates from the pre-registered 'promote' verdict.**
- Reasons:
  - (a) The holdout second look is much weaker than CV. Overall relative gain 0.0287 (2.9%) with a bootstrap CI of [-0.0111, 0.0715].
  - (b) Busy shows (actual 60-100%) are worse under v3's point model: 30.29 vs 24.11 on the holdout (and 28.87 vs 20.84 in CV).
  - (c) `cold_film` is worse on the holdout: 12.94 vs 11.76.
  - (d) The conformal intervals under-cover on the holdout (74.1% at the nominal 80%, 84.8% at the nominal 90%).
  - (e) The graded course decision logic (v1 vs v2, decision `keep`, champion = version 1) must stay consistent.
- The holdout number does not enter the pre-registered rule. The group chose not to promote on the second look anyway, and
  says so here, rather than changing the rule after seeing it.

## 10. What would be needed to promote

From the protocol's outcome note (`V3_PROTOCOL.md`, appended after Q2) and the tables above:

1. Fix the busy-show under-prediction. The point model's 60-100 bias is -28 to -30 points. Either a different objective for the
   tail or a route that uses the hit classifier in the point output.
2. Recalibrate the intervals on more months (September alone gave 14,660 calibration rows and under-covers on the holdout).
3. Evaluate on a fresh period that has not been read, with a new pre-registered protocol. The current holdout cannot give a
   fresh verdict for v3, because it was already read for v1 and v2.
4. Re-check the `cold_film` regression (holdout 12.94 vs 11.76).
5. Only then: serve v3 through the API (its fields are not wired yet) and move `@champion` with a new decision record.

## 11. How to reproduce

Requires Python 3.12 and the v1 data pipeline (`clean`, then `features`). Run from the repo root.

```bash
export PYTHONPATH=src
python -m showtime.make_features_v3    # DVC stage features_v3: writes data/processed/features_v3.parquet and reports/features_v3_report.json
python -m showtime.train_v3            # DVC stage train_v3: CV, Optuna, hit classifier, decision metrics, gate, holdout (once)
```

- `train_v3` accepts `--reset-v3` (deletes the v3 MLflow runs and the version tagged `stage=v3`; v1, v2 and the champion are not touched).
- **The holdout is scored at most once.** `score_holdout_once` refuses to run when `reports/v3_holdout_scored.json` exists, with no
  override. On this checkout that marker exists, so `python -m showtime.train_v3` returns `already_scored` and changes nothing.
- To inspect, read `reports/v3_cv.json`, `reports/v3_gate.json`, `reports/v3_decision_metrics.json`,
  `reports/v3_holdout.json` and `reports/v3_optuna_trials.json`.
