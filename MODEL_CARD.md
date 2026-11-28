# Model card: cinema occupancy forecast (mp307-occupancy-model)

Group G115, problem MP307, SCSE3040 MLOps mini project, batch 41. Data approval:
`[TO BE FILLED BY THE GROUP: faculty approval reference/date]`.
Data summary: [DATA_CARD.md](DATA_CARD.md). Run instructions: [README.md](README.md).

## 1. Intended use and non-use

**Intended use.** A 7-day-ahead forecast of occupancy (percent of offered seats sold) for one film in one
cinema on one day, given the planned number of showings that day. It is meant as a planning aid for
single-screen owners on the **same kind of data** as the 2018 OpenML Cinema-Tickets set.

**Not for:**
- commercial use (the data licence is CC BY-NC-SA 4.0, non-commercial only);
- pricing or staffing decisions without a human check (the champion is a persistence rule, see section 7);
- dates far outside the training year (the API accepts only 2018-03-01 up to snapshot_asof + 28 days);
- films or cinemas with no history: the model answers, but these are cold-start predictions and are much worse;
- identifying real venues or films (codes are anonymised; do not try to re-identify them).

## 2. Data summary

OpenML 43388 Cinema-Tickets, 142,524 raw rows, cleaned to 142,241 rows (2018-02-21 to 2018-11-04).
One row = film x cinema x day. Splits by date (contract, split A):

| Split | Dates | Rows (cleaned) |
|---|---|---|
| train | up to 2018-08-31 | 105,456 |
| later | 2018-09-01 to 2018-09-30 | 14,660 |
| holdout | 2018-10-01 to 2018-11-04 | 22,125 |

Details, cleaning steps and the seven data problems: [DATA_CARD.md](DATA_CARD.md) and README.md.

## 3. Target and metric

- Target: `occu_perc` clipped to [0, 100] (164 rows above 100 were clipped; `target_clipped` flag kept).
- Metric: MAE in percentage points. Every MAE in the reports is named `mae_*`.
- Horizon: for a row dated D, features use only rows dated <= c = D - 7 days.

## 4. Features (17 model inputs)

All features come from one function, `showtime.features.build_features`, used in training and by the API.
`FEATURE_COLUMNS` in `src/showtime/features.py` is exactly this list. Cold-start values are NaN, plus flags.

| Group | Feature | Definition (history rows dated <= c) |
|---|---|---|
| Calendar | `dow` | Day of week of D (Monday = 0) |
| Request | `planned_shows` | Number of showings planned for D (the request field) |
| Film | `film_age_days` | D minus the first date the film appears; NaN if unseen |
| Film | `film_is_new` | 1 if the film has no history at c |
| Film | `film_breadth_7d` | Distinct cinemas showing the film in (c-6, c]; 0 if unseen |
| Film | `film_occ_7d` | Mean occupancy of the film over all cinemas in (c-6, c] |
| Film | `film_trend` | `film_occ_7d` minus the mean of the previous 7 days |
| Film x cinema | `pair_last` | Occupancy of this film in this cinema on its latest day <= c |
| Film x cinema | `pair_last_age` | Days from c back to that latest day |
| Film x cinema | `pair_mean_7d` | Mean occupancy of the pair in (c-6, c] |
| Film x cinema | `pair_ndays_7d` | Number of days the pair has rows in (c-6, c] |
| Cinema | `cin_day_last` | Cinema's mean occupancy on its latest day <= c |
| Cinema | `cin_occ_28d` | Cinema's mean occupancy in (c-28, c] |
| Cinema | `cin_dow_56d` | Cinema's mean occupancy on the same weekday in the last 56 days |
| Cinema | `cin_seats_per_show` | Mode of round(capacity / show_time) over rows with occupancy >= 5, as of c |
| Cinema | `cin_price_med_28d` | Median `ticket_price` in the cinema over (c-28, c] (lagged aggregate only) |
| Cinema | `cin_nfilms_7d` | Distinct films in the cinema in (c-6, c] |

**Cutoff rule.** Every aggregate is built from one as-of table with `merge_asof` at c = D - 7.
A required test perturbs rows dated after c and checks that features do not change.

**Leak rule.** `tickets_sold`, `tickets_out`, `ticket_use`, `total_sales`, `capacity`, `ticket_price`,
`month`, `quarter`, `day`, raw `film_code` and raw `cinema_code` never enter X. `assert_no_leak` enforces this.
`capacity` and `ticket_price` appear only inside the lagged aggregates above.

**Deliberately absent.** No month or week features, no raw id categoricals, no holiday calendar.

## 5. Models compared and selection

Candidates were compared by **rolling-origin CV on train only**: 3 expanding folds validating on June,
July and August 2018, with a 7-day label embargo. LightGBM was tuned with Optuna (40 trials, seed 42).
Source: `reports/evaluation.json` (`cv_table`) and `reports/model_selection.json`.

| Candidate | CV mean MAE |
|---|---|
| baseline_e (pair_last -> cin_day_last -> cinema median) | 7.9961 |
| **lag_baseline (LagBaselineRegressor = baseline E): selected v1** | **7.9961** |
| lightgbm_resid (LightGBM l1 on residual to baseline E) | 8.0479 |
| lightgbm_resid_noplanned | 8.1217 |
| lightgbm_noplanned | 8.2063 |
| lightgbm (direct) | 8.2511 |
| baseline_pair_last_cinema_median | 8.6815 |
| hist_gb (HistGradientBoosting, absolute error) | 8.9124 |
| hist_gb_noplanned | 8.9219 |
| ridge (alpha 100, with planned_shows) | 9.1138 |
| ridge (alpha 100, without planned_shows) | 9.1135 |
| baseline_cinema_median | 13.1042 |
| baseline_film_median | 14.4223 |
| baseline_global_median | 14.6726 |

(Ridge alpha 1 and 10 were also run, at 9.1217 to 9.1226; see `reports/model_selection.json`.)

**Selection rule** (`model_selection.json`): lowest mean rolling-CV MAE on train, among estimator candidates.
The holdout is scored once, after selection. Labels used for selection: train split only.

**Why v1 is `LagBaselineRegressor`.** It ties baseline E in CV (7.9961 vs 7.9961). The best learned
model, LightGBM on the residual to baseline E, was 0.0518 worse in CV (8.0479 vs 7.9961). The lowest CV
score therefore goes to the rule, and the learned models did not beat it. The model is registered as
MLflow version 1, alias `champion`.

Permutation importance on the last CV fold (2018-08) shows the rule depends mainly on `pair_last`
(increase in MAE 11.95 when shuffled) and `cin_day_last` (1.82), with `cin_occ_28d` small (0.019).

## 6. Holdout results (2018-10-01 to 2018-11-04, n = 22,125, scored once)

Overall MAE, `reports/evaluation.json` (`holdout`):

| Model | Overall MAE |
|---|---|
| **v1 champion (LagBaselineRegressor = baseline E)** | **8.9478** |
| baseline E (same rule) | 8.9478 |
| pair_last -> cinema median | 9.4539 |
| per-cinema median | 12.5577 |
| per-film median | 15.2503 |
| global median | 15.3982 |

v2 (LightGBM residual, trained on train plus 70% of later) scored 8.7672 on the holdout. The monitor
recorded this "for the record only". The decision and the settings were fixed before the holdout was read
(`monitoring.json`, `holdout_mae.note`). It does not change the decision in section 9.

By `hist_segment` (v1 = baseline E on the holdout; n in brackets):

| Segment | v1 MAE | per-cinema median MAE | global median MAE |
|---|---|---|---|
| cold_film (no film rows <= c) | 11.7579 (2,131) | 15.3830 | 17.7832 |
| warm_film_cold_pair | 8.9123 (3,020) | 10.0616 | 12.2249 |
| warm_pair | 8.6014 (16,974) | 12.6471 | 15.6634 |

By `cinema_size_band` (small / medium / large tertiles of seats-per-show estimate; v1 holdout):

| Band | v1 MAE | n |
|---|---|---|
| small | 10.8344 | 10,749 |
| medium | 8.6956 | 6,549 |
| large | 4.6979 | 4,404 |
| unknown (unseen cinema) | 9.1620 | 423 |

By `film_unseen_in_train` (v1 holdout):

| Film unseen in train | v1 MAE | n |
|---|---|---|
| False | 10.9716 | 4,048 |
| True | 8.4947 | 18,077 |

Note: 81.7% of holdout rows are for films absent from the train labels (`film_unseen_in_train`), but
only 9.6% of holdout rows have no film history at the cutoff (`hist_segment` cold_film). The two measures differ;
see section 10.

## 7. Bootstrap results

Date-block bootstrap (resamples whole dates, 2,000 draws, 95% CI, seed 42), `evaluation.json` `bootstrap`:

| Comparison | Gain (MAE reduction) | 95% CI | Dates |
|---|---|---|---|
| v1 vs baseline E | 0.0 | [0.0, 0.0] | 35 |
| v1 vs per-cinema median | 0.2875 | [0.2193, 0.3465] | 35 |

Gain 0 against baseline E is by construction: v1 is baseline E.

## 8. The improvement gate: NOT PASSED

Gate: holdout MAE <= 8.50 (at least 5% below 8.944), bootstrap CI of the gain > 0, not worse than baseline E on
`cold_film`, and the shuffled-target clause. Stretch goal 8.05. Source: `evaluation.json` `gate`.

| Clause | Required | Observed | Result |
|---|---|---|---|
| mae_le_required | holdout MAE <= 8.50 | 8.9478 | **False** |
| bootstrap_ci_low_gt_0 | lower bound of CI of the gain > 0 | 0.0 (gain is 0, the model is baseline E) | **False** |
| cold_film_not_worse_than_baseline_e | cold_film MAE <= baseline E cold_film | 11.7579 vs 11.7579 | True |
| shuffled_target_ge_0.95x_global_median | shuffled-target MAE >= 14.6283 (0.95 x 15.3982) | 8.9478 | **False** |

`gate_passed: false`. `stretch_goal_met: false` (8.05 not reached).

**Plain statement.** The gate was not passed. The v1 champion does not reach 8.50, and its gain over
baseline E is zero by construction. The project reports the failure; it does not relax the threshold.

**Caveat on the shuffled-target clause.** The shuffled-target control was run on `lag_baseline`. A rule
that does not learn from the target gives the same MAE with shuffled labels (8.9478), so this clause
cannot be satisfied by the rule. The direct LightGBM diagnostic gave a shuffled-target holdout MAE of 15.448,
which would have passed this clause (threshold 14.628). The clause is therefore a check on learned models,
not on the champion. It is recorded as not met.

## 9. Monitoring

Source: `reports/monitoring.json`, `reports/findings.yaml`. Drift compares the train split with the later
split (September). PSI uses 10 bins with edges from train quantiles. Rule of thumb in the report:
below 0.1 stable, 0.1 to 0.25 moderate shift, above 0.25 major shift.

**PSI table (train vs later):**

| Feature | PSI | Band |
|---|---|---|
| film_breadth_7d | 1.4075 | major (most drifted) |
| film_occ_7d | 1.3330 | major |
| film_trend | 0.4763 | major |
| cin_day_last | 0.2896 | major |
| occu_perc (target) | 0.2693 | major |
| film_age_days | 0.2393 | moderate |
| pair_last | 0.2323 | moderate |
| pair_mean_7d | 0.2303 | moderate |
| cin_price_med_28d | 0.1241 | moderate |
| cin_occ_28d | 0.1095 | moderate |
| cin_dow_56d | 0.0672 | stable |
| cin_nfilms_7d | 0.0502 | stable |
| pair_ndays_7d | 0.0382 | stable |
| cin_seats_per_show | 0.0259 | stable |
| dow | 0.0275 | stable |
| planned_shows | 0.0057 | stable |
| pair_last_age | 0.0 | stable |

`film_is_new` is a flag and was skipped. Most drifted feature: `film_breadth_7d`. The report does not
analyse its cause.

**Missing-rate change (later minus train):** largest rises are `pair_mean_7d` +0.0899 (0.2047 to 0.2947),
`pair_last` and `pair_last_age` +0.0451 (0.1991 to 0.2441), `film_occ_7d` +0.0437, `film_age_days` +0.0391.
`film_trend` fell by 0.0267.

**MAE by cinema_size_band on the later month (v1):**

| Band | MAE | n |
|---|---|---|
| large | 3.6430 | 2,854 |
| medium | 6.6880 | 4,272 |
| small | 9.8755 | 7,443 |
| unknown | 4.7281 | 91 (under 100 rows, not ranked) |

**Worst-served group: `small`** (largest MAE among bands with at least 100 rows).

**Blind spots.** PSI is computed on train vs later only, not on the holdout. It is per feature, so it misses
interactions. It is a count-based check on a single year. The 10-date check set is small. A low PSI on
`planned_shows` does not show that schedules are stable.

## 10. Cold start and warm start

- **Cold film** (`hist_segment` = cold_film: no film rows at or before c): on the holdout, 9.6% of rows, MAE
  11.76 for v1, the worst segment. The API returns `cold_start: true` for these requests.
- **Warm film, cold pair** (film seen, this cinema new for the film): 13.7% of rows, MAE 8.91.
- **Warm pair**: 76.7% of rows, MAE 8.60.
- Holdout rows whose film was absent from the train labels: 81.7%. Against train plus later labels this
  falls to 37.0% (`DATA_CARD.md` section 6). The `hist_segment` measure (9.6% cold) uses history up to the cutoff.
- Cold-start rows must not be worse than baseline E (`cold_film` clause in the gate): they are equal.

## 11. The v2 challenger and the decision

v2 is a LightGBM l1 model fitted on the residual to baseline E (`ResidualRegressor`). Its settings are the
CV-best ones from `model_selection.json` (n_estimators 232, learning rate 0.0111, num_leaves 15). They were not
re-tuned. Training rows: train (105,456) plus the first 70% of later by date, 115,718 rows in total, fitted on
2018-09-01 to 2018-09-18. Check set: the last 30% of later, 2018-09-21 to 2018-09-30, n = 4,398. An embargo
cutoff of 2018-09-14 is used for the `mae_v2_embargo` variant.

| Result (check set) | Value |
|---|---|
| MAE v1 (champion) | 7.7457 |
| MAE v2 | 7.3844 |
| MAE v2 with embargo (trained on later rows dated <= 2018-09-14) | 7.3726 |
| Gain (1 - MAE_v2 / MAE_v1) | 4.66% |
| 95% date-block bootstrap CI of the gain (10 dates) | [0.0006, 0.1011] |
| Threshold for promotion (MAE_v1 x 0.9) | 6.9711 |

**Decision rule** (`monitoring.json`, `decision_rule`): promote iff MAE(v2) <= (1 - 0.1) x MAE(v1) on the check
rows AND the lower bound of the 95% date-block bootstrap CI of the gain is > 0.

- Improvement clause: 7.3844 is not <= 6.9711. **Not met.**
- CI clause: lower bound 0.0006 > 0. Met.

**Decision: KEEP.** The champion stays version 1. v2 is registered as MLflow version 2 with no alias.
The CI clause alone would not have blocked it; the 10% clause did.

## 12. Limitations and risks

- **One year** (2018) of data, about 8 months. Seasonality and holiday effects are not observable.
- **Anonymised** codes. No names, locations, genres, release dates or distributors, so films cannot be linked
  to real titles. `film_age_days` is censored for films already running on 2018-02-21.
- **Reporting outages** (cinema 557 stuck at 0 from 2018-09-29 to 2018-10-13, sentinel rows before that).
  Other gaps are possible: 23 calendar days have no rows.
- **Target estimation error.** The seats-per-show is an estimate per cinema, so occupancy carries error
  (reconstructing it from tickets and estimated seats gives MAE 15.49 against `occu_perc`, per the DATA_CARD).
- **The model is essentially lag persistence.** The champion is a rule: the pair's last occupancy, then the
  cinema's last-day mean, then the cinema median. It did not beat the gate, and the learned models did not beat
  the rule in CV.
- **PSI blind spots and a small check set** (section 9 and 11).
- **Not the Dehradun data.** The client brief names Dehradun; the data is an OpenML set with no stated country.
- The `mlartifacts/` store records an absolute path on the author's machine. Use `models/model.joblib`.
- **v3 candidate limitations** (section 15): intervals under-cover on shifted months (holdout 74.1% at nominal 80%, 84.8% at
  nominal 90%; the 60-100 actual bin only 33% and 49%). Busy shows (actual 60-100%) are under-predicted by the v3 point model
  (holdout bias -29.5 points, MAE 30.29 vs 24.11 for v1). `cold_film` regresses on the holdout (MAE 12.94 vs 11.76 for v1),
  although CV says it improves.

## 13. Ethics and licence

- Licence: **CC BY-NC-SA 4.0** (OpenML 43388). Non-commercial use; attribution to OpenML 43388; derived data
  shared under the same licence. A commercial deployment needs another licence or another dataset.
- Personal data: none expected. The data holds cinema-level and film-level totals with integer codes.
  Do not try to re-identify cinemas or films.
- The API logs one JSON line per prediction: cinema code, film code, date, planned shows, prediction, segment,
  latency. It logs no personal data.

## 14. Retraining and promotion procedure

1. Refresh the raw data only through the ingest path (md5 check) and update the `.dvc` pointer if it changes.
2. `dvc repro` (stages `clean`, `features`, `train --reset`, `monitor`). `train` writes `reports/evaluation.json`
   and registers v1 in MLflow if it is new (idempotent, keyed by `data_sha256`).
3. The `monitor` stage registers the v2 challenger and applies `decide()` with `contract.promotion` from
   `params.yaml`. Promotion moves the `champion` alias only if the rule says `promote`.
4. Check `reports/monitoring.json` `decision`, then commit `mlflow.db`, `models/model.joblib` and
   `models/history_snapshot.parquet` (+ `snapshot_meta.json`) together, so the API and the registry agree.
5. Rebuild the image (`docker build -t mp307-api:1.0 .`), run `pytest`, and roll out with `kubectl apply -f k8s/`.
6. Any change to the cutoff, splits, gate or promotion threshold is a change to `params.yaml` `contract:` and
   needs a new evaluation. The holdout must not be used to tune again: it has already been read once.

## 15. v3 candidate (not the champion)

Full report: [V3_REPORT.md](V3_REPORT.md). Protocol: [V3_PROTOCOL.md](V3_PROTOCOL.md). Model file
`models/model_v3.joblib` (point model, hit classifier, conformal quantiles). MLflow version 3 (tag `stage=v3`), no alias.
**v3 is a candidate. `@champion` stays on version 1 (the rule). v3 is not deployed, and the API serves v1 only.**

**Design.** Richer history features (G1), film lifecycle features (G2), a cold-start hierarchical prior anchor (G4), a
LightGBM l1 residual point model on that anchor, a separate busy hit classifier (busy = actual >= 46.79, the train 85th
percentile), decision metrics (change 13), and Mondrian split-conformal intervals (change 14). Every v3 choice was made on
rolling CV (4 folds, June to September 2018, 7-day embargo). The holdout is a **second look**: it was already scored for v1 and v2.

**CV (mean of 4 folds, MAE).**

| Candidate | Mean CV MAE | cold_film | warm_film_cold_pair | warm_pair | actual 60-100 |
|---|---|---|---|---|---|
| v1 rule (reference) | 7.9225 | 9.7237 | 7.8837 | 7.7510 | 20.8371 |
| control (G0, chain, v2 settings) | 7.7994 | 9.2480 | 7.5200 | 7.7153 | 22.9452 |
| **v3_all (point model)** | **7.2304** | 9.4270 | 6.5627 | 7.1952 | 28.8729 |

Fold MAEs for v3_all: June 7.1656, July 8.3214, August 7.4180, September 6.0164 (v1: 7.8283, 7.8845, 8.2754, 7.7016). The
July fold is worse than v1. The per-candidate table is in V3_REPORT.md section 3.

**Ablation (leave one group out).** G1 helped by 0.0955 MAE, G2 by 0.0329 (marginal), G4 by 0.5636 (the most). The G4 ablation
also reverts the anchor to the chain, so the G4 number mixes the group with the anchor change.

**Gate (rolling CV only, `reports/v3_gate.json`).** All four pre-registered clauses pass: (a) 7.2304 <= 7.6848;
(b) bootstrap CI low +0.0413 (relative gain 0.0785, 118 dates); (c) busy recall@top10% 0.4715 vs 0.4563; (d) cold_film 9.4270 <= 9.7237.
The literal verdict is `promote`.

**Decision metrics, pooled CV (n = 71,221).** Busy AUC: v1 0.9241, v3 point 0.9293, hit probability 0.9298. Busy precision /
recall at top 10%: v1 0.4302 / 0.4563, v3 point 0.4488 / 0.4760, hit probability 0.4446 / 0.4715. Spearman overall: v1 0.7599,
v3 point 0.7802, hit probability 0.7299. Within-cinema Spearman: v1 0.5143, v3 point 0.5293, hit probability 0.4210.
Bias by actual bin (v1 / v3 point): 60-100 bin -16.10 / -28.37; 0-10 bin +2.95 / +2.12.

**Holdout second look (n = 22,125, 35 dates).** Overall MAE v1 8.9478, v3 8.6908. Relative gain 0.0287 (2.9%, 0.26 MAE
points), bootstrap 95% CI of the relative gain [-0.0111, 0.0715], which includes zero. By segment: cold_film 11.7579 (v1) vs 12.9440 (v3), warm_film_cold_pair 8.9123 vs 8.4328,
warm_pair 8.6014 vs 8.2027. By actual bin: 60-100 24.1075 (v1) vs 30.2914 (v3); 0-10 3.9633 vs 3.3192. Decision metrics:
busy AUC 0.9075 (v1), 0.9107 (v3 point), 0.9310 (hit probability); busy recall@top10% 0.4008, 0.4093, 0.4120.

**Intervals (holdout second look, calibrated on September, n = 14,660).** Nominal 80%: overall coverage 0.7407, mean width
20.37. Nominal 90%: 0.8481, width 27.91. By segment at 80%: cold_film 0.6678, warm_film_cold_pair 0.6974, warm_pair 0.7576.
By actual bin at 80%: 0-10 0.8561, 10-30 0.7057, 30-60 0.6369, 60-100 0.3328. At 90% the 60-100 bin is 0.4908. The intervals
**under-cover** on the holdout, and the busy bin most of all.

**Limitations.** Holdout gain small and not clearly positive. Busy shows under-predicted (point model is a median model).
Intervals under-cover on shifted months. cold_film is worse on the holdout. The API does not serve v3.

**Decision and deviation.** The pre-registered rule gave `promote`. The group did **not** promote v3. Reasons: the weak holdout
second look (CI includes zero), busy shows predicted worse, cold_film worse on the holdout, under-covering intervals, and the
need to keep the graded v1 vs v2 decision logic (decision `keep`, champion = version 1) consistent. This deviation from the
pre-registered verdict is deliberate and stated in V3_REPORT.md section 9. Nothing was re-tuned or re-run after the holdout was read.
