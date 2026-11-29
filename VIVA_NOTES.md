# Viva notes: G115, MP307 (cinema occupancy)

Group G115 | Batch 41 | Faculty Dr. Pulkit Dwivedi | Data approval: `[TO BE FILLED BY THE GROUP: faculty approval reference/date]`
Numbers below come from `reports/*.json`, `reports/findings.yaml` and `params.yaml`. Check them there before speaking.

## Data (P1-P3)

**Owns:** `src/showtime/ingest.py`, `cleaning.py`, `validate.py`, `data_checks.py`, `clean_data.py`, `eda.py`;
`params.yaml` keys `ingest`, `contract.cleaning`, `contract.data_checks`; `reports/cleaning_report.json`,
`reports/data_issues.json`, `reports/eda/`; `DATA_CARD.md`; `data/raw/cinema_tickets.parquet.dvc`;
tests `test_ingest.py`, `test_cleaning.py`, `test_eda.py`, `test_params_contract.py`.

1. `ingest.py` downloads OpenML 43388, checks the md5 (`ebe90e23...`), and writes one canonical parquet.
2. Cleaning runs in contract order: duplicates, missing target, sentinel rows, clip, drop derivable columns.
3. Raw 142,524 rows, clean 142,241: 106 duplicates, 123 missing-target rows, 54 sentinel rows removed.
4. WHY the leak list: `capacity` is `tickets_sold*100/occu_perc` in every row, so it encodes the target.
5. WHY `ticket_price` is a leak: it equals `total_sales/tickets_sold` in every row, so it is known only after the shows.
6. Only lagged per-cinema aggregates of these two may enter features, using rows dated <= D-7.
7. 164 rows above 100 are real over-sales (max 147.5): clipped to 100 and flagged, not dropped.
8. `validate.py` checks: key (film, cinema, date) unique, show_time integer 1..60, codes positive, target in [0, 100].
9. `data_checks.py` runs the seven problem checks on the RAW frame, so duplicates are visible.
10. Results go to `findings.yaml` and `data_issues.json`; the cleaned parquet is a DVC stage output.

Likely questions:
- **How many rows were removed and why?** 283 in total: 106 exact duplicates, 123 missing target (after dedup), 54 sentinel rows.
- **Why drop `capacity` and `ticket_price` from X?** Both are functions of the target or post-event (see 4-5).
- **Are the 164 rows above 100 errors?** No. They are a continuous tail (88% are <= 110), read as over-sales; clipped and flagged.
- **Is there a unit mix-up?** No (`unit_mixup` present: false). No cinema is a clean factor (10, 12, 60, 100, 1000) off the others.
- **What is the -2 sentinel?** `capacity = -2` while `occu_perc = 0` and tickets were sold: 54 rows, 53 in cinema 557, a reporting outage.
- **Is the fixed ticket price on long runs an error?** No. It is reported as benign real pricing (168 runs, 55 cinemas).
- **Why are the 61 negative `ticket_use` rows kept?** Returns exceed a day's sales. Reported only, and `ticket_use` is never a feature.
- **Why is the raw parquet not in git?** Only the `.dvc` pointer is. `.dvc/config` has no remote, so re-create it with `python -m showtime.ingest`.

## Modelling (P4-P5)

**Owns:** `src/showtime/features.py`, `make_features.py`, `splits.py`, `groups.py`, `baselines.py`, `estimators.py`,
`tune.py`, `evaluate.py`, `train.py`, `tracking.py`; `params.yaml` keys `contract.split`, `contract.cv`,
`contract.gate`, `train`; `reports/evaluation.json`, `model_selection.json`, `features_report.json`, `mlflow.db`;
tests `test_features.py`, `test_splits.py`, `test_baselines.py`, `test_estimators.py`, `test_evaluate.py`,
`test_tune.py`, `test_groups.py`, `test_tracking.py`.

1. `features.py` has ONE `build_features()` used offline (training) and online (API). It builds 17 features.
2. WHY the cutoff: a row dated D is predicted at D-7, so every feature uses only rows dated <= c = D-7.
3. Aggregates come from one as-of table with `merge_asof` at c, so no row after the cutoff can leak in.
4. A required test perturbs rows after c and checks that the features do not change.
5. Split A is by date: train to 2018-08-31, later in September, holdout 2018-10-01 to 11-04.
6. WHY rolling-origin CV with an embargo: folds validate on Jun, Jul, Aug, train only on earlier months, and drop
   7 days of labels before each validation start (the same lag as the horizon).
7. Candidates are selected by lowest mean CV MAE on TRAIN only. LightGBM was tuned with Optuna (40 trials, seed 42).
8. WHY bootstrap by whole dates: rows on one date share day-level effects, so resampling rows gives a CI that is too narrow.
9. WHY the holdout is scored once: it is the final test. `holdout_scored_once: true` in `evaluation.json`.
10. Every MLflow run logs `data_sha256`; the v1 champion is registered in `mlflow.db`, alias `champion`.

Likely questions:
- **What exactly is the cutoff?** c = D - 7 days. Feature history = all cleaned rows dated <= c, whatever their split.
- **Why does the split decide only labels?** Features may use any past row (what production would have). The split decides which rows train the model.
- **Which model won?** `lag_baseline` (LagBaselineRegressor = baseline E): CV mean 7.9961. Best LightGBM residual 8.0479, direct LightGBM 8.2511.
- **Why is the champion not a learned model?** It had the lowest CV mean under the selection rule; the learned models were 0.0518 worse (residual) in CV.
- **Why is the holdout MAE the same as baseline E?** Because v1 IS baseline E: 8.9478 on holdout for both.
- **What is the gate and did it pass?** Holdout MAE <= 8.50 and a CI of the gain above 0. Not passed: 8.9478 and CI low 0.0.
- **Why does the shuffled-target clause fail?** A rule that ignores labels gives the same MAE when shuffled; the LightGBM diagnostic gave 15.448 (threshold 14.628).
- **What are the hist_segments?** `cold_film` (no film rows <= c), `warm_film_cold_pair` (film seen, pair new), `warm_pair`.
- **Why is MAE the metric?** The contract fixes MAE: it reads directly as average percentage points of occupancy error.
- **Why do the Ridge and HistGB models lose?** They were 8.91 to 9.12 in CV, well behind the rule (7.9961). Do not claim a cause the reports do not show.

## Service (P6-P7)

**Owns:** `app/main.py`, `app/log_config.json`, `src/showtime/snapshot.py`, `logging_utils.py`, `Dockerfile`,
`.dockerignore`, `k8s/deployment.yaml`, `k8s/service.yaml`, `.github/workflows/ci.yml`, `requirements.txt`,
`requirements-dev.txt`, `models/history_snapshot.parquet`, `models/snapshot_meta.json`; tests `test_api.py`,
`test_snapshot.py`, `test_real_artifacts.py`.

1. FastAPI app with `POST /predict` and `GET /health`; the request schema is `PredictRequest` with `extra="forbid"`.
2. Bounds come from `params.yaml` `contract.api` at import, so the schema follows the config.
3. WHY recompute features in the API: it calls the SAME `build_features` as training, so there is no train/serve skew.
4. The features need history, so the API loads `models/history_snapshot.parquet` (as-of 2018-11-04) at start-up.
5. `history_for_query` gives only the rows the query needs; the rule is still history dated <= D-7.
6. WHY `/health` returns 503 when the model or the snapshot is missing: readiness, liveness and the Docker HEALTHCHECK only read the status code, so a pod without its model must not take traffic.
7. The service still starts without a model, so the failure is visible in `/health` and logs, not as a crash loop.
8. Each prediction writes one JSON log line (cinema, film, date, planned shows, prediction, segment, latency).
9. The Dockerfile is `python:3.12-slim`, runs as uid 10001, and copies `src`, `app`, `params.yaml`, `models`.
10. CI runs `pytest -q`, builds the image, runs it, checks `/health`, a valid `/predict`, and a 422 for `planned_shows` 61.

Likely questions:
- **Why must the API and training share `build_features`?** Otherwise the online features can silently differ from the ones the model was trained on. `test_api_equals_offline_features_and_model` checks it.
- **What dates does the API accept?** From 2018-03-01 to snapshot_asof + 28 days = 2018-12-02. Anything else gives 422.
- **What does `planned_shows` 61 return?** 422: the bound is `le: 60` in `contract.api.planned_shows`.
- **What is `film_code: null`?** A valid cold-start request. The response has `cold_start: true` and `hist_segment: cold_film`.
- **What does `/health` return when all is well?** 200 with `status: ok`, `model_loaded`, `snapshot_loaded`, `snapshot_asof`.
- **Why 503 and not 200 with a flag?** Probes read only the status code (see 6).
- **Why does the container run as non-root?** Hardening: uid 10001, no login shell; the pod spec sets `runAsNonRoot`.
- **Why is the prediction clipped?** Predictions are clipped to [0, 100] and rounded to 4 decimals, as a percentage.
- **How is the Kubernetes service exposed?** `mp307-svc` is ClusterIP on port 80 to container port 8000; Deployment `mp307-api` has 3 replicas.

## Ops-monitoring (P8-P10)

**Owns:** `src/showtime/monitor.py`, `monitoring.py`, `report.py`; `reports/monitoring.json`,
`reports/findings.yaml`, `predictions/holdout_predictions.csv`; `README.md`, `MODEL_CARD.md`, `VIVA_NOTES.md`;
`params.yaml` keys `contract.promotion`, `contract.psi_bins`; tests `test_monitor.py`, `test_monitoring.py`, `test_report.py`.

1. `monitor.py` is the DVC stage `monitor`: drift, v2 challenger, promotion decision, holdout predictions.
2. PSI compares train and later with 10 bins whose edges come from train quantiles; the target is included.
3. Missing-rate change (later minus train) is logged for each feature, to catch silent null growth.
4. MAE is reported by `cinema_size_band` on the later month, to find the worst-served group (`small`).
5. v2 is a LightGBM residual model trained on train plus the first 70% of later by date.
6. v2 is compared with v1 on the last 30% of later (check set 2018-09-21 to 09-30), rows it never trained on.
7. WHY the date-block bootstrap gives the 95% CI of the gain; the promotion needs both the 10% clause and CI low > 0.
8. WHY v2 was kept out: the 10% clause failed (7.3844 vs threshold 6.9711), so the champion stays version 1.
9. The v2 holdout MAE (8.7672) is recorded for the record only; the decision was fixed before the holdout was read.
10. `findings.yaml` gathers the seven data checks, the tracking block and the monitoring block, all from the run.

Likely questions:
- **What is PSI?** Population Stability Index on binned distributions: below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 major.
- **What drifted most?** `film_breadth_7d` with PSI 1.4075; `film_occ_7d` 1.3330 next. The report does not give the cause.
- **Which group is worst served?** `small` cinemas: MAE 9.8755 on the later month (7,443 rows).
- **Why was v2 kept?** Decision `keep`: MAE 7.3844 is not <= 0.9 x 7.7457 = 6.9711. The CI lower bound (0.0006) was above 0.
- **What is the promotion rule in code?** `decide()` in `monitoring.py`: promote iff MAE_v2 <= MAE_v1 x (1 - min_improvement) AND ci_low > 0.
- **Would the embargo version change the decision?** No: `mae_v2_embargo` is 7.3726, still above 6.9711.
- **Why a check set separate from the fit set?** So the challenger is judged on rows it did not see. Fit rows: 115,718; check rows: 4,398.
- **What is in `holdout_predictions.csv`?** 22,125 rows: `record_id` and `prediction`, from the champion.
- **Is there a blind spot in PSI?** Yes: per feature only, train vs later only, no interactions, one year, and a 10-date check set.

## Live exercises ("change this live")

1. **Promotion threshold, no side effects.** Edit `params.yaml` `contract.promotion.min_improvement` from `0.10` to `0.05`.
   Expected: the bar is 0.95 x 7.7457 = 7.3584, so v2 (7.3844) is still `keep`. Show it without re-running the pipeline:
   `PYTHONPATH=src python -c "from showtime.monitoring import decide; print(decide(7.745677859524892, 7.384445572064347, 0.05, 0.00065))"`
   Then try `0.04`: it prints `promote`. Revert the file afterwards.
   (Do not re-run `monitor` for this: it moves the `champion` alias in `mlflow.db`.)

2. **planned_shows upper bound and the 422.** Edit `params.yaml` `contract.api.planned_shows` `le: 60` to `le: 80`.
   Restart `PYTHONPATH=src uvicorn app.main:app --port 8000`, then POST `planned_shows` 61: it now returns 200, not 422.
   Expected result: CI's container test (which expects 422 for 61) would fail, and `test_schema_follows_params` changes.
   Revert to 60, restart, and show the 422 again.

3. **Cutoff horizon.** Edit `params.yaml` `contract.horizon_days` (and `eda.horizon_days`) from `7` to `8`.
   This changes every feature's cutoff: rerun `python -m showtime.make_features`, then `train --reset` and `monitor`.
   Point out: the gate's reference `contract.gate.baseline_mae` (8.944) was set for horizon 7, so the numbers change.
   Only do this on a scratch copy or a branch: the run rewrites `mlflow.db`, `models/model.joblib` and `reports/*.json`. Revert with `git checkout`.

## Two-minute script (speak it, one page)

"We are group G115, problem MP307, cinema occupancy. Owners plan shows a week ahead, so we forecast occupancy percent
seven days ahead, scored by MAE. The data is the real OpenML 43388 cinema-ticket set, CC BY-NC-SA, used with faculty
approval instead of the synthetic files; the original is at tag mp307-synthetic.

Data: 142,524 raw rows, 142,241 after cleaning. We removed 106 duplicates, 123 missing targets and 54 sentinel rows,
clipped 164 over-sales to 100, and found the leaks: capacity and ticket price are post-event, and capacity is the target's
own denominator.

Features: one function, built with a cutoff at D minus 7 days. The same function runs in training and in the API.

Models: baselines, LightGBM tuned by Optuna, HistGB, Ridge, and a rule. Selection is by rolling CV on train only.
The rule won, 7.9961 against 8.0479 for the best LightGBM. The holdout, scored once, gives 8.9478 for the champion,
which is the same rule. The gate asked for 8.50 with a positive CI, so the gate was NOT passed, and we say so.

Service: FastAPI with a strict request schema, features from a snapshot, /health returns 503 without a model,
a Docker image mp307-api:1.0, and a Kubernetes deployment with three replicas.

Monitoring: the biggest drift is film_breadth_7d, PSI 1.41. The worst group is small cinemas. We trained a LightGBM
challenger; on the check set it gave 7.38 against 7.75, a 4.7% gain with a CI above zero, but the rule needs 10%.
So the decision is keep, and version 1 stays champion.

Limits: one year, anonymised codes, no film metadata, and the champion is essentially lag persistence."
