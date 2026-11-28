# Cinema show occupancy forecast (MP307, real OpenML data)

**Group:** G115 | **Problem:** MP307, Cinema Show Occupancy (Dehradun)
**Course:** SCSE3040 MLOps mini project | **Faculty:** Dr. Pulkit Dwivedi | **Batch:** 41
**Client:** Dehradun Single-Screen Owners' Forum

| Enrolment no. | Member | Role (see Team and roles) |
|---|---|---|
| S24CSEU0291 | Rishu Kumar | [assign] |
| S24CSEU0345 | Riya Suwalka | [assign] |
| S24CSEU0264 | Manthan | [assign] |
| S24CSEU0763 | Harsh Agrawal | [assign] |

**Data approval:** the project uses the real OpenML 43388 Cinema-Tickets dataset instead of the synthetic
MP307 files, with faculty approval: `[TO BE FILLED BY THE GROUP: faculty approval reference/date]`.
The original synthetic-data version of this project is kept at git tag `mp307-synthetic`.

## Business problem and what is predicted

Single-screen owners fix show timings about a week ahead. For each film, cinema and day, the forecast
should say how full the seats will be, so that owners can plan shows and staffing in advance. The model
predicts **occupancy in percent** (`occu_perc`, tickets sold as a share of seats offered) for a row dated
D, using only information available at cutoff D-7. The metric is **MAE** (mean absolute error, in
percentage points). The API returns the same number as `prediction` and `occupancy_pct`.

## RESULTS

```
+----------------------------------------------------------------------------------------------+
| RESULTS (holdout 2018-10-01..2018-11-04, n = 22,125 rows; scored once)                       |
|                                                                                              |
| v1 = champion (MLflow version 1): rule-based lag baseline (LagBaselineRegressor = baseline E)|
|      selected by lowest rolling-CV mean MAE on train (7.9961)                                 |
|      holdout MAE 8.9478   | best baseline (baseline E) 8.9478 | per-cinema median 12.5577       |
|      global median 15.3982                                                                   |
|                                                                                              |
| IMPROVEMENT GATE: NOT MET. Required MAE <= 8.50 and bootstrap CI of the gain > 0.            |
|      The project reports this as a failed gate. The stretch goal (8.05) was not met either.  |
|                                                                                              |
| v2 challenger (LightGBM residual on baseline E), check set 2018-09-21..09-30, n = 4,398:     |
|      MAE v1 7.7457 vs v2 7.3844; gain 4.66%, 95% date-block bootstrap CI [0.0006, 0.1011]   |
|      Promotion needs gain >= 10% (MAE v2 <= 6.9711): NOT met.                                |
|                                                                                              |
| DECISION: KEEP. Champion stays version 1.                                                    |
+----------------------------------------------------------------------------------------------+
```

The v1 champion is effectively lag persistence. The learned models did not beat it in cross-validation
(see MODEL_CARD.md). Read MODEL_CARD.md before quoting any number.

## v3 candidate (not the champion)

v3 adds richer history and film-lifecycle features, a cold-start prior, a busy-show hit classifier, decision metrics and
conformal intervals. It was built under a pre-registered protocol ([V3_PROTOCOL.md](V3_PROTOCOL.md)). Its rolling-CV gate passed
all four clauses (mean CV MAE 7.2304 vs 7.9225 for v1). The holdout second look is much weaker: overall MAE 8.6908 vs 8.9478, a
bootstrap interval for the relative gain (2.9% lower MAE) of [-0.0111, 0.0715] that includes zero, busy shows (actual 60-100%) worse (30.29 vs 24.11),
cold_film worse (12.94 vs 11.76), and the 80% and 90% intervals under-cover (74.1% and 84.8%). **The group deliberately did not
promote v3; this deviates from the protocol's literal 'promote' verdict.** v3 is registered as MLflow version 3 (tag `stage=v3`)
as a candidate. `@champion` stays on version 1, and the v1 vs v2 decision logic is unchanged. The API still serves v1 only.
Details, tables and reproduce steps: [V3_REPORT.md](V3_REPORT.md).

## Architecture

```
 OpenML 43388 (ARFF, md5 checked)            params.yaml  (contract: cutoff, splits, gate, API bounds)
        |  showtime.ingest                        |
        v                                         |
 data/raw/cinema_tickets.parquet (142,524 rows)   |
        |  showtime.clean_data  -> cleaning.py, validate.py, data_checks.py (7 problem checks)
        v                                         |
 data/processed/cinema_clean.parquet (142,241 rows)
        |  showtime.make_features -> features.py  (ONE features() for offline and API; cutoff D-7)
        v
 features.parquet  (point-in-time features for every row: 17 model features plus hist_segment)
        |  showtime.train --reset
        |    baselines.py (global, cinema, film, pair_last, baseline E)
        |    tune.py (rolling-origin CV on train, Jun/Jul/Aug, 7-day embargo; Optuna LightGBM, 40 trials)
        |    estimators.py (LightGBM l1, HistGB, Ridge, LagBaselineRegressor, ResidualRegressor)
        |    evaluate.py (holdout scored once, bootstrap, gate verdict)
        v
 MLflow (mlflow.db): experiment mp307-cinema-occupancy, registry mp307-occupancy-model, alias champion
        |  models/model.joblib (champion)  +  models/history_snapshot.parquet (+ snapshot_meta.json)
        v
 FastAPI app/main.py: POST /predict, GET /health  (features recomputed from the snapshot per request)
        |  Dockerfile (python:3.12-slim, non-root uid 10001, HEALTHCHECK on /health)  -> image mp307-api:1.0
        v
 k8s/: Deployment mp307-api (3 replicas, probes on /health), Service mp307-svc (80 -> 8000)
        |
        v
 showtime.monitor: PSI drift, MAE by group, v2 challenger + promotion rule (monitoring.py)
        -> predictions/holdout_predictions.csv, reports/findings.yaml, reports/monitoring.json
```

## Repository layout

| Path | What it is |
|---|---|
| `README.md`, `MODEL_CARD.md`, `DATA_CARD.md`, `VIVA_NOTES.md` | Documentation (this file, model card, data card, viva prep) |
| `V3_PROTOCOL.md`, `V3_REPORT.md` | v3 pre-registered protocol (rules, promotion gate) and the v3 candidate report |
| `params.yaml` | All settings: paths, MLflow, ingest, the `contract:` block (cutoff, splits, gate, API bounds), `train:` search space, the `v3:` constants and `v3_train:` block (v3 search, hit classifier, decision, conformal, gate) |
| `dvc.yaml` | DVC stages `clean`, `features`, `train`, `monitor`, and the v3 stages `features_v3`, `train_v3` |
| `data/raw/cinema_tickets.parquet.dvc` | Pointer (md5) for the raw parquet; the parquet itself is not committed |
| `data/processed/` | Cleaned and feature parquet files (not committed, rebuilt by the stages) |
| `src/showtime/` | Library code, see the module table below |
| `app/main.py`, `app/log_config.json` | FastAPI service and JSON logging config for uvicorn |
| `models/` | `model.joblib` (champion, portable), `history_snapshot.parquet` and `snapshot_meta.json` (history for the API), `model_v3.joblib` (v3 candidate, not served; see V3_REPORT.md) |
| `mlflow.db` | MLflow SQLite tracking and registry store (committed) |
| `mlartifacts/` | MLflow artifact root on the author's machine (local only, not committed) |
| `predictions/holdout_predictions.csv` | Holdout predictions, 22,125 rows, columns `record_id`, `prediction` |
| `reports/` | `cleaning_report.json`, `data_issues.json`, `features_report.json`, `evaluation.json`, `model_selection.json`, `monitoring.json`, `findings.yaml`, `eda/` (profile and 4 PNG plots), and the v3 candidate files `v3_cv.json`, `v3_gate.json`, `v3_decision_metrics.json`, `v3_holdout.json`, `v3_holdout_scored.json` (holdout marker), `v3_optuna_trials.json`, `features_v3_report.json` |
| `tests/` | pytest suite, one `test_<module>.py` per area (API, baselines, cleaning, features, monitoring, tracking, real artifacts and more); `synth.py` holds synthetic helpers |
| `Dockerfile`, `.dockerignore` | Container build (models and src are copied, data/reports/tests are not) |
| `k8s/deployment.yaml`, `k8s/service.yaml` | Kubernetes manifests |
| `.github/workflows/ci.yml` | CI: `pytest -q`, then docker build and a container smoke test |
| `requirements.txt`, `requirements-dev.txt` | Pinned runtime and dev dependencies |
| `pytest.ini`, `.gitignore`, `.dvcignore`, `.dvc/` | Test, ignore and DVC configuration |

`src/showtime/` modules (one line each):

| Module | Purpose |
|---|---|
| `ingest.py` | Download OpenML 43388, check md5, write the canonical parquet |
| `config.py` | Load `params.yaml`, path helpers, `sha256_of` |
| `cleaning.py` | Cleaning steps in contract order, leak-column list, `record_id` |
| `validate.py` | Post-cleaning validation (key unique, show_time 1..60, target 0..100) |
| `data_checks.py` | The seven data-problem checks on the raw frame |
| `clean_data.py` | DVC stage `clean` (raw -> cleaned parquet and cleaning report) |
| `groups.py` | `cinema_size_band` tertiles of the per-cinema seats-per-show estimate |
| `splits.py` | Split A by date, v2 later-fit check (70/30 by rows) |
| `features.py` | Point-in-time `build_features` (17 features, cutoff D-7), reference version, `assert_no_leak` |
| `make_features.py` | DVC stage `features` |
| `baselines.py` | Global, cinema, film, pair_last->cinema median and baseline E |
| `estimators.py` | sklearn-compatible LightGBM, HistGB, Ridge, LagBaselineRegressor, ResidualRegressor, clipping |
| `tune.py` | Rolling-origin CV (3 folds, embargo) and the Optuna search for LightGBM |
| `evaluate.py` | MAE tables by segment, date-block bootstrap, permutation importance, gate verdict |
| `train.py` | DVC stage `train`: CV, selection, holdout once, MLflow registration |
| `tracking.py` | MLflow helpers: SQLite store, idempotent registration, `champion` alias, `data_sha256` on every run |
| `snapshot.py` | Export and load the history snapshot used by the API |
| `monitoring.py` | PSI, missing-rate change, MAE by group, the promotion rule (`decide`) |
| `monitor.py` | DVC stage `monitor`: drift, v2 challenger, holdout predictions |
| `report.py` | Writes `reports/findings.yaml` |
| `eda.py` | Exploratory profile and plots (`reports/eda/`) |
| `logging_utils.py` | One JSON log line per event, to stdout |
| `features_v3.py` | v3 point-in-time features: richer history (G1), film lifecycle (G2), cold-start prior (G4) |
| `make_features_v3.py` | DVC stage `features_v3` (writes `data/processed/features_v3.parquet`) |
| `v3_models.py` | v3 anchored residual regressor, hit classifier and the `V3Model` bundle |
| `conformal.py` | Mondrian split conformal intervals (`hist_segment` x predicted-level tercile) |
| `decision_metrics.py` | Busy AUC, precision and recall at top 10%, empty-hall recall, Spearman, calibration |
| `train_v3.py` | DVC stage `train_v3`: v3 CV, Optuna, hit classifier, gate, and the one-time holdout scoring |

## The seven data problems (from reports/findings.yaml and reports/data_issues.json)

| # | Problem | Found? | Evidence and handling |
|---|---|---|---|
| 1 | Leaking columns | Yes | `capacity` (equals `tickets_sold*100/occu_perc`) and `ticket_price` (post-event). Also `tickets_sold`, `tickets_out`, `ticket_use`, `total_sales`. Never model inputs; only lagged per-cinema aggregates may use them |
| 2 | Unit mix-up | No | No cinema is a clean factor off the others |
| 3 | Sentinel value | Yes | `capacity = -2`, 54 rows (53 are cinema 557). Dropped with `occu_perc == 0` |
| 4 | Duplicate rows | Yes | 106 exact duplicate copies; first kept |
| 5 | Stuck sensor | Yes | Cinema 557, occupancy 0 from 2018-09-29 to 2018-10-13 (15 days). Fixed-price runs in `ticket_price` are real pricing, not faults |
| 6 | Target typos | No | 164 rows above 100 form a continuous tail (max 147.5, 88% <= 110): genuine over-sales. Target is clipped to [0, 100] and flagged `target_clipped` |
| 7 | Spelling variants | No | No text column was checked (`date` is ignored by design) |

## How to reproduce

Requires Python 3.12 (CI and the Docker image use 3.12).

```bash
python -m venv .venv
source .venv/Scripts/activate          # Git Bash on Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements-dev.txt
export PYTHONPATH=src

# only if data/raw/cinema_tickets.parquet is missing (downloads from OpenML, checks md5)
python -m showtime.ingest

python -m showtime.clean_data          # DVC stage clean
python -m showtime.make_features       # DVC stage features
python -m showtime.train --reset       # DVC stage train: CV, selection, holdout, MLflow v1
python -m showtime.monitor             # DVC stage monitor: PSI, v2 challenger, findings
python -m showtime.snapshot            # history snapshot for the API
python -m showtime.make_features_v3    # v3 candidate: features (DVC stage features_v3), needs make_features first
python -m showtime.train_v3            # v3 candidate: CV, gate, decision metrics; holdout scored at most once (see V3_REPORT.md)
pytest                                 # test suite (also run in CI)
```

DVC: `dvc repro` runs the four stages in order. The raw parquet is pinned by
`data/raw/cinema_tickets.parquet.dvc` (md5 `a3af02f2d606a695ba0773f5f9e487f8`), but `.dvc/config`
has **no remote**, so `dvc pull` cannot fetch it; re-create it with `python -m showtime.ingest`.
Run `dvc add data/raw/cinema_tickets.parquet` only if the raw file is intentionally changed.
The `data_sha256` logged in every MLflow run is the SHA-256 of the raw parquet
(`5774a749e9130bfa58a22c6cf0f6acfcbeabcd18ec42ba41a63aa2ede7f71abb`).

## Run the API

Local:

```bash
export PYTHONPATH=src
uvicorn app.main:app --port 8000
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"cinema_code":445,"film_code":1576,"date":"2018-11-11","planned_shows":4}'
```

Request body (`extra="forbid"`, so any other field is rejected):

| Field | Type | Rule (out of range or wrong type gives 422) |
|---|---|---|
| `cinema_code` | int | 1 to 10000 |
| `film_code` | int or null | 1 to 10000; `null` or unknown = cold-start film |
| `date` | date | from 2018-03-01 to snapshot_asof + 28 days (2018-11-04 + 28 = 2018-12-02) |
| `planned_shows` | int | 1 to 60 (number of showings that day) |

Response: `prediction` and `occupancy_pct` (same value, clipped to [0, 100]), `cold_start`
(true when `hist_segment` is `cold_film`), `hist_segment`, `model_file`, `snapshot_asof`.
`/health` returns 200 `{"status":"ok",...}` only when the model and the snapshot are loaded; otherwise 503.

Docker:

```bash
docker build -t mp307-api:1.0 .
docker run -p 8000:8000 mp307-api:1.0
curl -s http://localhost:8000/health
```

Kubernetes (the image must be visible to the cluster; `imagePullPolicy` is `IfNotPresent`):

```bash
kubectl apply -f k8s/
kubectl get deployment mp307-api      # 3 replicas
kubectl get service mp307-svc         # ClusterIP, port 80 -> container port 8000
```

Deployment names: image `mp307-api:1.0`, Deployment `mp307-api`, Service `mp307-svc`, readiness and
liveness probes on `/health`, resources 100m/256Mi requested and 500m/1Gi limit.

## MLflow

- Tracking store: `sqlite:///mlflow.db` (committed). Experiment `mp307-cinema-occupancy`.
- Registered model `mp307-occupancy-model`: version 1 (run `d400bd0d4a41493cace3a6fe3aa00b15`, the champion)
  and version 2 (run `e7d1964487924827ae4f0a176faeca88`, the v2 challenger, not promoted).
- Version 3 (tag `stage=v3`): the v3 candidate, not promoted, no alias. See V3_REPORT.md.
- Alias `champion` points to version 1.
- Every run logs `data_sha256`. Metric names start with `mae_`.
- Artifact files are local only (`mlartifacts/`). The portable model is `models/model.joblib`, which the API loads.
  Loading it needs `src/` on the path (`PYTHONPATH=src`), because it refers to `showtime.estimators`.
- View runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Licence and attribution

The data is OpenML dataset 43388 "Cinema-Tickets", licensed **CC BY-NC-SA 4.0**. Attribution is required
(OpenML dataset 43388). Non-commercial use only. Derived data must be shared under the same licence.
Any commercial deployment needs a different licence or a different dataset. The source does not state
the country or the currency; the data is not the Dehradun data from the MP307 brief.

## Known limitations

- One year only (2018-02-21 to 2018-11-04, about 8 months). Seasonality and the 2018 film mix may not hold later.
- Anonymised integer codes; no film metadata (genre, cast, release date), no holiday calendar.
- Reporting outages exist (cinema 557). 23 calendar days inside the range have no rows at all.
- The target carries estimation error: the seats-per-show is an estimate per cinema.
- The champion is essentially lag persistence: it did not beat the rule in CV and the gate was not met.
- The v2 check set is only 10 dates (2018-09-21 to 2018-09-30, n = 4,398 rows).
- Drift monitoring (PSI) has blind spots; see MODEL_CARD.md.

## Team and roles

| Stage | Owns | Members |
|---|---|---|
| Data (P1-P3) | ingest, cleaning, validation and the seven data checks | [assign] |
| Modelling (P4-P5) | features, time splits, baselines, models, CV, MLflow registry | [assign] |
| Service (P6-P7) | API, snapshot, Dockerfile, CI, Kubernetes manifests | [assign] |
| Ops and monitoring (P8-P10) | drift (PSI), v2 challenger, holdout predictions, documentation | [assign] |

Documents: `README.md` (this file), `MODEL_CARD.md` (model, gate and decision), `DATA_CARD.md` (data),
`VIVA_NOTES.md` (talking points per role), `V3_PROTOCOL.md` and `V3_REPORT.md` (the v3 candidate, not the champion).
