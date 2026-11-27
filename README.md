# Show-time occupancy prediction

**Group:** G115  **Problem:** MP307 — Cinema Show Occupancy (Dehradun)
**Course:** SCSE3040 MLOps mini project  **Faculty:** Dr. Pulkit Dwivedi  **Batch:** 41

| Enrolment no. | Name |
|---|---|
| S24CSEU0291 | Rishu Kumar |
| S24CSEU0345 | Riya Suwalka |
| S24CSEU0264 | Manthan |
| S24CSEU0763 | Harsh Agrawal |

Client: Dehradun Single-Screen Owners' Forum. Owners fix show timings a week ahead,
so we predict `occupancy_pct` (share of seats filled) for each show. It is a regression
problem scored with MAE.

## Pipeline at a glance

```
data/raw (DVC) -> data_checks -> cleaning -> train v1 (MLflow) -> registry @champion
        -> FastAPI /predict + /health -> Docker mp307-api:1.0 -> GitHub Actions -> k8s
        -> later.csv: PSI, MAE per location, retrain v2, promotion rule -> holdout predictions
```

## Layout

| Path | What |
|---|---|
| `params.yaml` | every setting (paths, columns, experiments, rules); read with `yaml.safe_load` |
| `src/showtime/data_checks.py` | the seven data-problem checks |
| `src/showtime/cleaning.py` | cleaning driven by what the checks found |
| `src/showtime/modeling.py` | one sklearn `Pipeline` (impute, scale, one-hot, regressor) |
| `src/showtime/tracking.py` | MLflow tracking, registry, `champion` alias |
| `src/showtime/train.py` | trains v1 (4 settings), registers version 1 |
| `src/showtime/monitoring.py`, `monitor.py` | PSI, MAE per group, v2 retrain, promotion rule, holdout predictions |
| `src/showtime/logging_utils.py` | JSON logs to stdout |
| `app/main.py` | FastAPI service |
| `tests/` | pytest (includes `TestClient` tests); no CSVs needed |
| `k8s/` | Deployment `mp307-api` (3 replicas) and Service `mp307-svc` (80 -> 8000) |
| `reports/findings.yaml` | the filled form; written by `monitor.py` |
| `predictions/holdout_predictions.csv` | `record_id,prediction` for September |
| `mlflow.db` | MLflow runs and registry (committed) |
| `models/model.joblib` | the champion pipeline the API loads |

## What we found in `train.csv`

| Problem | Result |
|---|---|
| leaking column | **yes** — `tickets_scanned_pct` (absent from the holdout file, correlation 0.998 with the target) |
| unit mix-up | **yes** — `distance_to_metro_km` for `Mall` is in metres (factor 1000) |
| sentinel value | **yes** — `star_rating` = 9999, 61 rows |
| duplicate rows | **yes** — 50 extra copies |
| stuck sensor | **yes** — `show_hour` = 20 from 2026-04-21 to 2026-05-07 |
| target typos | no |
| spelling variants | no (3 clean levels in each text column) |

Cleaning: drop duplicates, divide Mall distances by 1000, turn 9999 into missing, blank the
stuck `show_hour` readings, drop the leaking column. Missing values are imputed *inside* the
model pipeline (median fitted on train only), so the API and training cannot disagree.

## Monitoring and retraining (numbers are in `reports/findings.yaml`)

- PSI (10 quantile bins of cleaned train): `ticket_price_rs` moved the most by far;
  later prices are much higher than anything in train.
- v1's MAE on `later.csv` is worst for `City Centre`.
- v2 = same settings as v1, retrained on train + first 70% of `later.csv` (by date), compared
  with v1 on the last 30%. The client's rule: promote only if v2's MAE is at least 10% lower.

## Run it

```bash
python -m venv .venv && . .venv/Scripts/activate      # Python 3.12
pip install -r requirements-dev.txt
dvc pull                                               # or put train.csv / later.csv from the zip in data/raw/
export PYTHONPATH=src

python -m showtime.data_checks          # prints the seven checks
python -m showtime.train --reset        # clean, 4 runs, register v1, alias champion
python -m showtime.monitor              # PSI, MAE per group, v2, decision, holdout CSV, findings.yaml
pytest                                  # tests
```

Serve locally:

```bash
uvicorn app.main:app --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"ticket_price_rs":450,"days_since_release":10,"star_rating":4.0,"show_hour":18,"screen_seats":200,"distance_to_metro_km":2.5,"language":"hindi","location":"Mall"}'
```

`ticket_price_rs` above 800 and `distance_to_metro_km` below 0 return 422 (rules in the pydantic schema).

Docker and Kubernetes:

```bash
docker build -t mp307-api:1.0 .
docker run -p 8000:8000 mp307-api:1.0
kubectl apply -f k8s/
```

## Notes

- `train.csv` and `later.csv` are tracked with DVC (`data/raw/*.dvc`); the CSVs are not in git.
  Never open `train.csv` in Excel and save it: its hash must stay the original one.
- Every MLflow run logs `data_sha256` (SHA-256 of the original `train.csv`) and an `mae_*` metric.
