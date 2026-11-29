# Cinema Owner Studio (interactive demo of the occupancy model)

A small Streamlit app that lets a cinema owner try the project's model: simulate a hall, replay a real cinema from the 2018 data,
or score the model on a random dataset. It is **not** part of the submitted pipeline or the Docker image and CI does not run it
(CI runs the repo's own `tests/`). It lives in this folder so the whole project is in one place.

It **only reads** the project: the same `params.yaml`, `models/` (history snapshot and champion v1), `mlflow.db` (for the v2 challenger)
and `src/showtime/` code that the API uses. Nothing is written to them. Everything runs in one process: no web API, no network call.

```
Show_time_prediction/                 <- repo root (REPO in model_access.py)
  src/showtime/  models/  params.yaml  mlflow.db      <- read by the app
  owner_app/                          <- this folder
```

## Run it

One-time setup (Streamlit is the only extra package; everything else is already in the project's environment):

```
.venv\Scripts\python -m pip install -r owner_app\requirements-app.txt        (from the repo root, Windows)
```

Start (from the repo root):

```
owner_app\run_owner_app.bat            double-click works too; opens http://localhost:8501
```

or by hand:

```
cd owner_app
set MLFLOW_DISABLE_AGENT_HINT=1
..\.venv\Scripts\python -m streamlit run studio.py --server.headless true
```

The first start loads the models (about 15 seconds, once per server run). If your repo is somewhere else, set the environment
variable `SHOWTIME_REPO` to its path. Tests (about 2 minutes, 124 tests), from `owner_app/`:

```
..\.venv\Scripts\python -m pytest -q
```

## The four tabs

| Tab | What you do | What you get |
|---|---|---|
| **Simulate my hall** | Enter seats, shows per day, ticket price; pick a film preset and a forecast length (1-28 days). Optional *Fine-tune* section: film strength, fade speed, weekend uplift, noise, sell-outs, history length, seed, background film. Press *Simulate and forecast*. | The predicted occupancy for the days you chose (the chart shows only those days), a day-by-day table with expected tickets, revenue and an "add / keep / cut a show" suggestion, and, after *Reveal what actually happened*, the simulated truth and the full scoring panel. *Compare all scenarios* runs every preset. |
| **A real hall from the data** | Pick one of the real cinemas (at least 50 rows). *Forecast*: the 28 days after 2018-11-04. *Backtest*: a past date range, predicted from history up to 7 days earlier and compared with what happened. A button scores the **whole real holdout** (1 Oct to 4 Nov 2018, 22,125 shows). | The full results view (below). v1 reproduces the project's own numbers: MAE 8.9478, 53.9% within 5 points, 71.6% within 10. |
| **Random dataset lab** | Seven controls: cinemas, films, days, average occupancy, how unpredictable the days are, surprise sell-outs, seed. Everything else is fixed to real-life values in a collapsed *Advanced settings* (with *Fill from real data statistics* and *Match the real occupancy distribution*). One button, *Generate dataset and run the model*. | The generated dataset (download as CSV) and the same full results view. v1, v2 or both side by side. |
| **About and how to read** | Nothing to do. | A plain-language reading guide with the model's honest accuracy and limits. |

Models: **v1 champion** (a rule, `models/model.joblib`, the submitted model), **v2 challenger** (LightGBM residual, MLflow registered model
`mp307-occupancy-model` version 2), or **Compare both**. If v2 cannot be loaded the app offers v1 only and says so.

## The results view (the same on every tab)

The model predicts a **number**. It has no probability and no confidence. So accuracy, precision, recall and F1 are computed **after turning
occupancy into classes**; every threshold is a control with a default and a reset button.

| Output | Definition (defaults) |
|---|---|
| Accuracy (bands) | share of shows whose predicted band equals the real band; bands Low (<10%), Medium (10-30%), High (30-60%), Very high (60%+) |
| Per-band precision / recall / F1 | one band against the rest; macro = mean over bands, weighted = by number of real shows; confusion matrix and heatmap |
| Busy | positive = real occupancy >= 30% vs predicted >= 30% (accuracy, precision, recall, F1, TP / FP / FN / TN) |
| Empty | positive = real < 5% vs predicted < 5% (same scores) |
| MAE, median error, RMSE, R2, bias | average absolute miss, its median, root mean square miss, explained share of variation, mean predicted minus mean real (a positive bias = over-prediction) |
| Within 2 / 5 / 10 / 20 points | share of shows whose miss is at most N points |
| **Sure / Unsure / Wrong** | miss <= 5 / > 5 and <= 10 / > 10 points (editable). **A verdict on how close the prediction was, judged after the fact. It is not a confidence score; the model has none.** Broken down by history segment, by actual level and by evidence strength. |
| Evidence strength | Strong = film already at this cinema and last known day <= 7 days before the cutoff; Medium = older data for the pair, or the film is known only elsewhere; Weak = unknown film (cold start) |
| 10 worst misses | the largest errors with date, cinema, film, actual and predicted |
| Charts and table | predicted-vs-actual daily average, a scatter of single shows, the results table (first 1,000 rows) and a CSV of all rows |
| Latency | in-process compute time of single-query calls (p50, p95, mean, max ms; measured automatically, the button measures again) and rows per second of one batch call. The HTTP API adds network and JSON overhead. |

Zero-division convention: precision, recall and F1 are 0.0 when their denominator is 0. R2 is NaN when all real values are equal.
Scores depend on the class edges you pick; the classes are very uneven (most shows are under 10%), so accuracy flatters.

## How each part works

### The simulated hall (`simulator.py`)
For the main film on day `t` (age `a = days_since_open + t`): `base = peak * 0.5 ** (a / half_life)`; occupancy =
`clip(base * (weekend_mult on Saturday/Sunday) * (1 + Normal(0, noise)), 0, 100)`; with probability `p` a day is replaced by `Uniform(85, 100)`
(a surprise sell-out); rounded to 1 decimal. History and the forecast days' "truth" come from one timeline with a fixed seed. The history uses the
repo's snapshot schema (cinema 9901, film 9901, background film 9902; none exist in the real data). Real rows are never mixed in.

**Rolling forecast** (on by default, a checkbox under the planned shows). The model only reads rows dated 7 or more days before the day it predicts.
*On*: each forecast day is predicted from the simulated days up to 7 days before it, as when you add each real day to the data as it passes, so the line
keeps moving. *Off*: only the history exists, so after 7 days the model has nothing newer and the forecast goes **flat**. The same flatness shows in
the real tab's *Forecast* mode (no real day exists after 2018-11-04 to feed in). The first 7 days are identical either way.

### The random dataset (`random_data.py`)
Builds the cleaned real schema (record_id, film_code, cinema_code, total_sales, tickets_sold, tickets_out, show_time, occu_perc, ticket_price,
ticket_use, capacity, date, target_clipped) entirely from the parameters; the same settings and seed give the same data. Ids are cinema 3000+ and
film 5000+ (the real ones stop at 566 and 1589). Occupancy = cinema effect x film effect x pair effect x lifecycle (`0.5 ** (age / half-life)`) x
weekend factor x lognormal noise, scaled so the mean is the requested level, clipped to 0-100, with sell-out days at 85-100. *Match the real occupancy
distribution* re-shapes the occupancy by a rank-preserving quantile mapping onto the real occupancy quantiles (the only thing read from real data).
Running the model predicts every generated row dated at least 14 days after the first day (at most 30,000, a random sample by seed) from the generated rows
only, with the API's maths: features from rows dated <= D-7, leak check, model, clip. The app warns when the average occupancy is below 8% because
then the only "busy" shows are random sell-outs that nothing can predict.

### Model access (`model_access.py`)
`predict_queries` is the API's maths in one vectorised call (`build_features` on history dated <= D-7, `assert_no_leak`, model, clip to 0-100); results equal
the API's one-query-at-a-time values up to float rounding. `data_freshness` reports how old the information used for each date is ("Data age").

## Files

| File | Role |
|---|---|
| `studio.py` | Page setup and the four tabs (UI only; named `studio.py` so it is not confused with the API package `app/` in the repo root) |
| `tab_simulate.py`, `tab_real.py`, `tab_random.py`, `tab_about.py`, `ui_common.py` | One module per tab, plus shared widgets and charts |
| `metrics.py` | Pure scoring functions: bands, busy / empty, regression, Sure / Unsure / Wrong, evidence strength, latency |
| `metrics_view.py` | The results view (panel, charts, table, download) shared by all tabs |
| `random_data.py` | Random dataset generator, real-statistics helper, quantile mapping, `run_model_on_random` |
| `simulator.py` | Scenario dataclass, presets, `generate_history`, `generate_truth`, scoring |
| `model_access.py` | Loads params, snapshot and models from the repo root; `predict_queries`, `data_freshness` |
| `real_data.py` | Helpers for the real-hall tab (cinema list, forecast frame, backtest, holdout) |
| `requirements-app.txt`, `pytest.ini`, `.streamlit/config.toml`, `run_owner_app.bat` | Extra package, test config, Streamlit settings (usage statistics off), Windows launcher |
| `tests/` | 124 tests: `test_simulator.py`, `test_model_access.py`, `test_metrics.py`, `test_random_data.py`, `test_real_holdout.py`, and the headless UI tests `test_app.py`, `test_app_random.py` (Streamlit AppTest) |

## Limits (read before quoting a number)

- A simulated hall or a random dataset says how the model behaves under the settings you chose. It is not evidence about a real hall.
- Champion v1 on the real holdout: average miss 8.95 points per show (54% within 5, 72% within 10); weak on sudden sell-outs (60-100% full shows are
  under-predicted by about 20 points); good for averages (a cinema's month within 1.3 points, a day's average within 3.5). The improvement gate was not met.
- v2 was only 4.66% better on a check set (below the client's 10% rule), so v1 stays champion. v2 was fitted on data up to 2018-09-18, so a backtest of v2
  on earlier days is flattering and the app warns about it. v1 is a rule with nothing to memorise, so it has no "seen" and "unseen" days.
- v1 repeats the last known value, so it reacts about a week late to a sudden change and over-predicts a film that is fading fast.
- Latency is in-process, not over HTTP. Ticket price in the simulator is in rupees; the real data's currency is not stated.
