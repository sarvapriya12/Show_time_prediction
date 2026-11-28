# Data Card: Cinema-Tickets (OpenML 43388)

Scope of this card: the real dataset used by the `real-data` branch. Every number below is taken from `notes/contract.md` (binding contract) or `reports/eda/profile.json` (EDA profile). Where a number is not in either file, the card says so.

## 1. Source and licence

- **Source:** OpenML dataset 43388 "Cinema-Tickets". Real cinema ticket sales for about 8 months of 2018 (data dates 2018-02-21 to 2018-11-04). Film and cinema locations are encoded as integer codes and anonymised.
- **Licence:** CC BY-NC-SA 4.0. Attribution is required, commercial use is not permitted, and derivatives must be shared under the same licence.
- **Original file:** ARFF, md5 `ebe90e23ae5f34ad9322974c61a7d3e1` (OpenML `md5_checksum`).
- **Size:** 142,524 rows, 14 columns.
- **Ingest:** `src/showtime/ingest.py`, configured by the `ingest:` block in `params.yaml`. The canonical file is `data/raw/cinema_tickets.parquet`.
- **Versioning:** tracked with DVC as `data/raw/cinema_tickets.parquet.dvc`.
- **Not given by the source:** the country, the currency and the column definitions are not stated by OpenML. The column meanings in section 3 were **inferred from the data** (evidence in `reports/eda/profile.json`). The profile reports that all prices are in one local-currency unit; the currency itself is unknown.

## 2. What one row is

One row = one **film_code x cinema_code x date** with daily totals over all showings of that film in that cinema on that day (`profile.json` `decisions_proposed.grain`). The key is unique after exact-duplicate removal.

Target formula (from `contract.md`, rounded to 2 decimals in the source):

```
occu_perc = tickets_sold * 100 / (seats_per_show * show_time)
```

`show_time` is the **number of showings** that day for that film in that cinema (an integer, 1..60), not a time of day. `seats_per_show` is not a column; it is a per-cinema estimate (see section 3).

## 3. Columns

"Known 7 days ahead" asks whether the value is available for a row dated D when the prediction is made at D-7. Role: target, feature source (used only through lagged/history aggregates or as a request field), or leak (never a model input).

| Column | Meaning (as inferred) | Known at prediction time 7 days ahead? | Role |
|---|---|---|---|
| `film_code` | Integer code of the film (48 distinct). | yes (identity) | feature source; the raw id is never a model input (leak list) |
| `cinema_code` | Integer code of the cinema (246 distinct). | yes (identity) | feature source; the raw id is never a model input (leak list) |
| `date` | Day of the row. | yes | feature source (calendar of D, history cutoff) |
| `show_time` | Number of showings that day for that film in that cinema (count, 1..60; 94% of rows <= 8). | yes, only if the exhibitor's schedule 7 days ahead is known; the contract exposes it as the request field `planned_shows` | feature (planned input), reported with and without |
| `tickets_sold` | Gross tickets sold that day. Numerator of the target. | no (post-event) | leak |
| `tickets_out` | Returned / cancelled tickets that day (0 in 95.7% of rows). | no (post-event) | leak |
| `ticket_use` | Net tickets = `tickets_sold - tickets_out` (100% of rows); negative in 61 rows. | no (post-event) | leak |
| `total_sales` | Revenue that day; equals `tickets_sold x ticket_price` (94.0% exact, 100% within 1 unit). | no (post-event) | leak |
| `capacity` | Seats available in the day's shows. Equals `tickets_sold*100/occu_perc` in 100% of rows, so it is **derived from the target**. Sentinel -2 in 54 rows. | no. Only lagged per-cinema aggregates (`cin_seats_per_show`, built from rows dated <= c) are allowed | leak (raw); lagged aggregate only |
| `ticket_price` | Average realised price that day. **POST-EVENT:** it equals `total_sales / tickets_sold` in 100% of rows. | no. Only a lagged per-cinema median (`cin_price_med_28d`, dated <= c) is allowed | leak (raw); lagged aggregate only |
| `occu_perc` | Occupancy in percent, the target (see section 2). Clipped to [0, 100] for modelling. | no (it is the label) | target; past values enter only as lagged history |
| `month` | Month of `date`. | derivable from date | leak (dropped) |
| `quarter` | Quarter of `date`. | derivable from date | leak (dropped) |
| `day` | Day of the month (not day of week; verified against `date`). | derivable from date | leak (dropped) |

Note on the post-event columns: `ticket_price` is post-event (equals `total_sales/tickets_sold` in 100% of rows), and `capacity` is exactly `tickets_sold*100/occu_perc`, so both are functions of the target and must not enter X directly. The only allowed use is a lagged aggregate built from rows dated <= D-7.

`seats_per_show` is an estimate, not a column: per cinema, the mode of `round(capacity/show_time)` over rows with `occu_perc >= 5`, built only from rows dated <= c (`cin_seats_per_show`). The profile gives it for 241 cinemas; 53.0% of rows are within 2% of their cinema estimate.

## 4. Data problems and cleaning

Counts are from `contract.md` (verified counts) and `profile.json`. The rules are applied **in this order**:

| Step | Problem found | Count | Rule applied | Rows after step |
|---|---|---|---|---|
| 0 | Raw file | - | - | 142,524 |
| 1 | Exact duplicate rows (all duplicates on the key are exact copies; 212 rows involved, 106 extra copies, all in March, 106 of them film 1484) | 106 extra | Drop exact duplicates, keep first | 142,418 |
| 2 | Missing target `occu_perc` (`capacity` missing in the same rows; `tickets_sold` >= 1 in all of them) | 125 | Drop rows with missing target | 142,295 (contract; see note) |
| 3 | Sentinel: `capacity == -2` with `occu_perc == 0` while `tickets_sold > 0` (median 31 tickets). 53 of the 54 rows are cinema 557, 2018-08-28..2018-11-03: a reporting outage | 54 | Drop rows where `occu_perc == 0` AND `capacity == -2` | 142,241 |
| 4 | `occu_perc > 100` (genuine small over-sales in 16 cinemas; max 147.5; 88% are <= 110) | 164 | Clip `occu_perc` to [0, 100]; keep a boolean `target_clipped`. No rows dropped | 142,241 |
| 5 | `month`, `quarter`, `day` derivable from `date` | 3 columns | Rebuild `date` as datetime; drop the three columns | 142,241 |
| 6 | Negative `ticket_use` (returns exceed that day's sales; min -219) | 61 | Keep; report only | 142,241 |

Final cleaned rows: **142,241** (contract, step 3 count). After cleaning the contract requires: key (film_code, cinema_code, date) unique; `show_time` an integer in [1, 60]; codes positive integers; target in [0, 100].

Note on step 2: the profile's `clean_rows` is 142,295, which is the count after dedup and missing-target removal only. The contract's 142,295 matches it.

Other findings (kept, no rule needed):
- **Fixed-price runs are real pricing, not errors.** `ticket_price` repeats the same value for long runs (for example 168 runs of 14+ days across 55 cinemas, such as cinema 277 at 80,000 for 74 days). `occu_perc` has no such runs except cinema 557, the outage above.
- 23 calendar days inside the range have no rows (for example 2018-02-22, 2018-02-24..2018-03-13, 2018-06-04, 2018-06-06, 2018-09-19, 2018-09-20). The data is not a complete daily calendar.
- Price oddities: no unit mix-up between cinemas (cinema medians span 17,860..150,000; 0 cinemas are 10x off the typical cinema).
- Sentinel scan: no 999/9999-style placeholders found; `tickets_out == 0` is genuine (no returns).

## 5. Splits and feature history

Split A (by date), from `profile.json` `splits.A` and `contract.md`:

| Split | Dates | Rows after full cleaning | Rows before step 3 (profile) |
|---|---|---|---|
| train | date <= 2018-08-31 | 105,456 | 105,459 |
| later | 2018-09-01 .. 2018-09-30 | 14,660 | 14,664 |
| holdout | 2018-10-01 .. 2018-11-04 | 22,125 | 22,172 |

The cleaned counts (measured by running the cleaning steps on the parquet) sum to 142,241. The profile counts sum to 142,295 because they are taken before the 54 sentinel rows are removed. The 142,295 figure is right: 142,524 minus 106 duplicates minus the missing-target rows, where 2 of the 125 missing-target rows are also duplicate copies.

Rules:
- **Feature history** = all cleaned rows dated <= c, where c = D - 7 days (horizon 7), whatever split they belong to. This is what production would have seen. The split decides only which rows supply **labels**.
- v1 trains on train labels only. v2 trains on train plus the first 70% of `later` rows by date. Comparison is on the last 30% of `later` (about Sep 22-30).
- Also logged: `mae_v2_embargo` (v2 trained only on later rows dated <= eval start - 7 days). The decision uses the literal rule.
- Promotion rule: MAE(v2) <= 0.9 x MAE(v1) AND the lower bound of the date-block bootstrap 95% CI of the gain is > 0. The bootstrap resamples whole dates.
- Cross-validation: 3 expanding folds on train, validating on June, July and August, with a 7-day label embargo.
- Holdout is used once, for the final gate.

## 6. Cold start

- 81.7% of holdout rows (14 films) belong to films **not present in the train labels** (`profile.json` `splits.A.cold_start_film_share_of_holdout_rows` = 0.8174). Against train plus later labels the unseen share drops to 37.0% (`cold_start_film_share_of_holdout_rows_vs_train_plus_later` = 0.3704).
- The reason to build features from history is that the history is not limited to train labels. With lags built from all rows dated <= D-7, the **film x cinema lag coverage is 76.7%** of holdout rows (`baselines.A...rolling_history...coverage_share_rows_with_lag` = 0.7668), and the **cinema lag coverage is 99.9%** (`coverage_cinema_lag_share` = 0.9986).
- Cold cinemas are rare: 1.5% of holdout rows (7 cinemas). The profile reports a cold film x cinema pair share of 87.4% of holdout rows (`cold_start_film_cinema_pair_share_of_holdout_rows` = 0.8744; its exact definition is not spelled out in the profile).
- Modelling consequence: cold start is the normal case for this holdout, not an edge case. Missing lags must be encoded as NaN plus `film_is_new` / `hist_segment` (`cold_film`, `warm_film_cold_pair`, `warm_pair`). LightGBM and HistGB use NaN natively; Ridge uses median imputation with missing indicators. Results must be reported by `hist_segment`, and the candidate must not be worse than baseline E on `cold_film`.

## 7. Baselines (split A, holdout MAE, from `profile.json` `baselines.A`)

Target to beat: baseline E, MAE 8.944 on holdout.

| Baseline | Holdout MAE | Coverage / note |
|---|---|---|
| Global train median (value 11.49) | 15.40 | |
| Per-cinema train median | 12.54 | 1.5% of rows have an unseen cinema |
| Per-film train median | 15.25 | 81.7% of rows have an unseen film |
| Same film x cinema lag-7, train-only history (fallback: per-cinema train median) | 12.70 | 12.6% coverage |
| Same film x cinema lag-7, rolling history (all rows dated <= D-7) (fallback: per-cinema train median) | 9.448 (about 9.45) | 76.7% coverage |
| Baseline E, train-only history: film x cinema lag-7, then cinema-day mean | 13.85 | cinema lag coverage 98.5% |
| **Baseline E, rolling history: film x cinema lag-7, then cinema-day mean (target to beat)** | **8.944** | cinema lag coverage 99.9% |
| Oracle constant (best possible constant) | 15.345 | reference only |

Holdout target: median 10.0, mean 19.49, std 22.28 (`profile.json` `baselines.A`).

## 8. Limitations and ethics

- **One year only.** The data covers 2018 (about 8 months, 2018-02-21 to 2018-11-04). Seasonality beyond that is not observable, and the 2018 film mix will not match later years.
- **Anonymised.** Film and cinema codes are integers with no names, locations, or chain information. Results cannot be linked to real venues or films without outside data.
- **No film metadata.** No genre, cast, rating, release date, or distributor. `film_age_days` is censored for films already running on 2018-02-21.
- **No holiday calendar.** Public holidays and school holidays are not in the data and are not added.
- **Possible reporting outages.** Cinema 557 shows an outage pattern (sentinel rows, 2018-08-28..2018-11-03; occupancy 0 for 15 days from 2018-09-29). Other cinemas may have unreported gaps; 23 calendar days have no rows at all.
- **Over-sales and seat estimates.** `occu_perc > 100` comes from an estimated seat count per show (see section 3), so the target itself carries estimation error (the profile reports that reconstructing occupancy from tickets and estimated seats gives MAE 15.49 against `occu_perc`).
- **Licence.** CC BY-NC-SA 4.0 restricts use to non-commercial purposes, requires attribution to OpenML dataset 43388, and requires that derived data be shared under the same licence. Any commercial deployment of models trained on this data needs a different licence or a different dataset.
- **Personal data.** None is expected: the data holds cinema-level and film-level sales totals, with codes instead of names. Do not try to re-identify cinemas or films.
