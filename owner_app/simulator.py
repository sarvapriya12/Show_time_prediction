"""Hall simulator for the Cinema Owner Studio (pure functions, no Streamlit, no model).

The owner describes a hall and a film. The simulator invents a daily occupancy history for that film (and,
optionally, a second "background" film at the same hall), plus the days that follow (the "truth"). The real model
only ever sees the history. The truth is drawn from the same generating process but is never given to the model.

Generating process for the main film, on day t (t = 0 is the first history day):

    age(t)   = days_since_open + t
    base(t)  = peak * 0.5 ** (age / half_life)
    occ(t)   = clip(base * (weekend_mult if Saturday/Sunday else 1) * (1 + Normal(0, noise)), 0, 100)
    surprise: with probability p per day the day is replaced by Uniform(85, 100)      (a sudden sell-out)
    occ is rounded to 1 decimal.

History and truth come from ONE timeline of history_days + forecast_days days made with independent random
streams per ingredient, so a given seed always gives the same hall, and changing the forecast length never
changes the history.

Ids: the simulated hall is cinema 9901, main film 9901, background film 9902. They are inside the API range
(1..10000), fit int16 like the snapshot, and do not collide with real codes (real maximum: cinema 566, film 1589).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

SIM_CINEMA = 9901
SIM_FILM = 9901
SIM_BG_FILM = 9902

HISTORY_COLUMNS = ["film_code", "cinema_code", "date", "occu_perc", "show_time", "capacity", "ticket_price"]
HISTORY_DTYPES = {"film_code": "int16", "cinema_code": "int16", "show_time": "int16", "date": "datetime64[us]",
                  "occu_perc": "float64", "capacity": "float64", "ticket_price": "float64"}

SURPRISE_RANGE = (85.0, 100.0)
SELL_OUT_LEVEL = 85.0          # a day at or above this is called a sell-out day
MISSED_BELOW = 70.0            # a sell-out day the model called below this is "missed"
BACKGROUND_LEVELS = {"Off": 0.0, "Low": 20.0, "Medium": 40.0, "High": 60.0}   # steady occupancy % of the 2nd film
DEFAULT_START = date(2018, 9, 3)       # a Monday; only the weekday pattern matters, not the calendar

# The controls a preset fills. Presets are illustrative shapes, not fitted to any real film.
PRESETS: dict[str, dict] = {
    "Blockbuster opening": dict(peak=85.0, half_life=21.0, weekend_mult=1.15, noise=0.10, surprise_prob=0.03,
                                days_since_open=0, background="Medium"),
    "Steady family film": dict(peak=45.0, half_life=60.0, weekend_mult=1.30, noise=0.08, surprise_prob=0.02,
                               days_since_open=7, background="Medium"),
    "Weak film": dict(peak=25.0, half_life=25.0, weekend_mult=1.20, noise=0.20, surprise_prob=0.0,
                      days_since_open=0, background="Medium"),
    "Festival week": dict(peak=55.0, half_life=40.0, weekend_mult=1.25, noise=0.15, surprise_prob=0.12,
                          days_since_open=14, background="High"),
    "Quiet month": dict(peak=12.0, half_life=100.0, weekend_mult=1.50, noise=0.15, surprise_prob=0.01,
                        days_since_open=30, background="Low"),
}
PRESET_NAMES = list(PRESETS) + ["Custom"]


@dataclass(frozen=True)
class Scenario:
    hall_name: str = "My hall"
    seats: int = 200
    shows_per_day: int = 3
    price: float = 200.0
    peak: float = 45.0
    half_life: float = 60.0
    weekend_mult: float = 1.30
    noise: float = 0.08
    surprise_prob: float = 0.02
    days_since_open: int = 7
    history_days: int = 45
    forecast_days: int = 14
    seed: int = 7
    background: str = "Medium"
    start_date: date = field(default=DEFAULT_START)


def scenario_from_preset(name: str, **overrides) -> Scenario:
    """A Scenario with the preset's film settings; `overrides` (seats, seed, ...) replace anything."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose one of {list(PRESETS)}")
    return Scenario(**{**PRESETS[name], **overrides})


def with_preset(sc: Scenario, name: str) -> Scenario:
    """Keep the hall, lengths, seed and background level of `sc`; take the film shape of the preset."""
    shape = {k: v for k, v in PRESETS[name].items() if k != "background"}
    return replace(sc, **shape)


def validate(sc: Scenario) -> list[str]:
    """Human-readable problems with a scenario (empty list = fine)."""
    problems = []
    if not 1 <= sc.seats <= 5000:
        problems.append("Seats per show must be between 1 and 5000.")
    if not 1 <= sc.shows_per_day <= 60:
        problems.append("Shows per day must be between 1 and 60.")
    if not sc.price > 0:
        problems.append("Ticket price must be above zero.")
    if not 0 <= sc.peak <= 100:
        problems.append("Peak occupancy must be between 0 and 100 percent.")
    if not sc.half_life > 0:
        problems.append("Half-life must be above zero days.")
    if not sc.weekend_mult > 0:
        problems.append("Weekend uplift must be above zero.")
    if not 0 <= sc.noise <= 1:
        problems.append("Noise must be between 0 and 1.")
    if not 0 <= sc.surprise_prob <= 1:
        problems.append("Surprise probability must be between 0 and 1.")
    if sc.days_since_open < 0:
        problems.append("Days since opening cannot be negative.")
    if not 1 <= sc.history_days <= 365:
        problems.append("History length must be between 1 and 365 days.")
    if not 1 <= sc.forecast_days <= 28:
        problems.append("Forecast length must be between 1 and 28 days (the model supports about a month).")
    if sc.background not in BACKGROUND_LEVELS:
        problems.append(f"Background level must be one of {list(BACKGROUND_LEVELS)}.")
    return problems


def _check(sc: Scenario) -> None:
    problems = validate(sc)
    if problems:
        raise ValueError(" ".join(problems))


def _streams(seed: int) -> list[np.random.Generator]:
    """Independent random streams: main noise, surprise flag, surprise level, background noise."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(4)]


def _dates(start: date, n: int) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), periods=n, freq="D")


def _occupancy(base: np.ndarray, is_weekend: np.ndarray, weekend_mult: float, noise_draw: np.ndarray, noise: float) -> np.ndarray:
    return np.clip(base * np.where(is_weekend, weekend_mult, 1.0) * (1.0 + noise * noise_draw), 0.0, 100.0)


def _timeline(sc: Scenario) -> pd.DataFrame:
    """Main film, history + forecast days: date, is_forecast, occu_perc, surprise."""
    _check(sc)
    n = sc.history_days + sc.forecast_days
    noise_rng, flag_rng, level_rng, _ = _streams(sc.seed)
    dates = _dates(sc.start_date, n)
    age = sc.days_since_open + np.arange(n)
    base = sc.peak * 0.5 ** (age / sc.half_life)
    weekend = dates.dayofweek.to_numpy() >= 5
    occ = _occupancy(base, weekend, sc.weekend_mult, noise_rng.standard_normal(n), sc.noise)
    surprise = flag_rng.random(n) < sc.surprise_prob
    jump = level_rng.uniform(*SURPRISE_RANGE, size=n)
    occ = np.where(surprise, jump, occ)
    return pd.DataFrame({"date": dates, "is_forecast": np.arange(n) >= sc.history_days,
                         "occu_perc": np.round(occ, 1), "surprise": surprise})


def _rows(dates, film: int, occ: np.ndarray, shows: int, sc: Scenario) -> pd.DataFrame:
    df = pd.DataFrame({
        "film_code": film, "cinema_code": SIM_CINEMA, "date": pd.DatetimeIndex(dates),
        "occu_perc": np.asarray(occ, dtype=float), "show_time": shows,
        "capacity": float(sc.seats * shows), "ticket_price": float(sc.price)})
    return df.astype(HISTORY_DTYPES)[HISTORY_COLUMNS].reset_index(drop=True)


def generate_history(sc: Scenario, include_forecast: bool = False) -> pd.DataFrame:
    """Simulated history in the repo's snapshot schema: the main film and (unless 'Off') the background film.

    With `include_forecast` the days of the forecast window are added too (their simulated truth). The model still only reads
    rows dated 7 or more days before each date it predicts, so for a forecast day D it sees the days up to D-7 and no later one:
    this is a rolling forecast, as when real days are added to the data as they pass.
    """
    tl = _timeline(sc)
    if not include_forecast:
        tl = tl[~tl["is_forecast"]]
    main = _rows(tl["date"], SIM_FILM, tl["occu_perc"].to_numpy(), sc.shows_per_day, sc)
    level = BACKGROUND_LEVELS[sc.background]
    if level <= 0:
        return main
    n = len(tl)
    dates = _dates(sc.start_date, n)
    bg_noise = _streams(sc.seed)[3].standard_normal(n)
    bg_occ = np.round(_occupancy(np.full(n, level), dates.dayofweek.to_numpy() >= 5, sc.weekend_mult, bg_noise, sc.noise), 1)
    bg = _rows(dates, SIM_BG_FILM, bg_occ, max(1, sc.shows_per_day // 2), sc)
    return pd.concat([main, bg], ignore_index=True).sort_values(["date", "film_code"], kind="stable").reset_index(drop=True)


def forecast_dates(sc: Scenario) -> pd.DatetimeIndex:
    return _dates(sc.start_date + timedelta(days=sc.history_days), sc.forecast_days)


def generate_truth(sc: Scenario) -> pd.DataFrame:
    """What actually happens on the forecast days (same process, never shown to the model): date, occu_perc, surprise."""
    tl = _timeline(sc)
    return tl[tl["is_forecast"]][["date", "occu_perc", "surprise"]].reset_index(drop=True)


def default_planned_shows(sc: Scenario, weekend_extra: bool = False) -> pd.DataFrame:
    """The forecast days with the usual shows per day (+1 on Saturday/Sunday when `weekend_extra`)."""
    dates = forecast_dates(sc)
    shows = sc.shows_per_day + (dates.dayofweek.to_numpy() >= 5).astype(int) * int(bool(weekend_extra))
    return pd.DataFrame({"date": dates, "planned_shows": np.minimum(shows, 60).astype(int)})


def queries_for(sc: Scenario, planned: pd.DataFrame) -> pd.DataFrame:
    """Model queries (cinema, film, date, planned_shows) for the forecast days."""
    return pd.DataFrame({"cinema_code": SIM_CINEMA, "film_code": float(SIM_FILM),
                         "date": pd.to_datetime(planned["date"]).to_numpy(),
                         "planned_shows": planned["planned_shows"].astype(int).to_numpy()})


def score_forecast(predicted, truth) -> dict:
    """MAE, share of days within 5 points and the sell-out count (truth >= 85) that the model called below 70."""
    p, t = np.asarray(predicted, dtype=float), np.asarray(truth, dtype=float)
    if len(p) != len(t) or len(p) == 0:
        raise ValueError("predicted and truth must be non-empty and the same length")
    err = np.abs(p - t)
    sell = t >= SELL_OUT_LEVEL
    return {"mae": float(err.mean()), "within5": float((err <= 5.0).mean()),
            "sell_out_days": int(sell.sum()), "missed_sell_outs": int((sell & (p < MISSED_BELOW)).sum())}


def scenario_dict(sc: Scenario) -> dict:
    return asdict(sc)
