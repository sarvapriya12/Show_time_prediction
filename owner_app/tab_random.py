"""Tab 3: Random dataset lab. Invent a whole random cinema dataset from parameters, run the model on it, score it."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import metrics_view as MV
import model_access as M
import random_data as RD
import ui_common as U

SPEC_DEFAULTS = asdict(RD.RandomDatasetSpec())
KEY = "rnd_"
CAP_ROWS = 30_000
WARMUP = 14
LOW_MEAN = 8.0      # below this average occupancy the "busy" shows are almost only random sell-outs

HELP = {
    "n_cinemas": "How many cinemas to invent (1 to 300).",
    "n_films": "How many films to invent (1 to 60). Films come and go over the period.",
    "n_days": "Length of the period in days (30 to 300).",
    "start_date": "First day of the invented period.",
    "seed": "The same seed and settings always give the same dataset. Change it for a different random draw.",
    "films_per_cinema_day": "Average number of different films a cinema shows on a day. Cannot exceed the number of films.",
    "shows_mean": "Average number of shows per day for one film at one cinema (whole shows, at least 1, up to 60).",
    "seats_median": "Typical seats per show; each cinema gets its own fixed size around this.",
    "seats_spread": "How different cinema sizes are (0 = all the same; 0.5 = typical; a log-scale spread).",
    "price_median": "Typical ticket price (an unnamed local currency, like the real data).",
    "price_spread": "How different cinema ticket prices are (0 = all the same).",
    "mean_occupancy": "Target average occupancy in percent over the whole dataset (the real data averages about 20).",
    "cinema_spread": "How much more popular some cinemas are than others (0 = all alike).",
    "film_spread": "How much more popular some films are than others (0 = all alike).",
    "half_life": "Days for a film's audience to halve after release.",
    "weekend_uplift": "Multiplier for Saturday and Sunday (1 = no difference).",
    "noise": "Random day-to-day wobble around the pattern (0 = none; 0.35 is a lot like real shows).",
    "sellout_prob": "Chance that a show-day jumps to a sudden sell-out (85 to 100 percent). These jumps cannot be predicted from the "
                    "past, so they pull the scores down; 0 = none (the default 0.02 is about the real rate of sell-outs).",
    "match_real": "Re-shape the occupancy so its histogram matches the real data's (rank-preserving: the busiest generated shows stay "
                  "the busiest). The structure stays random and no real row is used; only the real occupancy quantiles are read. "
                  "With this on, the mean-level and sell-out settings only change who ranks high or low.",
}


@st.cache_resource(show_spinner=False)
def real_stats() -> dict:
    return RD.real_statistics(U.snapshot()[0])


@st.cache_resource(show_spinner=False)
def real_reference() -> np.ndarray:
    return RD.real_quantile_reference(U.snapshot()[0]["occu_perc"].to_numpy())


def _init_state() -> None:
    for k, v in SPEC_DEFAULTS.items():
        st.session_state.setdefault(KEY + k, v)
    st.session_state.setdefault("rnd_warmup", WARMUP)
    st.session_state.setdefault("rnd_max_rows", CAP_ROWS)


def _fill_from_real() -> None:
    """on_click: put values estimated from the real snapshot into the controls (sizes are left as they are)."""
    for k, v in RD.fill_values_from_real(real_stats()).items():
        st.session_state[KEY + k] = int(v) if k in RD.INT_FIELDS else float(v)
    st.session_state["rnd_filled"] = True


def spec_from_state() -> RD.RandomDatasetSpec:
    ss = st.session_state
    vals = {k: ss[KEY + k] for k in SPEC_DEFAULTS}
    for k in RD.INT_FIELDS + ("seed",):
        vals[k] = int(vals[k])
    if isinstance(vals["start_date"], pd.Timestamp):
        vals["start_date"] = vals["start_date"].date()
    return RD.RandomDatasetSpec(**vals)


def _num(label, name, step, fmt=None, minv=None, maxv=None, container=None):
    lo, hi = RD.RANGES.get(name, (minv, maxv))
    is_int = name in RD.INT_FIELDS
    c = container or st
    c.number_input(label, min_value=int(lo) if is_int else float(lo), max_value=int(hi) if is_int else float(hi),
                   step=int(step) if is_int else float(step), format=fmt, key=KEY + name, help=HELP[name])


def _form() -> list[str]:
    """Seven controls and one button. Everything else is fixed to typical real-life values (see Advanced settings)."""
    st.markdown("**1. Pick a size and press the button.** All other settings are already at typical real-life values.")
    c = st.columns(7)
    with c[0]:
        _num("Cinemas", "n_cinemas", 5, "%d")
    with c[1]:
        _num("Films", "n_films", 1, "%d")
    with c[2]:
        _num("Days", "n_days", 10, "%d")
    with c[3]:
        _num("How full the halls are on average (%)", "mean_occupancy", 1, "%.1f")
    with c[4]:
        _num("How unpredictable the days are", "noise", 0.05, "%.2f")
    with c[5]:
        _num("Surprise sell-outs (chance per show-day)", "sellout_prob", 0.005, "%.3f")
    with c[6]:
        st.number_input("Seed", min_value=0, max_value=2 ** 32 - 1, step=1, key=KEY + "seed", help=HELP["seed"])
    if st.session_state[KEY + "mean_occupancy"] < LOW_MEAN:
        st.warning(f"With an average below {LOW_MEAN:g}% almost every show is nearly empty, so the 'busy' scores rest on a few random "
                   "sell-outs that no model can see coming. Expect poor busy precision, recall and F1, and a low R2 (real halls average about 20%).",
                   icon=":material/info:")
    with st.expander("Advanced settings (optional: leave them alone for a realistic hall)", expanded=False):
        a = st.columns(4)
        with a[0]:
            st.caption("Halls and shows")
            _num("Films per cinema per day", "films_per_cinema_day", 0.5, "%.1f")
            _num("Shows per day per film (mean)", "shows_mean", 0.5, "%.1f")
            _num("Seats per show (median)", "seats_median", 10, "%.0f")
            _num("Seats spread between cinemas", "seats_spread", 0.05, "%.2f")
        with a[1]:
            st.caption("Prices")
            _num("Ticket price (median)", "price_median", 1000, "%.0f")
            _num("Price spread between cinemas", "price_spread", 0.05, "%.2f")
            st.date_input("Start date", key=KEY + "start_date", help=HELP["start_date"], min_value=date(2000, 1, 1), max_value=date(2100, 1, 1))
        with a[2]:
            st.caption("Occupancy behaviour")
            _num("Cinema popularity spread", "cinema_spread", 0.05, "%.2f")
            _num("Film popularity spread", "film_spread", 0.05, "%.2f")
            _num("Film half-life (days)", "half_life", 5, "%.0f")
            _num("Weekend uplift (x)", "weekend_uplift", 0.05, "%.2f")
        with a[3]:
            st.caption("Realism and scoring")
            st.toggle("Match the real occupancy distribution", key=KEY + "match_real", help=HELP["match_real"])
            st.number_input("Warm-up days", 7, 120, key="rnd_warmup", help="The first days of the dataset are only history; rows from this many "
                                                                          "days after the first day on are predicted.")
            st.number_input("Most shows to score", 1000, 200_000, step=1000, key="rnd_max_rows",
                            help="If more rows qualify, a random sample (by the seed) is scored. Scoring 30,000 rows takes about 20-40 seconds.")
        st.button("Fill from real data statistics", key="rnd_btn_fill", on_click=_fill_from_real,
                  help="Sets the hall, price and behaviour controls to values estimated from the real 2018 data (sizes stay as they are).")
    if st.session_state.pop("rnd_filled", False):
        st.success("Controls filled from the real data's statistics. Press the button to build a dataset with them.")
    models = U.model_selector("rnd_model", label="Model to run")
    st.button("Generate dataset and run the model", key="rnd_btn_generate", type="primary")
    return models


def _histogram(df: pd.DataFrame, match_real: bool) -> alt.Chart:
    bins = np.arange(0, 105, 5)
    series = {"Generated": df["occu_perc"].to_numpy()}
    if match_real:
        series["Real data (for comparison)"] = U.snapshot()[0]["occu_perc"].to_numpy()
    parts = []
    for name, v in series.items():
        h, _ = np.histogram(np.clip(v, 0, 99.999), bins=bins)
        parts.append(pd.DataFrame({"bin": bins[:-1], "share": h / max(len(v), 1), "series": name}))
    data = pd.concat(parts, ignore_index=True)
    base = alt.Chart(data).encode(x=alt.X("bin:Q", title="Occupancy (%), bins of 5 points", scale=alt.Scale(domain=[0, 100])),
                                  y=alt.Y("share:Q", title="Share of shows", axis=alt.Axis(format="%")),
                                  color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom"),
                                                  scale=alt.Scale(domain=list(series), range=["#1b6ca8", "#e07b00"][:len(series)])))
    return (base.mark_bar(opacity=0.55, size=9) if len(series) == 1 else base.mark_line(point=True, interpolate="step-after")).properties(height=260)


def _show_dataset(df: pd.DataFrame, spec: RD.RandomDatasetSpec) -> None:
    st.markdown("**2. The random dataset**")
    st.caption("This data is random and synthetic: no real row is in it. How good the model looks on it tells you how it behaves "
               "under these parameters, not how it will behave on real halls.")
    s = RD.summarize_dataset(df)
    c = st.columns(6)
    c[0].metric("Rows", f"{s['rows']:,}")
    c[1].metric("Cinemas / films", f"{s['cinemas']} / {s['films']}")
    c[2].metric("Days", f"{s['days']}")
    c[3].metric("Mean occupancy", U.pct(s["mean_occupancy"]))
    c[4].metric("Median occupancy", U.pct(s["median_occupancy"]))
    c[5].metric("Sell-out shows (85%+)", f"{s['sellout_share'] * 100:.1f}%")
    fpd = df.groupby(["cinema_code", "date"])["film_code"].nunique().mean()
    st.caption(f"Shape {df.shape[0]:,} rows x {df.shape[1]} columns ({', '.join(df.columns)}). Average films per cinema per day achieved: "
               f"{fpd:.2f} (asked {spec.films_per_cinema_day:g}). Dates {s['first_date']:%Y-%m-%d} to {s['last_date']:%Y-%m-%d}.")
    st.download_button("Download the dataset (CSV)", RD.to_csv_bytes(df), file_name=f"random_cinema_dataset_seed{spec.seed}.csv",
                       mime="text/csv", key="rnd_dl_data")
    with st.expander("Look at the generated rows and the occupancy histogram", expanded=False):
        st.dataframe(df.head(20), hide_index=True, width="stretch",
                     column_config={"date": st.column_config.DateColumn("date", format="YYYY-MM-DD"),
                                    "occu_perc": st.column_config.NumberColumn(format="%.1f"),
                                    "capacity": st.column_config.NumberColumn(format="%.1f"),
                                    "ticket_price": st.column_config.NumberColumn(format="%.2f")})
        U.show_chart(_histogram(df, spec.match_real))
        st.caption("Histogram of occupancy" + (": generated against the real data (the real one is shown for comparison only)." if spec.match_real
                                              else ". Turn on 'Match the real occupancy distribution' (Advanced settings) to reshape it like the real one."))


@st.cache_data(show_spinner="Running the model on the random dataset ...")
def _run_cached(spec_json: str, model_name: str, warmup: int, max_rows: int) -> pd.DataFrame:
    spec = RD.spec_from_dict({**json.loads(spec_json), "start_date": date.fromisoformat(json.loads(spec_json)["start_date"])})
    df = RD.generate_random_dataset(spec, real_reference() if spec.match_real else None)
    return RD.run_model_on_random(df, model_name, warmup_days=warmup, max_rows=max_rows, seed=spec.seed)


def _spec_json(spec: RD.RandomDatasetSpec) -> str:
    d = asdict(spec)
    d["start_date"] = pd.Timestamp(spec.start_date).strftime("%Y-%m-%d")
    return json.dumps(d, sort_keys=True)


def _results_section(spec: RD.RandomDatasetSpec, df: pd.DataFrame) -> None:
    results: dict = st.session_state.get("rnd_results") or {}
    if not results:
        return
    models = [m for m in (M.V1, M.V2) if m in results]
    st.markdown("**3. How the model did on this random dataset**")
    st.caption("Reminder: random, synthetic data. These scores describe the model under the parameters above, not on real halls.")
    a = results[models[0]].attrs
    if a.get("capped"):
        st.info(f"The dataset has {a['n_eligible']:,} rows old enough to predict (after a {st.session_state['rnd_warmup']}-day warm-up); a random "
                f"sample of {a['n_evaluated']:,} was scored (limit {st.session_state['rnd_max_rows']:,}, set by the seed). Raise the limit "
                "in Advanced settings to score more.")
    else:
        st.caption(f"{a['n_evaluated']:,} shows scored: every row dated at least {st.session_state['rnd_warmup']} days after the first day. "
                   "History = the generated rows only; each prediction uses only rows dated 7 or more days before its date.")
    MV.render_results({m: results[m] for m in models}, "rnd", RD.history_frame(df), f"random_results_seed{spec.seed}")


def render() -> None:
    _init_state()
    st.subheader("Random dataset lab")
    st.info("Invent a complete random cinema dataset, let the model predict it from its own history, and score the result. "
            "Everything here is synthetic: no real row is used or mixed in.")
    models = _form()
    ss = st.session_state
    if ss.get("rnd_btn_generate"):
        spec = spec_from_state()
        problems = RD.validate_spec(spec)
        if problems:
            for p in problems:
                st.error(p)
        else:
            try:
                df = RD.generate_random_dataset(spec, real_reference() if spec.match_real else None)
            except Exception as exc:
                st.error(f"The dataset could not be generated: {exc}")
            else:
                ss["rnd_data"], ss["rnd_spec"] = df, spec
                ss["rnd_results"] = {}
                for k in [k for k in ss if str(k).endswith("_latency") and str(k).startswith("rnd_")]:
                    del ss[k]
    df, spec = ss.get("rnd_data"), ss.get("rnd_spec")
    if df is None:
        st.caption("Press the button to start. The defaults make about 14,000 rows in a second; scoring them takes a few seconds.")
        return
    _show_dataset(df, spec)
    if ss["rnd_warmup"] >= spec.n_days:
        st.error("The warm-up is as long as the dataset, so nothing is left to predict. Use a shorter warm-up (Advanced settings) or more days.")
        return
    try:
        ss["rnd_results"] = {m: _run_cached(_spec_json(spec), m, int(ss["rnd_warmup"]), int(ss["rnd_max_rows"])) for m in models}
    except Exception as exc:
        st.error(f"The model could not be run on this dataset: {exc}")
        return
    _results_section(spec, df)
