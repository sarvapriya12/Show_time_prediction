"""Tab 2: a real hall from the 2018 data: forecast the next 28 days, or backtest a past range against what happened."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import metrics_view as MV
import model_access as M
import real_data as R
import ui_common as U


@st.cache_resource(show_spinner=False)
def cinemas() -> pd.DataFrame:
    return R.cinema_table(U.snapshot()[0])


@st.cache_data(show_spinner="Predicting every show in the range ...")
def backtest_cached(cinema: int, start: str, end: str, model_name: str) -> pd.DataFrame:
    return R.backtest(U.snapshot()[0], cinema, start, end, model_name)


def _asof() -> pd.Timestamp:
    return pd.Timestamp(U.snapshot()[1]["snapshot_asof"])


def _forecast(history: pd.DataFrame, cinema: int, models: list[str], asof: pd.Timestamp) -> None:
    films = R.films_for_cinema(history, cinema)
    options = [None] + [int(f) for f in films.index]

    def label(f) -> str:
        if f is None:
            return "New film / none (cold start)"
        r = films.loc[f]
        return f"Film {f} (last shown {r['last_day']:%d %b %Y}, {int(r['days'])} days)"

    film = st.selectbox("Film", options, index=1 if len(options) > 1 else 0, format_func=label, key=f"real_film_{cinema}",
                        help="Pick a film this cinema has shown, or 'new film / none' to see what the model says for a "
                             "film it has never seen (a cold start).")
    dates = pd.date_range(asof + pd.Timedelta(days=1), periods=R.FORECAST_DAYS, freq="D")
    usual = R.usual_shows(history, cinema, film, asof)
    base = pd.DataFrame({"date": dates, "planned_shows": usual})
    st.markdown(f"**Planned shows per day** (editable; default = the usual {usual})")
    planned = st.data_editor(base, key=f"real_plan_{cinema}_{film}", hide_index=True, width="stretch", disabled=["date"],
                             column_config={"date": st.column_config.DateColumn("Date", format="ddd D MMM YYYY"),
                                            "planned_shows": st.column_config.NumberColumn("Planned shows", min_value=1,
                                                                                          max_value=60, step=1)})
    v = pd.to_numeric(planned["planned_shows"], errors="coerce")
    if v.isna().any() or ((v < 1) | (v > 60)).any() or (v % 1 != 0).any():
        st.error("Planned shows must be whole numbers from 1 to 60 on every day.")
        return
    queries = R.forecast_frame(cinema, film, planned)
    preds = {m: M.predict_queries(history, queries, m) for m in models}
    fresh = M.data_freshness(history, dates, cinema=cinema)
    first = preds[models[0]]
    if film is None or first["cold_start"].any():
        st.warning("Cold start: the model has no history of this film at the cutoff, so it falls back to the cinema's own "
                   "recent level. Expect a wider miss.")
    st.info(f"The data ends on {asof:%d %b %Y}. The model uses history up to 7 days before each date, so from "
            f"{(asof + pd.Timedelta(days=8)):%d %b} on the forecast rests on older information (see 'Data age').")

    parts = []
    recent = history[(history["cinema_code"] == cinema) & (history["date"] > asof - pd.Timedelta(days=60))]
    if film is not None and (recent["film_code"] == film).any():
        a = recent[recent["film_code"] == film].groupby("date")["occu_perc"].mean()
    else:
        a = recent.groupby("date")["occu_perc"].mean()
    parts.append(pd.DataFrame({"date": a.index, "series": "Actual", "value": a.to_numpy()}))
    for m in models:
        parts.append(pd.DataFrame({"date": dates, "series": U.series_label(m), "value": preds[m]["prediction"].to_numpy()}))
    st.caption("Actual line: the selected film at this cinema when it was shown recently, otherwise the cinema's daily average.")
    U.show_chart(U.occupancy_chart(pd.concat(parts, ignore_index=True), forecast_start=dates[0]))

    seats = R.seats_per_show(history, cinema, asof)
    table = pd.DataFrame({"Date": dates.date, "Weekday": dates.day_name(), "Planned shows": v.astype(int).to_numpy()})
    for m in models:
        table[f"Predicted occupancy % ({m})"] = preds[m]["prediction"].to_numpy()
    table["Expected tickets"] = first["prediction"].to_numpy() / 100.0 * seats * v.to_numpy()
    table["History segment"] = first["hist_segment"].to_numpy()
    table["Cold start"] = first["cold_start"].map({True: "yes", False: "no"}).to_numpy()
    table["Data age (days)"] = fresh["age_days"].to_numpy()
    c = st.columns(3)
    c[0].metric("Average predicted occupancy", U.pct(float(first["prediction"].mean())))
    c[1].metric("Estimated seats per show", f"{seats:.0f}" if seats == seats else "n/a",
                help="Median seats per show at this cinema over its last 8 weeks, from the data.")
    c[2].metric("Expected tickets (first model, 28 days)", f"{table['Expected tickets'].sum():,.0f}")
    cfg = {col: st.column_config.NumberColumn(format="%.1f") for col in table.columns if "%" in col}
    cfg["Expected tickets"] = st.column_config.NumberColumn(format="%.0f")
    cfg["Data age (days)"] = st.column_config.NumberColumn(format="%.0f")
    st.dataframe(table, hide_index=True, width="stretch", column_config=cfg)
    st.caption("These dates are after the end of the data, so there is no actual to compare with. Use Backtest to see how "
               "the model did on days that already happened.")


def _backtest(history: pd.DataFrame, cinema: int, models: list[str], asof: pd.Timestamp) -> None:
    first_day = pd.Timestamp(history["date"].min())
    default = (max((asof - pd.Timedelta(days=20)).date(), first_day.date()), asof.date())
    rng = st.date_input("Date range to test (the model predicts each day from history up to 7 days earlier)", default,
                        min_value=first_day.date(), max_value=asof.date(), key=f"real_range_{cinema}")
    if not isinstance(rng, (tuple, list)) or len(rng) != 2:
        st.info("Pick both a start and an end date.")
        return
    start, end = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
    problems = R.validate_range(start, end, first_day, asof)
    for p in problems:
        st.error(p)
    if problems:
        return
    if M.V2 in models and start <= M.V2_LAST_FIT_DAY:
        st.warning(f"v2 was fitted on data up to {M.V2_LAST_FIT_DAY:%d %b %Y}, so on earlier days it is partly marked on days it "
                   "has already seen and looks better than it really is. 21 Sep 2018 onward is a fair test for v2. "
                   "v1 is a rule with nothing to memorise, so it is fair on any dates.")
    results = {m: backtest_cached(int(cinema), f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}", m) for m in models}
    if all(r.empty for r in results.values()):
        st.info("This cinema has no rows in that range. Try another range.")
        return
    st.caption("One cinema over a short range is a small sample: read the scores as rough. The button at the bottom of this tab "
               "scores every real show of 1 Oct - 4 Nov 2018.")
    MV.render_results({m: R.panel_frame(results[m]) for m in models}, "rbt", history, f"real_backtest_cinema{cinema}")


def _holdout(history: pd.DataFrame, models: list[str]) -> None:
    st.divider()
    st.markdown("### The whole real holdout")
    st.caption("Every real show from 1 Oct to 4 Nov 2018 (all cinemas, about 22,000 shows), each predicted from history dated 7 or more days "
               "earlier, in one vectorised call. This is the project's own test period; the champion v1 scores an average miss of 8.95 points here. "
               "v2 was fitted on data up to 18 Sep 2018, so this period is a fair test for it too. It takes about half a minute the first time.")
    if st.button("Evaluate on the full real holdout (1 Oct-4 Nov 2018, all shows)", key="btn_holdout"):
        with st.spinner("Predicting every show of the holdout ..."):
            st.session_state["real_ho"] = {m: R.holdout_eval_cached(m) for m in models}
            for m in models:
                st.session_state.pop(f"rho_{m}_latency", None)
    res = st.session_state.get("real_ho")
    if not res:
        return
    MV.render_results(res, "rho", history, "real_holdout")


def render() -> None:
    history, meta = U.snapshot()
    asof = _asof()
    st.subheader("A real hall from the data")
    st.info("Real cinema data from 2018 (OpenML 43388, anonymised codes, a country and currency the source does not state). "
            f"Data ends on {asof:%d %b %Y}.")
    models = U.model_selector("model_real")
    table = cinemas()
    c1, c2 = st.columns([2, 1])
    cinema = c1.selectbox("Cinema", list(table.index), key="real_cinema", format_func=lambda c: (
        f"Cinema {c} ({int(table.loc[c, 'rows']):,} rows, usually {table.loc[c, 'usual_shows']:.0f} shows per film-day)"),
        help=f"Cinemas with at least {R.MIN_CINEMA_ROWS} rows in the data.")
    mode = c2.radio("Mode", ["Forecast", "Backtest"], key="real_mode", horizontal=True,
                    help="Forecast: the next 28 days after the data ends. Backtest: pretend it is earlier and compare with what happened.")
    try:
        if mode == "Forecast":
            _forecast(history, int(cinema), models, asof)
        else:
            _backtest(history, int(cinema), models, asof)
    except Exception as exc:
        st.error(f"Something went wrong for this selection: {exc}")
    try:
        _holdout(history, models)
    except Exception as exc:
        st.error(f"The holdout evaluation failed: {exc}")
