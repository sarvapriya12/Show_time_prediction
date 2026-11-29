"""Tab 1: simulate my hall, then let the real model forecast the following days."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import metrics as K
import metrics_view as MV
import model_access as M
import simulator as S
import ui_common as U

BG_LEVELS = list(S.BACKGROUND_LEVELS)
DEFAULTS = dict(hall_name="My hall", seats=200, shows_per_day=3, price=200.0, history_days=45, forecast_days=14, seed=7,
                start_date=S.DEFAULT_START, weekend_extra=False, rolling=True, hi_thr=60.0, lo_thr=10.0, preset="Steady family film",
                **S.PRESETS["Steady family film"])
FILM_KEYS = ["peak", "half_life", "weekend_mult", "noise", "surprise_prob", "days_since_open", "background"]
SCENARIO_KEYS = ["hall_name", "seats", "shows_per_day", "price", "history_days", "forecast_days", "seed", "start_date"] + FILM_KEYS


def _apply_preset() -> None:
    """on_change of the preset selector: fill the film controls (Custom leaves them alone)."""
    name = st.session_state["preset"]
    if name in S.PRESETS:
        for k, v in S.PRESETS[name].items():
            st.session_state[k] = v


def _mark_custom() -> None:
    st.session_state["preset"] = "Custom"


def scenario_from_state() -> S.Scenario:
    ss = st.session_state
    return S.Scenario(**{k: ss[k] for k in SCENARIO_KEYS})


def run_scenario(sc: S.Scenario, planned: pd.DataFrame, rolling: bool = True) -> dict:
    """Simulate the history and truth, then predict the forecast days with every available model.

    rolling=True: the days of the forecast window are added to the data as they pass, so a forecast day D is predicted from
    the days up to D-7 (the model can never read a later one). rolling=False: only the history exists, so days more than 7 days
    after it are predicted from the same old information and the forecast goes flat.
    """
    history, truth = S.generate_history(sc), S.generate_truth(sc)
    model_history = S.generate_history(sc, include_forecast=True) if rolling else history
    queries = S.queries_for(sc, planned)
    status = U.load_status()
    preds = {m: M.predict_queries(model_history, queries, m, extra_features=("pair_last_age",)) for m in (M.V1, M.V2) if status[m][0]}
    fresh = M.data_freshness(model_history, planned["date"], cinema=S.SIM_CINEMA)
    return dict(sc=sc, planned=planned.reset_index(drop=True), history=history, model_history=model_history, rolling=rolling,
                truth=truth, preds=preds, fresh=fresh, queries=queries)


def suggestion(pred: float, hi: float, lo: float) -> str:
    if pred >= hi:
        return "Consider adding a show"
    if pred <= lo:
        return "Consider cutting a show"
    return "Keep as planned"


def day_table(res: dict, model: str, hi: float, lo: float, reveal: bool, models: list[str]) -> pd.DataFrame:
    sc, planned = res["sc"], res["planned"]
    pred = res["preds"][model]["prediction"].to_numpy()
    tickets = pred / 100.0 * sc.seats * planned["planned_shows"].to_numpy()
    df = pd.DataFrame({"Date": planned["date"].dt.date, "Weekday": planned["date"].dt.day_name(),
                       "Planned shows": planned["planned_shows"].astype(int)})
    for m in models:
        if m in res["preds"]:
            df[f"Predicted occupancy % ({m})"] = res["preds"][m]["prediction"].to_numpy()
    df["Expected tickets"] = tickets
    df["Expected revenue"] = tickets * sc.price
    df["Suggestion"] = [suggestion(p, hi, lo) for p in pred]
    df["Data age (days)"] = res["fresh"]["age_days"].to_numpy()
    if reveal:
        df["Simulated truth %"] = res["truth"]["occu_perc"].to_numpy()
    return df


def sim_frame(res: dict, model: str) -> pd.DataFrame:
    """The forecast days of one model in the shape the metrics panel reads (actual = the simulated truth)."""
    p, planned = res["preds"][model], res["planned"]
    out = pd.DataFrame({"date": planned["date"].to_numpy(), "cinema_code": S.SIM_CINEMA, "film_code": float(S.SIM_FILM),
                        "planned_shows": planned["planned_shows"].astype(int).to_numpy(),
                        "actual": res["truth"]["occu_perc"].to_numpy(dtype=float), "predicted": p["prediction"].to_numpy(dtype=float),
                        "hist_segment": p["hist_segment"].to_numpy(), "pair_last_age": p["pair_last_age"].to_numpy()})
    out["record_id"] = "sim_" + pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["error"] = out["predicted"] - out["actual"]
    out["abs_error"] = out["error"].abs()
    out["evidence"] = K.evidence_strength(out).astype(str).to_numpy()
    return out


def history_chart_data(res: dict, models: list[str], reveal: bool) -> pd.DataFrame:
    """Only the forecast days you selected: each model's prediction, plus the simulated truth once revealed."""
    parts = []
    for m in models:
        if m in res["preds"]:
            parts.append(pd.DataFrame({"date": res["planned"]["date"], "series": U.series_label(m),
                                       "value": res["preds"][m]["prediction"].to_numpy()}))
    if reveal:
        parts.append(pd.DataFrame({"date": res["truth"]["date"], "series": "Simulated truth", "value": res["truth"]["occu_perc"]}))
    return pd.concat(parts, ignore_index=True)


def _controls() -> None:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Your hall**")
        st.text_input("Hall name", key="hall_name", help="Only a label for the charts.")
        st.number_input("Seats per show", 1, 5000, step=10, key="seats", help="Seats in the hall for one show.")
        st.number_input("Usual shows per day", 1, 60, key="shows_per_day", help="How many shows you normally run each day.")
        st.number_input("Ticket price (rupees)", 1.0, 100000.0, step=10.0, key="price", help="Average price of one ticket.")
    with c2:
        st.markdown("**Your film**")
        st.selectbox("Scenario preset", S.PRESET_NAMES, key="preset", on_change=_apply_preset,
                     help="Picks a typical shape for the film (how strong it opens, how fast it fades, how often it sells out). "
                          "Change anything in the fine-tune section and the preset switches to Custom.")
        st.number_input("Forecast length (days)", 1, 28, key="forecast_days", help="Days to forecast after the history.")
        with st.expander("Fine-tune the film and the simulation (optional)", expanded=False):
            f1, f2 = st.columns(2)
            with f1:
                st.slider("Film strength: peak occupancy in the opening days (%)", 0.0, 100.0, step=1.0, key="peak",
                          on_change=_mark_custom, help="Share of seats filled on a normal weekday when the film opens.")
                st.slider("How fast interest fades: half-life (days)", 1.0, 200.0, step=1.0, key="half_life", on_change=_mark_custom,
                          help="Every this many days, the film's pull halves. Small = fades fast.")
                st.slider("Weekend uplift (x)", 0.5, 3.0, step=0.05, key="weekend_mult", on_change=_mark_custom,
                          help="Saturday and Sunday occupancy is the weekday value times this.")
                st.slider("Day-to-day noise", 0.0, 0.6, step=0.01, key="noise", on_change=_mark_custom,
                          help="Random ups and downs: 0.10 means about plus or minus 10% of the day's level.")
                st.slider("Surprise sell-out probability per day", 0.0, 0.5, step=0.01, key="surprise_prob", on_change=_mark_custom,
                          help="Chance that a day suddenly jumps to 85-100% full (a festival crowd, a school trip).")
            with f2:
                st.number_input("Days since the film opened (at the start of history)", 0, 365, key="days_since_open",
                                on_change=_mark_custom, help="0 = the history starts on opening day.")
                st.number_input("History length (days)", 1, 365, key="history_days", help="Days of simulated past the model can see.")
                st.number_input("Random seed", 0, 999999, key="seed", help="Same seed, same simulated hall.")
                st.date_input("First day of history", key="start_date",
                              help="Only the weekdays matter (weekend uplift); the dates are not real.")
                st.select_slider("Background films at this hall", BG_LEVELS, key="background", on_change=_mark_custom,
                                 help="A second film at the same hall with a steady moderate level (Off, Low 20%, Medium 40%, "
                                      "High 60%), so the model sees some hall-level context.")


def _planned_editor(sc: S.Scenario) -> pd.DataFrame:
    st.markdown("**Planned shows per forecast day** (editable)")
    st.checkbox("Plan one extra show on Saturdays and Sundays", key="weekend_extra")
    st.checkbox("Feed in the actual days as they pass (rolling forecast)", key="rolling",
                help="On: each day is predicted from the simulated days up to 7 days before it, the way the model is used with live data "
                     "(you add each real day to the data as it passes). Off: only the history exists, so after 7 days the model has nothing "
                     "newer to look at and the forecast goes flat.")
    base = S.default_planned_shows(sc, st.session_state["weekend_extra"])
    sig = f"{sc.start_date}|{sc.history_days}|{sc.forecast_days}|{sc.shows_per_day}|{st.session_state['weekend_extra']}"
    edited = st.data_editor(base, key=f"plan_{sig}", hide_index=True, width="stretch", disabled=["date"],
                            column_config={"date": st.column_config.DateColumn("Date", format="ddd D MMM YYYY"),
                                           "planned_shows": st.column_config.NumberColumn("Planned shows", min_value=1,
                                                                                         max_value=60, step=1)})
    return edited


def _planned_problems(planned: pd.DataFrame) -> list[str]:
    v = pd.to_numeric(planned["planned_shows"], errors="coerce")
    if v.isna().any() or ((v < 1) | (v > 60)).any() or (v % 1 != 0).any():
        return ["Planned shows must be whole numbers from 1 to 60 on every day."]
    return []


def _kpis(res: dict, model: str, reveal: bool, table: pd.DataFrame) -> None:
    pred = res["preds"][model]["prediction"]
    cols = st.columns(3)
    cols[0].metric("Average predicted occupancy", U.pct(float(pred.mean())))
    cols[1].metric("Total expected tickets", f"{table['Expected tickets'].sum():,.0f}")
    cols[2].metric("Total expected revenue", f"Rs {table['Expected revenue'].sum():,.0f}")
    if reveal:
        sc_ = S.score_forecast(pred, res["truth"]["occu_perc"])
        c = st.columns(4)
        c[0].metric("Average simulated truth", U.pct(float(res["truth"]["occu_perc"].mean())))
        c[1].metric("Mean absolute error", f"{sc_['mae']:.1f} points")
        c[2].metric("Days within 5 points", f"{sc_['within5'] * 100:.0f}%")
        c[3].metric("Sell-outs missed", f"{sc_['missed_sell_outs']} of {sc_['sell_out_days']}",
                    help=f"A sell-out day is a day at or above {S.SELL_OUT_LEVEL:.0f}% in the simulated truth; it counts as "
                         f"missed when the model predicted below {S.MISSED_BELOW:.0f}%.")


def _results(res: dict, sc_now: S.Scenario, planned_now: pd.DataFrame, models: list[str]) -> None:
    if (res["sc"] != sc_now or not res["planned"].equals(planned_now.reset_index(drop=True))
            or res["rolling"] != st.session_state["rolling"]):
        st.warning("The controls changed after this simulation. The results below are from the earlier settings; "
                   "press 'Simulate and forecast' to refresh.")
    sc = res["sc"]
    shown = [m for m in models if m in res["preds"]]
    if len(shown) == 2:
        primary = st.selectbox("Table and KPIs use", shown, format_func=lambda m: M.MODEL_LABELS[m], key="sim_primary")
    else:
        primary = shown[0]
    reveal = st.checkbox("Reveal what actually happened (simulated truth)", key="reveal",
                         help="Shows the simulated outcome of the forecast days. For each day the model only saw the days up to 7 days earlier.")
    if res["rolling"]:
        st.caption(f"Rolling forecast: each of the {sc.forecast_days} days is predicted from the simulated days up to 7 days before it, "
                   "never later. Untick 'Feed in the actual days' above to see the plain forecast from the history alone.")
    elif sc.forecast_days > 7:
        st.info(f"The model only uses history up to 7 days before each date. Forecast days 8 to {sc.forecast_days} are later than "
                "the last history day plus 7, so they are predicted from older information (see 'Data age') and the line goes flat.")
    U.show_chart(U.occupancy_chart(history_chart_data(res, shown, reveal)))
    st.caption(f"The chart shows only the {sc.forecast_days} forecast days you selected.")
    hi, lo = st.session_state["hi_thr"], st.session_state["lo_thr"]
    table = day_table(res, primary, hi, lo, reveal, shown)
    _kpis(res, primary, reveal, table)
    st.markdown("**Day by day**")
    t1, t2 = st.columns(2)
    t1.number_input("Suggest adding a show when predicted occupancy is at least (%)", 0.0, 100.0, step=5.0, key="hi_thr")
    t2.number_input("Suggest cutting a show when predicted occupancy is at most (%)", 0.0, 100.0, step=5.0, key="lo_thr")
    if lo >= hi:
        st.warning("The 'cut' threshold should be lower than the 'add' threshold.")
    cfg = {c: st.column_config.NumberColumn(format="%.1f") for c in table.columns if "%" in c}
    cfg["Expected tickets"] = st.column_config.NumberColumn(format="%.0f")
    cfg["Expected revenue"] = st.column_config.NumberColumn("Expected revenue (Rs)", format="%.0f")
    cfg["Data age (days)"] = st.column_config.NumberColumn(format="%.0f", help="Days between the cutoff (date minus 7) and "
                                                          "the last history day the model could use. 0 = fresh.")
    st.dataframe(table, hide_index=True, width="stretch", column_config=cfg)
    st.caption("Suggestions are a simple rule on the predicted number. The model is weak on sudden sell-outs, so a quiet "
               "prediction does not rule out a full house.")
    if reveal:
        st.markdown("**How the model did against the simulated truth**")
        st.caption("The same scores as on the other tabs. Only a few forecast days are scored, so read them as rough.")
        MV.render_results({m: sim_frame(res, m) for m in shown}, "sim", res["model_history"], "simulated_hall", extras=False)


def compare_all(sc: S.Scenario, weekend_extra: bool, rolling: bool = True) -> pd.DataFrame:
    """Run every preset (same seed, hall and lengths as `sc`) and score each available model against its simulated truth."""
    rows = []
    for name in S.PRESETS:
        s = S.with_preset(sc, name)
        res = run_scenario(s, S.default_planned_shows(s, weekend_extra), rolling)
        truth = res["truth"]["occu_perc"].to_numpy()
        for m, p in res["preds"].items():
            sc_ = S.score_forecast(p["prediction"], truth)
            rows.append(dict(scenario=name, model=m, avg_predicted=float(p["prediction"].mean()), avg_truth=float(truth.mean()),
                             mae=sc_["mae"], within5=sc_["within5"] * 100, sell_outs=sc_["sell_out_days"],
                             missed=sc_["missed_sell_outs"],
                             curve=list(zip(range(1, len(truth) + 1), p["prediction"].to_numpy(), truth))))
    return pd.DataFrame(rows)


def _compare_section(sc: S.Scenario, models: list[str]) -> None:
    st.subheader("Compare scenarios over time")
    st.caption("Runs all five presets with your hall, lengths and seed (only the film shape changes) and compares the model "
               "with the simulated truth for each.")
    if st.button("Compare all scenarios", key="btn_compare", disabled=bool(S.validate(sc))):
        with st.spinner("Simulating five scenarios ..."):
            st.session_state["cmp_result"] = (sc, compare_all(sc, st.session_state["weekend_extra"], st.session_state["rolling"]))
    got = st.session_state.get("cmp_result")
    if not got:
        return
    if got[0] != sc:
        st.warning("The controls changed after this comparison; press the button to refresh.")
    df = got[1]
    df = df[df["model"].isin(models)]
    table = pd.DataFrame({"Scenario": df["scenario"], "Model": df["model"], "Avg predicted %": df["avg_predicted"],
                          "Avg simulated truth %": df["avg_truth"], "MAE (points)": df["mae"],
                          "Days within 5 points %": df["within5"],
                          "Missed sell-outs": [f"{m} of {n}" for m, n in zip(df["missed"], df["sell_outs"])]})
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in table.columns if "%" in c or "MAE" in c})
    long = pd.concat([pd.DataFrame({"scenario": r.scenario, "day": [c[0] for c in r.curve], "series": U.series_label(r.model),
                                    "value": [c[1] for c in r.curve]}) for r in df.itertuples()]
                     + [pd.DataFrame({"scenario": r.scenario, "day": [c[0] for c in r.curve], "series": "Simulated truth",
                                      "value": [c[2] for c in r.curve]}) for r in df.drop_duplicates("scenario").itertuples()],
                     ignore_index=True)
    domain = [s for s in U.COLORS if s in set(long["series"])]
    chart = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("day:Q", title="Forecast day"), y=alt.Y("value:Q", title="Occupancy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=[U.COLORS[s] for s in domain]), title=None,
                        legend=alt.Legend(orient="bottom")),
        strokeDash=alt.condition(alt.datum.series == "Simulated truth", alt.value([6, 3]), alt.value([1, 0])),
        tooltip=["scenario:N", "series:N", "day:Q", alt.Tooltip("value:Q", format=".1f")]
    ).properties(width=200, height=150).facet(facet=alt.Facet("scenario:N", title=None), columns=3)
    U.show_chart(chart)


def render() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.subheader("Simulate my hall")
    st.warning("This hall is invented. The numbers show how the model behaves on a simulated hall; they are not a promise "
               "for a real one.", icon=":material/science:")
    models = U.model_selector("model_sim")
    _controls()
    sc = scenario_from_state()
    problems = S.validate(sc)
    for p in problems:
        st.error(p)
    planned = _planned_editor(sc)
    plan_problems = _planned_problems(planned)
    for p in plan_problems:
        st.error(p)
    blocked = bool(problems or plan_problems)
    if st.button("Simulate and forecast", type="primary", disabled=blocked, key="btn_simulate"):
        try:
            with st.spinner("Simulating and forecasting ..."):
                st.session_state["sim_result"] = run_scenario(sc, planned, st.session_state["rolling"])
        except Exception as exc:       # never crash on odd input: show it
            st.error(f"Could not run the simulation: {exc}")
    res = st.session_state.get("sim_result")
    if res is None:
        st.info("Set up your hall and film, then press 'Simulate and forecast'.")
    else:
        _results(res, sc, planned, models)
    if not problems:
        st.divider()
        _compare_section(sc, models)
