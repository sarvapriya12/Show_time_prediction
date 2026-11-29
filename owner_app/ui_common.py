"""Shared Streamlit helpers: cached loaders, the model selector and the charts."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import model_access as M

COLORS = {"History (simulated)": "#6b7280", "Actual": "#374151", "Predicted (v1)": "#1b6ca8", "Predicted (v2)": "#e07b00",
          "Simulated truth": "#2a9d4a", "Predicted": "#1b6ca8"}


@st.cache_resource(show_spinner="Loading the models (first start takes about 15 seconds) ...")
def load_status() -> dict:
    return M.model_status()


@st.cache_resource(show_spinner=False)
def snapshot():
    return M.get_snapshot()


@st.cache_resource(show_spinner=False)
def params() -> dict:
    return M.get_params()


def model_selector(key: str, label: str = "Model") -> list[str]:
    """Radio for the model; returns the list of models to show ([v1], [v2] or [v1, v2])."""
    status = load_status()
    if not status[M.V1][0]:
        st.error(f"The champion model could not be loaded ({status[M.V1][1]}). The app cannot forecast.")
        st.stop()
    options = {M.MODEL_LABELS[M.V1]: [M.V1]}
    if status[M.V2][0]:
        options[M.MODEL_LABELS[M.V2]] = [M.V2]
        options["Compare both"] = [M.V1, M.V2]
    else:
        st.info(f"The v2 challenger is not available here, so only v1 can be used ({status[M.V2][1]}).")
    choice = st.radio(label, list(options), key=key, horizontal=True,
                      help="v1 is the submitted champion (a rule that repeats the last known occupancy). v2 is a "
                           "LightGBM challenger that was only 4.7% better on a check set, so v1 stays the champion.")
    return options[choice]


def series_label(model_name: str) -> str:
    return f"Predicted ({model_name})"


def occupancy_chart(data: pd.DataFrame, forecast_start=None, height: int = 340) -> alt.Chart:
    """Line chart of long data (date, series, value) on a fixed 0-100 percent axis; optional marker where the forecast starts."""
    domain = [s for s in COLORS if s in set(data["series"])]
    color = alt.Color("series:N", scale=alt.Scale(domain=domain, range=[COLORS[s] for s in domain]), title=None,
                      legend=alt.Legend(orient="bottom"))
    dash = alt.condition(alt.datum.series == "Simulated truth", alt.value([6, 3]), alt.value([1, 0]))
    base = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=28), interpolate="monotone").encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y("value:Q", title="Occupancy (%)", scale=alt.Scale(domain=[0, 100])),
        color=color, strokeDash=dash,
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("value:Q", title="Occupancy (%)", format=".1f")])
    chart = base
    if forecast_start is not None:
        rule = alt.Chart(pd.DataFrame({"date": [pd.Timestamp(forecast_start)]})).mark_rule(
            strokeDash=[4, 4], color="#9ca3af").encode(x="date:T")
        chart = rule + base
    return chart.properties(height=height)


def show_chart(chart, **kw) -> None:
    st.altair_chart(chart, width="stretch", **kw)


def pct(x: float) -> str:
    return "n/a" if x != x else f"{x:.1f}%"
