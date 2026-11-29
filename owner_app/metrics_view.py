"""The metrics panel (Streamlit): KPI cards, accuracy / precision / recall / F1, how close, Sure / Unsure / Wrong, latency.

Used by the Random dataset lab and by the real-hall tab (Backtest and the full real holdout). The numbers come from
metrics.py (pure functions); this module only draws them.

    metric_controls(ctx)                 band edges, busy / empty thresholds, Sure / Unsure limits (+ reset) -> params dict or None
    definitions_expander()               'How these numbers are defined' (plain words)
    render_panel(res, key, params, ...)  the panel for one model's results frame
    make_latency_runner(history, queries, model)   the callable the 'Measure latency' button runs
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import metrics as K
import model_access as M
import ui_common as U

CAT_COLORS = {"Sure": "#2a9d4a", "Unsure": "#e0a100", "Wrong": "#c0392b"}
DEFINITIONS = """
**The model predicts a number**: occupancy, in percent of seats sold. It does not say "busy" or "empty", and it gives **no
probability and no confidence**. So:

- **Accuracy, precision, recall and F1 are computed after turning occupancy into classes.** Both the real and the predicted
  occupancy are put into the same classes, then compared.
  - *Bands*: Low (<10%), Medium (10-30%), High (30-60%), Very high (60%+) by default (edit the edges below).
    **Accuracy (bands)** = share of shows whose predicted band equals the real band. For one band, **precision** = of the shows
    predicted in that band, the share that really were; **recall** = of the shows really in that band, the share the model
    put there; **F1** = the harmonic mean of the two. **Macro** = plain average over the bands; **weighted** = average
    weighted by how many shows are really in each band.
  - *Busy*: real occupancy >= the busy threshold (default 30%) against predicted >= that threshold; busy is the "positive" class.
    *Empty*: real < the empty threshold (default 5%) against predicted < it; empty is the positive class.
    TP = busy and predicted busy; FP = not busy but predicted busy; FN = busy but predicted not busy; TN = neither.
  - When a score has a zero denominator (for example no show was predicted busy) it is shown as 0.0.
- **Sure / Unsure / Wrong is about how close the prediction turned out to be to the real value. It is NOT a confidence score
  the model reports.** The model has no confidence output; this is judged after the fact: **Sure** = off by at most the
  "Sure" limit (default 5 points), **Unsure** = off by more than that but at most the "Unsure" limit (default 10), **Wrong** =
  off by more than the "Unsure" limit. You cannot know the category before the day.
- **Evidence strength** (a different, before-the-day idea): *Strong* = this film was already shown at this cinema and its last
  known day is at most 7 days before the cutoff; *Medium* = same pair with older data, or the film is known elsewhere but not
  yet at this cinema; *Weak* = the film is unknown to the model (a cold start). The table shows whether more evidence really
  goes with fewer misses.
- **MAE** = average absolute miss in points. **R2** = share of the variation between shows that the predictions explain
  (1 is perfect, 0 is no better than always guessing the average). **Bias** = average predicted minus average real.
- **Latency** is in-process compute time of the model's code (features, check, model, clip). The HTTP API adds network and JSON overhead.
"""
AUTO_LATENCY_CALLS = 30       # the quick first measurement; the button measures again with the number you choose
_DEFAULTS = {"e1": K.DEFAULT_EDGES[0], "e2": K.DEFAULT_EDGES[1], "e3": K.DEFAULT_EDGES[2], "busy": K.DEFAULT_BUSY,
             "empty": K.DEFAULT_EMPTY, "sure": K.DEFAULT_SURE, "unsure": K.DEFAULT_UNSURE}


def definitions_expander() -> None:
    with st.expander("How these numbers are defined"):
        st.markdown(DEFINITIONS)


def _reset(ctx: str) -> None:
    for k, v in _DEFAULTS.items():
        st.session_state[f"{ctx}_{k}"] = v


def metric_controls(ctx: str) -> dict | None:
    """Controls for the classes and limits. Returns the params dict, or None (after showing an error) when they are invalid."""
    for k, v in _DEFAULTS.items():
        st.session_state.setdefault(f"{ctx}_{k}", v)
    with st.expander("Bands, thresholds and Sure / Unsure limits", expanded=False):
        c = st.columns(3)
        c[0].number_input("Band edge 1 (%)", 0.1, 100.0, step=1.0, key=f"{ctx}_e1", help="Below this is the lowest band.")
        c[1].number_input("Band edge 2 (%)", 0.1, 100.0, step=1.0, key=f"{ctx}_e2")
        c[2].number_input("Band edge 3 (%)", 0.1, 100.0, step=1.0, key=f"{ctx}_e3", help="At or above this is the top band.")
        c = st.columns(4)
        c[0].number_input("Busy threshold (%)", 0.1, 100.0, step=1.0, key=f"{ctx}_busy",
                          help="A show is 'busy' when its occupancy is at or above this.")
        c[1].number_input("Empty threshold (%)", 0.1, 100.0, step=1.0, key=f"{ctx}_empty",
                          help="A show is 'empty' when its occupancy is below this.")
        c[2].number_input("Sure: error at most (points)", 0.0, 100.0, step=0.5, key=f"{ctx}_sure",
                          help="'Sure' = the prediction was within this many points of the real value.")
        c[3].number_input("Unsure: error at most (points)", 0.0, 100.0, step=0.5, key=f"{ctx}_unsure",
                          help="'Unsure' = off by more than the Sure limit but within this. Beyond it = 'Wrong'.")
        st.button("Reset to defaults", key=f"{ctx}_reset", on_click=_reset, args=(ctx,))
    ss = st.session_state
    params = {"edges": (ss[f"{ctx}_e1"], ss[f"{ctx}_e2"], ss[f"{ctx}_e3"]), "busy_threshold": ss[f"{ctx}_busy"],
              "empty_threshold": ss[f"{ctx}_empty"], "sure_max": ss[f"{ctx}_sure"], "unsure_max": ss[f"{ctx}_unsure"]}
    problems = K.validate_params(params)
    for p in problems:
        st.error(p)
    return None if problems else params


# ------------------------------------------------------------------------------------------------ charts
def _heatmap(conf: pd.DataFrame) -> alt.Chart:
    long = conf.reset_index().melt(id_vars="actual", var_name="predicted", value_name="count")
    row_tot = long.groupby("actual")["count"].transform("sum")
    long["row_share"] = np.where(row_tot > 0, long["count"] / row_tot.where(row_tot > 0, 1), 0.0)
    order = list(conf.columns)
    base = alt.Chart(long).encode(x=alt.X("predicted:N", sort=order, title="Predicted band"),
                                  y=alt.Y("actual:N", sort=order, title="Actual band"))
    rect = base.mark_rect().encode(color=alt.Color("row_share:Q", title="Share of the actual band", scale=alt.Scale(scheme="blues", domain=[0, 1])),
                                   tooltip=["actual", "predicted", "count", alt.Tooltip("row_share:Q", format=".1%")])
    text = base.mark_text(fontSize=13).encode(text=alt.Text("count:Q", format=","),
                                              color=alt.condition(alt.datum.row_share > 0.5, alt.value("white"), alt.value("#111827")))
    return (rect + text).properties(height=240)


def _stacked(frame: pd.DataFrame, title: str) -> alt.Chart:
    rows = []
    for g, r in frame.iterrows():
        for c in K.CATEGORIES:
            rows.append({"group": str(g), "category": c, "share": (r[f"{c} %"] if r["n"] else 0.0) / 100.0, "count": int(r[c])})
    long = pd.DataFrame(rows)
    return alt.Chart(long).mark_bar().encode(
        y=alt.Y("group:N", sort=list(frame.index.astype(str)), title=title),
        x=alt.X("share:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share of shows"),
        color=alt.Color("category:N", scale=alt.Scale(domain=list(K.CATEGORIES), range=[CAT_COLORS[c] for c in K.CATEGORIES]),
                        legend=alt.Legend(orient="bottom", title=None)),
        order=alt.Order("category:N", sort="ascending"),
        tooltip=["group", "category", "count", alt.Tooltip("share:Q", format=".1%")]).properties(height=max(80, 38 * len(frame)))


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{x * 100:.1f}%"


def _table_cfg(frame: pd.DataFrame) -> dict:
    cfg = {c: st.column_config.NumberColumn(format="%.1f") for c in frame.columns if c.endswith("%")}
    cfg["n"] = st.column_config.NumberColumn("Shows", format="%d")
    for c in K.CATEGORIES:
        if c in frame.columns:
            cfg[c] = st.column_config.NumberColumn(format="%d")
    return cfg


# ------------------------------------------------------------------------------------------------ latency
def make_latency_runner(history: pd.DataFrame, queries: pd.DataFrame, model_name: str, batch_rows: int = 2000, seed: int = 0):
    """Callable(n) -> {'single': ..., 'batch': ...}: n one-query calls plus ONE vectorised call over up to `batch_rows` random queries."""
    def run(n: int) -> dict:
        single = K.measure_latency(lambda q: M.predict_queries(history, q, model_name), queries, n=int(n), seed=seed)
        sample = queries if len(queries) <= batch_rows else queries.sample(n=batch_rows, random_state=seed)
        batch = K.batch_throughput(lambda q: M.predict_queries(history, q, model_name), sample.reset_index(drop=True))
        return {"single": single, "batch": batch}
    return run


def _latency_section(key: str, runner) -> None:
    state_key = f"{key}_latency"
    if runner is None:
        st.info("Latency can be measured on the dataset or range this panel was made from.")
        return
    c = st.columns([1, 1, 2])
    n = c[0].number_input("Single-query calls", 10, 2000, 200, step=10, key=f"{key}_lat_n",
                          help="How many random queries are timed one at a time (the way the API serves them).")
    if c[1].button("Measure again" if state_key in st.session_state else "Measure latency", key=f"{key}_lat_btn"):
        with st.spinner("Timing the model ..."):
            st.session_state[state_key] = runner(int(n))
    elif state_key not in st.session_state:              # a first, quick measurement so the card is never empty
        with st.spinner("Timing the model ..."):
            st.session_state[state_key] = runner(AUTO_LATENCY_CALLS)
    res = st.session_state.get(state_key)
    if res is None:
        st.caption("Not measured yet.")
        return
    s, b = res["single"], res["batch"]
    table = pd.DataFrame([{"Path": f"Single query (one call each, n = {s['n']})", "p50 (ms)": s["p50_ms"], "p95 (ms)": s["p95_ms"],
                           "Mean (ms)": s["mean_ms"], "Max (ms)": s["max_ms"], "Rows per second": 1000.0 / s["mean_ms"]},
                          {"Path": f"One vectorised call over {b['rows']:,} queries", "p50 (ms)": np.nan, "p95 (ms)": np.nan,
                           "Mean (ms)": np.nan, "Max (ms)": b["seconds"] * 1000.0, "Rows per second": b["rows_per_second"]}])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in table.columns if c != "Path"})
    st.caption(f"{s['note']} The batch row shows its total time under 'Max (ms)'. Rows per second of the single path is 1000 / mean.")


# ------------------------------------------------------------------------------------------------ the panel
def render_panel(res: pd.DataFrame, key: str, params: dict, runner=None, narrow: bool = False, title: str | None = None) -> dict:
    """Draw the whole panel for `res` (columns actual, predicted, hist_segment, pair_last_age, plus record_id, date, ...)."""
    if res.empty:
        st.info("There are no shows to score.")
        return {}
    P = K.full_metrics_panel(res, params)
    bands, busy, empty, reg, cats = P["bands"], P["busy"], P["empty"], P["regression"], P["categories"]
    if title:
        st.markdown(f"#### {title}")
    st.caption(f"{P['n']:,} shows scored.")
    kpi_box = st.container()          # filled last, so that a latency measured in this very run shows in the cards
    with st.expander("Accuracy, precision, recall, F1", expanded=True):
        st.markdown("**Bands** (occupancy turned into classes: " + ", ".join(bands["labels"]) + ")")
        st.dataframe(bands["confusion"], width="stretch")
        st.caption("Confusion matrix: rows = the real band, columns = the predicted band. The diagonal is the shows the model got in the right band.")
        U.show_chart(_heatmap(bands["confusion"]))
        per = bands["per_band"].rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1", "support": "Shows (real)"})
        per.loc["Macro average"] = [bands["macro"]["precision"], bands["macro"]["recall"], bands["macro"]["f1"], float(per["Shows (real)"].sum())]
        per.loc["Weighted average"] = [bands["weighted"]["precision"], bands["weighted"]["recall"], bands["weighted"]["f1"], float(per["Shows (real)"].sum())]
        st.dataframe(per, width="stretch", column_config={"Precision": st.column_config.NumberColumn(format="%.3f"),
                                                          "Recall": st.column_config.NumberColumn(format="%.3f"),
                                                          "F1": st.column_config.NumberColumn(format="%.3f"),
                                                          "Shows (real)": st.column_config.NumberColumn(format="%d")})
        st.markdown(f"**Accuracy (bands) = {_pct(bands['accuracy'])}**; macro precision {bands['macro']['precision']:.3f}, "
                    f"macro recall {bands['macro']['recall']:.3f}, macro F1 {bands['macro']['f1']:.3f}.")
        cc = st.columns(1 if narrow else 2)
        for col, rep, name in zip(cc if not narrow else cc * 2, (busy, empty), ("Busy", "Empty")):
            with col:
                st.markdown(f"**{name} vs not {name.lower()}** ({rep['definition']})")
                m = st.columns(4)
                m[0].metric("Accuracy", _pct(rep["accuracy"]))
                m[1].metric("Precision", f"{rep['precision']:.3f}")
                m[2].metric("Recall", f"{rep['recall']:.3f}")
                m[3].metric("F1", f"{rep['f1']:.3f}")
                nm = name.lower()
                conf = pd.DataFrame([[rep["tp"], rep["fn"]], [rep["fp"], rep["tn"]]],
                                    index=[f"Really {nm} (TP + FN)", f"Really not {nm} (FP + TN)"],
                                    columns=[f"Predicted {nm}", f"Predicted not {nm}"])
                st.dataframe(conf, width="stretch")
                st.caption(f"TP {rep['tp']:,}, FP {rep['fp']:,}, FN {rep['fn']:,}, TN {rep['tn']:,}. Really {nm}: {rep['support']:,} shows "
                           f"({_pct(rep['prevalence'])}). A score with a zero denominator shows 0.")

    with st.expander("How close", expanded=not narrow):
        r = st.columns(3 if narrow else 6)
        r[0].metric("MAE", f"{reg['mae']:.2f}", help="Mean absolute error in occupancy points.")
        r[1].metric("Median error", f"{reg['median_ae']:.2f}")
        r[2].metric("RMSE", f"{reg['rmse']:.2f}", help="Square root of the mean squared miss; punishes big misses more than MAE.")
        r2 = r[3:] if not narrow else st.columns(3)
        r2[0].metric("R2", f"{reg['r2']:.3f}")
        r2[1].metric("Bias", f"{reg['bias']:+.2f}", help="Average predicted minus average real, in points. Negative = the model tends to under-predict.")
        w = pd.DataFrame({"Within (points)": [f"{x}" for x in K.WITHIN_POINTS], "Share of shows %": [reg[f"within_{x}"] * 100 for x in K.WITHIN_POINTS]})
        st.dataframe(w, hide_index=True, width="stretch", column_config={"Share of shows %": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Within N points = the prediction is at most N points away from the real occupancy.")

    with st.expander("Sure / Unsure / Wrong", expanded=True):
        st.caption(f"By how close the prediction came: Sure = off by at most {params['sure_max']:g} points, Unsure = more than that up to "
                   f"{params['unsure_max']:g}, Wrong = more than {params['unsure_max']:g}. This is judged after the fact; "
                   "it is not a confidence score from the model (it has none).")
        o = cats["overall"]
        cc = st.columns(3)
        for col, c in zip(cc, K.CATEGORIES):
            col.metric(c, f"{int(o.loc[c, 'count']):,}", delta=f"{o.loc[c, 'share'] * 100:.1f}% of shows", delta_color="off", delta_arrow="off")
        st.markdown("**By how much history the model had (hist_segment)**")
        U.show_chart(_stacked(cats["by_segment"], "History segment"))
        st.dataframe(cats["by_segment"], width="stretch", column_config=_table_cfg(cats["by_segment"]))
        st.markdown("**By the actual occupancy level**")
        U.show_chart(_stacked(cats["by_band"], "Actual band"))
        st.dataframe(cats["by_band"], width="stretch", column_config=_table_cfg(cats["by_band"]))
        st.markdown("**By evidence strength** (computed from the features the model had; see 'How these numbers are defined')")
        st.dataframe(cats["by_evidence"], width="stretch", column_config=_table_cfg(cats["by_evidence"]))
        st.caption("Strong = this film was already at this cinema and the last known day was at most 7 days before the cutoff; "
                   "Medium = older pair data, or the film is known only elsewhere; Weak = unknown film. "
                   "Read the shares: if Strong does not have a higher Sure share than Weak, more evidence is not buying accuracy here.")
        st.markdown("**The 10 worst misses**")
        worst = res.assign(_ae=(res["predicted"] - res["actual"]).abs()).sort_values("_ae", ascending=False).head(10)
        cols = [c for c in ("record_id", "date", "cinema_code", "film_code", "planned_shows", "actual", "predicted", "hist_segment") if c in worst.columns]
        tbl = worst[cols].copy()
        tbl["error (predicted - actual)"] = worst["predicted"] - worst["actual"]
        if "date" in tbl.columns:
            tbl["date"] = pd.to_datetime(tbl["date"]).dt.date
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ("actual", "predicted", "error (predicted - actual)") if c in tbl.columns})

    with st.expander("Latency", expanded=False):
        _latency_section(key, runner)
    lat = st.session_state.get(f"{key}_latency")
    kpis = [("Accuracy (bands)", _pct(bands["accuracy"]), "Share of shows whose predicted band equals the real band."),
            ("Busy: precision", _pct(busy["precision"]), f"Of the shows predicted busy ({busy['definition']}), the share that really were."),
            ("Busy: recall", _pct(busy["recall"]), "Of the shows that really were busy, the share the model called busy."),
            ("Busy: F1", f"{busy['f1']:.3f}", "Harmonic mean of busy precision and busy recall."),
            ("MAE (points)", f"{reg['mae']:.2f}", "Average absolute miss in occupancy points."),
            ("R2", f"{reg['r2']:.3f}", "Share of the variation between shows explained (1 = perfect, 0 = no better than the average)."),
            ("Latency p50", "not measured" if lat is None else f"{lat['single']['p50_ms']:.1f} ms",
             "Median time of one single-query call (in-process compute; press 'Measure latency' in the Latency section).")]
    per_row = 4 if narrow else 7
    with kpi_box:
        for i in range(0, len(kpis), per_row):
            cols = st.columns(len(kpis[i:i + per_row]))
            for col, (label, value, hint) in zip(cols, kpis[i:i + per_row]):
                col.metric(label, value, help=hint)
    return P


# ------------------------------------------------------------------------------------------------ the whole results view
RESULT_COLUMNS = ["record_id", "date", "cinema_code", "film_code", "planned_shows", "actual", "predicted", "error", "abs_error",
                  "hist_segment", "evidence", "category"]


def _scatter(res: pd.DataFrame, model: str) -> alt.Chart:
    sample = res.sample(n=min(len(res), 2000), random_state=1)
    line = alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(color="#9ca3af", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
    dots = alt.Chart(sample[["actual", "predicted", "date", "cinema_code", "film_code", "hist_segment"]]).mark_circle(
        size=36, opacity=0.4, color=U.COLORS[U.series_label(model)]).encode(
        x=alt.X("actual:Q", title="Actual occupancy (%)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("predicted:Q", title="Predicted occupancy (%)", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("date:T", title="Date"), "cinema_code:N", "film_code:N", alt.Tooltip("actual:Q", format=".1f"),
                 alt.Tooltip("predicted:Q", format=".1f"), "hist_segment:N"])
    return (line + dots).properties(height=320)


def _csv(df: pd.DataFrame) -> bytes:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out.to_csv(index=False).encode("utf-8")


def render_results(frames: dict, ctx: str, history: pd.DataFrame, file_stub: str, extras: bool = True) -> dict | None:
    """The same results view on every tab: the metrics panel per model, then (extras) predicted vs actual, a scatter and a table.

    `frames` maps model name -> results frame (actual, predicted, hist_segment, ... as `render_panel` reads). `ctx` prefixes every
    widget key. Returns {model: frame with a category column}, or None when the limits are invalid.
    """
    params = metric_controls(ctx)
    definitions_expander()
    if params is None:
        return None
    models = list(frames)
    narrow = len(models) == 2
    cols = st.columns(len(models)) if narrow else [st.container()]
    views = {}
    for col, m in zip(cols, models):
        res = frames[m].copy()
        res["category"] = K.certainty_categories(res["actual"].to_numpy(), res["predicted"].to_numpy(),
                                                 params["sure_max"], params["unsure_max"]).astype(str).to_numpy()
        views[m] = res
        with col:
            q = pd.DataFrame({"cinema_code": res["cinema_code"].astype(int).to_numpy(), "film_code": res["film_code"].astype(float).to_numpy(),
                              "date": res["date"].to_numpy(), "planned_shows": res["planned_shows"].astype(int).to_numpy()})
            render_panel(res, f"{ctx}_{m}", params, runner=make_latency_runner(history, q, m), narrow=narrow,
                         title=f"Model {m}" if narrow else None)
    if not extras:
        return views
    st.markdown("**Predicted vs actual**")
    daily = [pd.DataFrame({"date": g.index, "series": "Actual", "value": g["actual"].to_numpy()})
             for g in [views[models[0]].groupby("date")[["actual", "predicted"]].mean()]]
    for m in models:
        g = views[m].groupby("date")[["actual", "predicted"]].mean()
        daily.append(pd.DataFrame({"date": g.index, "series": U.series_label(m), "value": g["predicted"].to_numpy()}))
    U.show_chart(U.occupancy_chart(pd.concat(daily, ignore_index=True)))
    st.caption("Daily average over all scored shows. Averages are much easier to get right than single shows.")
    sc = st.columns(len(models))
    for col, m in zip(sc, models):
        with col:
            st.markdown(f"Sample of shows, model {m}")
            U.show_chart(_scatter(views[m], m))
    st.caption("Each dot is one show (up to 2,000 shown). On the dashed line = perfect.")
    which = models[0] if len(models) == 1 else st.selectbox("Results table for", models, key=f"{ctx}_table_model",
                                                            format_func=lambda m: M.MODEL_LABELS[m])
    out = views[which][[c for c in RESULT_COLUMNS if c in views[which].columns]]
    st.dataframe(out.head(1000), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ("actual", "predicted", "error", "abs_error")})
    st.caption(f"All {len(out):,} rows are shown. The download has them too." if len(out) <= 1000 else
               f"First 1,000 of {len(out):,} rows. The download has all of them.")
    st.download_button("Download the results (CSV)", _csv(out), file_name=f"{file_stub}_{which}.csv", mime="text/csv", key=f"{ctx}_dl_results")
    return views
