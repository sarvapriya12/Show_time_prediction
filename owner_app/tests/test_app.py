"""The Streamlit app, driven headlessly with streamlit.testing.v1.AppTest."""
import math
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import model_access as M
import simulator as S

APP = str(Path(__file__).resolve().parents[1] / "studio.py")
V1_LABEL, V2_LABEL, BOTH = M.MODEL_LABELS[M.V1], M.MODEL_LABELS[M.V2], "Compare both"


@pytest.fixture()
def at():
    app = AppTest.from_file(APP, default_timeout=180)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def _find(tab, column):
    """The first dataframe in `tab` that has `column` (the planned-shows editors are dataframes too)."""
    for d in tab.dataframe:
        if column in d.value.columns:
            return d.value
    raise AssertionError(f"no table with column {column!r}")


def _day_table(app):
    """The day-by-day table of tab 1 after a simulation."""
    return _find(app.tabs[0], "Suggestion")


def test_app_runs_and_every_tab_renders(at):
    assert at.title[0].value.endswith("Cinema Owner Studio")
    assert [t.label for t in at.tabs] == ["Simulate my hall", "A real hall from the data", "Random dataset lab",
                                       "About and how to read"]
    assert at.tabs[0].button(key="btn_simulate").label == "Simulate and forecast"
    assert at.tabs[0].selectbox(key="preset").value == "Steady family film"
    assert at.tabs[1].selectbox(key="real_cinema").value in M.get_snapshot()[0]["cinema_code"].unique()
    assert "How far to trust it" in at.tabs[3].markdown[0].value and "9 percentage points" in at.tabs[3].markdown[0].value
    assert [r.label for r in at.radio if r.label == "Model"] == ["Model", "Model"]


def test_simulate_button_produces_a_table_and_a_chart(at):
    at.tabs[0].checkbox(key="rolling").uncheck()                         # the plain forecast: the stale-data note applies
    at.tabs[0].button(key="btn_simulate").click().run()
    assert not at.exception
    table = _day_table(at)
    assert len(table) == 14
    for col in ["Date", "Weekday", "Planned shows", "Predicted occupancy % (v1)", "Expected tickets", "Expected revenue",
                "Suggestion", "Data age (days)"]:
        assert col in table.columns
    assert "Simulated truth %" not in table.columns                      # hidden until revealed
    assert table["Predicted occupancy % (v1)"].between(0, 100).all()
    assert set(table["Suggestion"]) <= {"Consider adding a show", "Consider cutting a show", "Keep as planned"}
    exp = table["Predicted occupancy % (v1)"] / 100 * 200 * table["Planned shows"]
    assert (table["Expected tickets"] - exp).abs().max() < 1e-9
    assert (table["Expected revenue"] - exp * 200.0).abs().max() < 1e-6
    assert len(at.tabs[0].get("vega_lite_chart")) == 1
    assert [m.label for m in at.tabs[0].metric][:3] == ["Average predicted occupancy", "Total expected tickets", "Total expected revenue"]
    assert any("Forecast days 8 to 14" in i.value for i in at.tabs[0].info)       # stale-data note


def test_reveal_truth_adds_the_truth_and_the_scores(at):
    at.tabs[0].button(key="btn_simulate").click().run()
    at.tabs[0].checkbox(key="reveal").check().run()
    assert not at.exception
    table = _day_table(at)
    sc = S.scenario_from_preset("Steady family film")
    assert table["Simulated truth %"].tolist() == S.generate_truth(sc)["occu_perc"].tolist()
    labels = [m.label for m in at.tabs[0].metric]
    assert {"Mean absolute error", "Days within 5 points", "Sell-outs missed"} <= set(labels)
    mae = next(m for m in at.tabs[0].metric if m.label == "Mean absolute error").value
    assert math.isfinite(float(mae.split()[0]))


def test_preset_selector_fills_the_controls_and_edits_switch_to_custom(at):
    for name, preset in S.PRESETS.items():
        at.tabs[0].selectbox(key="preset").select(name).run()
        assert not at.exception
        assert at.tabs[0].slider(key="peak").value == preset["peak"]
        assert at.tabs[0].slider(key="half_life").value == preset["half_life"]
        assert at.tabs[0].slider(key="weekend_mult").value == preset["weekend_mult"]
        assert at.tabs[0].slider(key="noise").value == preset["noise"]
        assert at.tabs[0].slider(key="surprise_prob").value == preset["surprise_prob"]
        assert at.tabs[0].number_input(key="days_since_open").value == preset["days_since_open"]
        assert at.tabs[0].select_slider(key="background").value == preset["background"]
    at.tabs[0].slider(key="peak").set_value(33.0).run()
    assert at.tabs[0].selectbox(key="preset").value == "Custom"
    assert at.tabs[0].slider(key="peak").value == 33.0


def test_different_presets_give_different_forecasts(at):
    out = {}
    for name in ("Blockbuster opening", "Quiet month"):
        at.tabs[0].selectbox(key="preset").select(name).run()
        at.tabs[0].button(key="btn_simulate").click().run()
        out[name] = _day_table(at)["Predicted occupancy % (v1)"].mean()
    assert out["Blockbuster opening"] > out["Quiet month"] + 5


def test_v2_alone_and_compare_both_work():
    status = M.model_status()
    if not status[M.V2][0]:
        pytest.skip(status[M.V2][1])
    app = AppTest.from_file(APP, default_timeout=180).run()
    app.tabs[0].radio(key="model_sim").set_value(V2_LABEL).run()
    app.tabs[0].button(key="btn_simulate").click().run()
    assert not app.exception
    t2 = _day_table(app)
    assert "Predicted occupancy % (v2)" in t2.columns and "Predicted occupancy % (v1)" not in t2.columns
    assert t2["Predicted occupancy % (v2)"].between(0, 100).all()
    app.tabs[0].radio(key="model_sim").set_value(BOTH).run()
    assert not app.exception
    tb = _day_table(app)
    assert {"Predicted occupancy % (v1)", "Predicted occupancy % (v2)"} <= set(tb.columns)
    spec = app.tabs[0].get("vega_lite_chart")[0].proto.spec
    assert "Predicted (v1)" in spec and "Predicted (v2)" in spec


def test_compare_all_scenarios_runs_every_preset(at):
    at.tabs[0].button(key="btn_compare").click().run()
    assert not at.exception
    table = _find(at.tabs[0], "Scenario")
    assert list(table["Scenario"]) == list(S.PRESETS) and set(table["Model"]) == {"v1"}
    assert {"Avg predicted %", "Avg simulated truth %", "MAE (points)", "Days within 5 points %", "Missed sell-outs"} <= set(table.columns)
    assert table["MAE (points)"].map(math.isfinite).all()
    assert len(at.tabs[0].get("vega_lite_chart")) == 1


def test_bad_input_shows_messages_instead_of_crashing(at):
    at.tabs[0].button(key="btn_simulate").click().run()
    at.tabs[0].number_input(key="hi_thr").set_value(5.0).run()           # 'add' threshold below the 'cut' threshold (10)
    assert not at.exception
    assert any("lower than" in w.value for w in at.tabs[0].warning)
    at.tabs[0].number_input(key="seats").set_value(1).run()              # a one-seat hall still works
    assert not at.exception
    at.tabs[1].radio(key="real_mode").set_value("Backtest").run()
    cinema = at.tabs[1].selectbox(key="real_cinema").value
    at.tabs[1].date_input(key=f"real_range_{cinema}").set_value((pd.Timestamp("2018-02-22").date(), pd.Timestamp("2018-03-02").date())).run()
    assert not at.exception
    assert any("must start on or after" in e.value for e in at.tabs[1].error)


def test_real_hall_forecast_has_28_days_and_the_segment(at):
    t = _find(at.tabs[1], "Cold start")
    assert len(t) == 28
    assert {"History segment", "Cold start", "Data age (days)", "Predicted occupancy % (v1)"} <= set(t.columns)
    assert t["Predicted occupancy % (v1)"].between(0, 100).all()
    assert t["Date"].iloc[0] == pd.Timestamp("2018-11-05").date()
    cinema = at.tabs[1].selectbox(key="real_cinema").value
    at.tabs[1].selectbox(key=f"real_film_{cinema}").select_index(0).run()
    assert not at.exception
    cold = _find(at.tabs[1], "Cold start")
    assert (cold["History segment"] == "cold_film").all() and (cold["Cold start"] == "yes").all()


def test_real_hall_backtest_returns_a_finite_mae(at):
    at.tabs[1].radio(key="real_mode").set_value("Backtest").run()
    assert not at.exception, [e.value for e in at.exception]
    mae = next(m for m in at.tabs[1].metric if m.label == "MAE (points)").value
    assert math.isfinite(float(mae)) and 0 < float(mae) < 100
    assert len(at.tabs[1].get("vega_lite_chart")) >= 5                    # panel charts, daily line chart and the show scatter
    worst = next(d.value for d in at.tabs[1].dataframe if "error (predicted - actual)" in d.value.columns)
    assert len(worst) == 10 and worst["error (predicted - actual)"].abs().is_monotonic_decreasing


def test_real_hall_backtest_with_v2_warns_about_seen_days():
    status = M.model_status()
    if not status[M.V2][0]:
        pytest.skip(status[M.V2][1])
    app = AppTest.from_file(APP, default_timeout=180).run()
    app.tabs[1].radio(key="model_real").set_value(BOTH).run()
    app.tabs[1].radio(key="real_mode").set_value("Backtest").run()
    cinema = app.tabs[1].selectbox(key="real_cinema").value
    app.tabs[1].date_input(key=f"real_range_{cinema}").set_value((pd.Timestamp("2018-09-01").date(), pd.Timestamp("2018-09-20").date())).run()
    assert not app.exception
    assert any("fitted on data up to" in w.value for w in app.tabs[1].warning)
    maes = [m for m in app.tabs[1].metric if m.label == "MAE (points)"]
    assert len(maes) == 2 and all(math.isfinite(float(m.value)) for m in maes)


def test_reveal_truth_also_shows_the_same_scoring_panel_as_the_other_tabs(at):
    at.tabs[0].button(key="btn_simulate").click().run()
    metrics = lambda label: [m for m in at.tabs[0].metric if m.label == label]            # noqa: E731
    assert not metrics("Accuracy (bands)")                                                 # hidden until the truth is revealed
    at.tabs[0].checkbox(key="reveal").check().run()
    assert not at.exception, [e.value for e in at.exception]
    for want in ("Accuracy (bands)", "Busy: precision", "Busy: recall", "Busy: F1", "MAE (points)", "R2", "Latency p50", "Sure", "Unsure", "Wrong"):
        assert len(metrics(want)) >= 1, want
    counts = sum(int(str(metrics(c)[0].value).replace(",", "")) for c in ("Sure", "Unsure", "Wrong"))
    assert counts == 14                                                                    # every forecast day lands in one category
    assert metrics("Latency p50")[0].value.endswith("ms")


def test_simulate_main_controls_are_few_and_the_film_tuning_is_collapsed(at):
    tab = at.tabs[0]
    adv = next(e for e in tab.expander if e.label.startswith("Fine-tune the film"))
    outside = {n.key for n in tab.number_input} - {n.key for n in adv.number_input}
    assert {"seats", "shows_per_day", "price", "forecast_days"} <= outside
    assert {"peak", "half_life", "noise"} <= {s.key for s in adv.slider}
    assert not ({"peak", "half_life", "noise"} & {s.key for s in tab.slider if s not in list(adv.slider)})


def test_simulate_chart_shows_only_the_selected_days(at):
    import tab_simulate as T
    at.tabs[0].button(key="btn_simulate").click().run()
    assert not at.exception, [e.value for e in at.exception]
    res = at.session_state["sim_result"]
    data = T.history_chart_data(res, ["v1"], False)
    assert set(data["series"]) == {"Predicted (v1)"}                                       # no simulated history on the chart
    assert data["date"].tolist() == res["planned"]["date"].tolist() and len(data) == 14    # exactly the selected days
    shown = T.history_chart_data(res, ["v1"], True)
    assert set(shown["series"]) == {"Predicted (v1)", "Simulated truth"} and shown["date"].isin(res["planned"]["date"]).all()


def test_rolling_forecast_does_not_go_flat_but_the_plain_forecast_does(at):
    at.tabs[0].button(key="btn_simulate").click().run()
    assert at.tabs[0].checkbox(key="rolling").value is True                                # on by default
    rolled = at.session_state["sim_result"]["preds"]["v1"]["prediction"].to_numpy()
    assert len(set(rolled[7:].round(6))) > 1                                               # days 8-14 still move
    at.tabs[0].checkbox(key="rolling").uncheck().run()
    assert any("controls changed" in w.value for w in at.tabs[0].warning)                  # the old result is flagged stale
    at.tabs[0].button(key="btn_simulate").click().run()
    plain = at.session_state["sim_result"]["preds"]["v1"]["prediction"].to_numpy()
    assert len(set(plain[7:].round(6))) == 1                                               # days 8-14 repeat the last known value
    assert (plain[:7] == rolled[:7]).all()                                                 # the first 7 days are identical either way


def test_rolling_never_lets_the_model_read_a_day_later_than_seven_days_before(at):
    at.tabs[0].button(key="btn_simulate").click().run()
    res = at.session_state["sim_result"]
    age = res["fresh"]["age_days"]
    assert (age == 0).all()                                                                # the day at the cutoff is always in the data
    assert (res["fresh"]["last_day_used"] <= res["fresh"]["cutoff"]).all()
