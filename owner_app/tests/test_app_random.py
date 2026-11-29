"""AppTest: the four tabs, the Random dataset lab end to end, the metrics panel, the real backtest panel and the real holdout button."""
import math
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import model_access as M
import random_data as RD

APP = str(Path(__file__).resolve().parents[1] / "studio.py")
V2_LABEL, BOTH = M.MODEL_LABELS[M.V2], "Compare both"
LABELS = ["Low (<10%)", "Medium (10-30%)", "High (30-60%)", "Very high (60%+)"]
REAL_TAB, RANDOM_TAB = 1, 2
CATS = ("Sure", "Unsure", "Wrong")


def _num(s):
    return float(str(s).replace(",", "").replace("%", "").split()[0])


def _tab(app, i):
    return app.tabs[i]


def _setup_small(app, cinemas=8, days=45):
    tab = _tab(app, RANDOM_TAB)
    tab.number_input(key="rnd_n_cinemas").set_value(cinemas)
    tab.number_input(key="rnd_n_films").set_value(6)
    tab.number_input(key="rnd_n_days").set_value(days)
    return app


def _generate_and_run(app, label=None):
    """One button now generates the dataset and runs the chosen model."""
    if label:
        app.tabs[RANDOM_TAB].radio(key="rnd_model").set_value(label).run()
    app.tabs[RANDOM_TAB].button(key="rnd_btn_generate").click().run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def _metrics(tab, label):
    return [m for m in tab.metric if m.label == label]


def _counts(tab):
    return {c: int(_num(_metrics(tab, c)[0].value)) for c in CATS}


@pytest.fixture()
def at():
    app = AppTest.from_file(APP, default_timeout=300)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


@pytest.fixture()
def ran(at):
    return _generate_and_run(_setup_small(at))


def test_four_tabs_render_in_order(at):
    assert [t.label for t in at.tabs] == ["Simulate my hall", "A real hall from the data", "Random dataset lab", "About and how to read"]
    tab = _tab(at, RANDOM_TAB)
    assert tab.button(key="rnd_btn_generate").label == "Generate dataset and run the model"
    assert tab.button(key="rnd_btn_fill").label == "Fill from real data statistics"
    assert any("synthetic" in i.value.lower() for i in tab.info)
    assert tab.number_input(key="rnd_n_cinemas").value == 40 and tab.number_input(key="rnd_n_days").value == 120
    assert tab.number_input(key="rnd_seed").value == 7 and tab.toggle(key="rnd_match_real").value is False
    assert not [b for b in tab.button if b.key == "rnd_btn_run"]                       # no second button: one press does both
    main = {"rnd_n_cinemas", "rnd_n_films", "rnd_n_days", "rnd_mean_occupancy", "rnd_noise", "rnd_sellout_prob", "rnd_seed"}
    adv = next(e for e in tab.expander if e.label.startswith("Advanced settings"))
    assert main.isdisjoint({n.key for n in adv.number_input})                            # the seven main controls sit outside Advanced
    assert {"rnd_half_life", "rnd_seats_median", "rnd_weekend_uplift"} <= {n.key for n in adv.number_input}
    assert [r.label for r in at.radio if r.label == "Model"] == ["Model", "Model"]       # the old tabs keep theirs
    assert "Sure / Unsure / Wrong" in " ".join(m.value for m in at.tabs[3].markdown)


def test_generate_shows_the_dataset_preview_and_download(at):
    _setup_small(at)
    at.tabs[RANDOM_TAB].button(key="rnd_btn_generate").click().run()
    assert not at.exception
    tab = _tab(at, RANDOM_TAB)
    df = at.session_state["rnd_data"]
    assert list(df.columns) == RD.CLEAN_COLUMNS and df["cinema_code"].nunique() == 8
    assert _num(_metrics(tab, "Rows")[0].value) == len(df)
    assert any(d.value.shape[0] == 20 and "record_id" in d.value.columns for d in tab.dataframe)
    assert len(tab.get("vega_lite_chart")) >= 1
    assert any("random and synthetic" in c.value for c in tab.caption)
    assert at.session_state["rnd_results"]                                              # the model ran in the same press


def test_generate_run_panel_appears_and_the_counts_add_up(ran):
    tab = _tab(ran, RANDOM_TAB)
    df = ran.session_state["rnd_data"]
    n_expected = int((df["date"] >= df["date"].min() + pd.Timedelta(days=14)).sum())
    labels = [m.label for m in tab.metric]
    for want in ("Accuracy (bands)", "Busy: precision", "Busy: recall", "Busy: F1", "MAE (points)", "R2", "Latency p50"):
        assert want in labels, want
    assert 0 < _num(_metrics(tab, "Accuracy (bands)")[0].value) <= 100
    conf = next(d.value for d in tab.dataframe if list(d.value.columns) == LABELS and d.value.index.name == "actual")
    assert conf.to_numpy().sum() == n_expected and conf.shape == (4, 4)
    assert sum(_counts(tab).values()) == n_expected
    ev = next(d.value for d in tab.dataframe if "n" in d.value.columns and d.value.index.tolist() == ["Strong", "Medium", "Weak"])
    assert ev["n"].sum() == n_expected
    assert math.isfinite(float(_metrics(tab, "R2")[0].value)) and _metrics(tab, "Latency p50")[0].value.endswith("ms")             # measured automatically
    text = " ".join(" ".join(m.value for e in tab.expander if e.label == "How these numbers are defined" for m in e.markdown).replace("*", "").split())
    assert "NOT a confidence score" in text and "no probability and no confidence" in text
    assert len(tab.get("vega_lite_chart")) >= 5
    results = ran.session_state["rnd_results"]["v1"]
    assert len(results) == n_expected and results["predicted"].between(0, 100).all()


def test_changing_the_sure_and_unsure_limits_changes_the_counts(ran):
    before = _counts(_tab(ran, RANDOM_TAB))
    ran.tabs[RANDOM_TAB].number_input(key="rnd_sure").set_value(2.0)
    ran.tabs[RANDOM_TAB].number_input(key="rnd_unsure").set_value(4.0).run()
    assert not ran.exception
    after = _counts(_tab(ran, RANDOM_TAB))
    assert sum(after.values()) == sum(before.values()) and after != before
    assert after["Sure"] < before["Sure"] and after["Wrong"] > before["Wrong"]
    res = ran.session_state["rnd_results"]["v1"]                                         # exact check against the results frame
    assert after["Sure"] == int((res["abs_error"] <= 2.0).sum())
    assert after["Sure"] + after["Unsure"] == int((res["abs_error"] <= 4.0).sum())
    ran.tabs[RANDOM_TAB].button(key="rnd_reset").click().run()                           # reset to the defaults
    assert _counts(_tab(ran, RANDOM_TAB)) == before


def test_changing_the_band_edges_and_busy_threshold_changes_the_scores(ran):
    f1 = float(_metrics(_tab(ran, RANDOM_TAB), "Busy: F1")[0].value)
    ran.tabs[RANDOM_TAB].number_input(key="rnd_busy").set_value(60.0).run()
    assert not ran.exception
    assert float(_metrics(_tab(ran, RANDOM_TAB), "Busy: F1")[0].value) != f1
    ran.tabs[RANDOM_TAB].number_input(key="rnd_e1").set_value(5.0).run()
    assert not ran.exception
    conf = next(d.value for d in _tab(ran, RANDOM_TAB).dataframe if d.value.index.name == "actual")
    assert conf.columns[0] == "Low (<5%)"


def test_measure_latency_button_fills_the_latency_table(ran):
    ran.tabs[RANDOM_TAB].number_input(key="rnd_v1_lat_n").set_value(10)
    ran.tabs[RANDOM_TAB].button(key="rnd_v1_lat_btn").click().run()
    assert not ran.exception, [e.value for e in ran.exception]
    tab = _tab(ran, RANDOM_TAB)
    lat = next(d.value for d in tab.dataframe if "p95 (ms)" in d.value.columns)
    assert lat["p50 (ms)"].iloc[0] <= lat["p95 (ms)"].iloc[0] <= lat["Max (ms)"].iloc[0] and lat["Rows per second"].iloc[1] > 0
    assert _metrics(tab, "Latency p50")[0].value.endswith("ms")
    assert any("network and JSON overhead" in c.value for c in tab.caption)


def test_compare_both_models_side_by_side(at):
    status = M.model_status()
    if not status[M.V2][0]:
        pytest.skip(status[M.V2][1])
    _setup_small(at)
    _generate_and_run(at, label=BOTH)
    tab = _tab(at, RANDOM_TAB)
    assert set(at.session_state["rnd_results"]) == {"v1", "v2"}
    for name in ("Accuracy (bands)", "Sure", "MAE (points)"):
        assert len(_metrics(tab, name)) == 2, name
    n = len(at.session_state["rnd_results"]["v1"])
    assert sum(int(_num(m.value)) for c in CATS for m in _metrics(tab, c)) == 2 * n
    assert len(tab.get("vega_lite_chart")) >= 10


def test_v2_alone_runs(at):
    if not M.model_status()[M.V2][0]:
        pytest.skip("v2 not loadable")
    _setup_small(at)
    _generate_and_run(at, label=V2_LABEL)
    assert set(at.session_state["rnd_results"]) == {"v2"} and len(_metrics(_tab(at, RANDOM_TAB), "Sure")) == 1


def test_max_rows_cap_is_announced(at):
    _setup_small(at, cinemas=15, days=60)
    at.tabs[RANDOM_TAB].number_input(key="rnd_max_rows").set_value(1000)
    at.tabs[RANDOM_TAB].button(key="rnd_btn_generate").click().run()
    assert not at.exception
    assert any("random sample of 1,000" in i.value for i in _tab(at, RANDOM_TAB).info)
    assert sum(_counts(_tab(at, RANDOM_TAB)).values()) == 1000


def test_fill_from_real_statistics_sets_valid_controls(at):
    _tab(at, RANDOM_TAB).button(key="rnd_btn_fill").click().run()
    assert not at.exception, [e.value for e in at.exception]
    tab = _tab(at, RANDOM_TAB)
    assert any("filled from the real data" in s.value for s in tab.success)
    for key, name in (("rnd_seats_median", "seats_median"), ("rnd_shows_mean", "shows_mean"), ("rnd_mean_occupancy", "mean_occupancy"),
                      ("rnd_price_median", "price_median"), ("rnd_films_per_cinema_day", "films_per_cinema_day")):
        lo, hi = RD.RANGES[name]
        assert lo <= tab.number_input(key=key).value <= hi
    assert 210 <= tab.number_input(key="rnd_seats_median").value <= 230 and tab.number_input(key="rnd_shows_mean").value == 3.0
    assert 18 <= tab.number_input(key="rnd_mean_occupancy").value <= 22
    tab.number_input(key="rnd_n_cinemas").set_value(10)
    tab.button(key="rnd_btn_generate").click().run()                                    # the filled spec generates fine
    assert not at.exception and at.session_state["rnd_data"].shape[0] > 0


def test_bad_parameters_show_messages_instead_of_crashing(at):
    tab = _tab(at, RANDOM_TAB)
    tab.number_input(key="rnd_n_cinemas").set_value(300)
    tab.number_input(key="rnd_n_days").set_value(300)
    tab.number_input(key="rnd_n_films").set_value(60)
    tab.number_input(key="rnd_films_per_cinema_day").set_value(30.0)
    tab.button(key="rnd_btn_generate").click().run()
    assert not at.exception
    assert any("lab limit" in e.value for e in _tab(at, RANDOM_TAB).error)
    assert "rnd_data" not in at.session_state or at.session_state["rnd_data"] is None
    at2 = AppTest.from_file(APP, default_timeout=300).run()                              # a warm-up as long as the data
    _setup_small(at2, days=30)
    at2.tabs[RANDOM_TAB].number_input(key="rnd_warmup").set_value(40)
    at2.tabs[RANDOM_TAB].button(key="rnd_btn_generate").click().run()
    assert not at2.exception
    assert any("warm-up" in e.value for e in at2.tabs[RANDOM_TAB].error)


def test_bad_sure_unsure_limits_and_edges_show_a_message(ran):
    ran.tabs[RANDOM_TAB].number_input(key="rnd_sure").set_value(12.0).run()            # 12 > unsure (10)
    assert not ran.exception
    assert any("'Sure' limit" in e.value for e in _tab(ran, RANDOM_TAB).error)
    assert not _metrics(_tab(ran, RANDOM_TAB), "Accuracy (bands)")                       # no panel on invalid limits
    ran.tabs[RANDOM_TAB].number_input(key="rnd_sure").set_value(5.0)
    ran.tabs[RANDOM_TAB].number_input(key="rnd_e2").set_value(5.0).run()                # edges 10, 5, 60: not increasing
    assert not ran.exception
    assert any("strictly increasing" in e.value for e in _tab(ran, RANDOM_TAB).error)


def test_regenerating_with_a_new_seed_scores_the_new_dataset(ran):
    old = ran.session_state["rnd_results"]["v1"]["actual"].to_numpy().copy()
    ran.tabs[RANDOM_TAB].number_input(key="rnd_seed").set_value(11)
    ran.tabs[RANDOM_TAB].button(key="rnd_btn_generate").click().run()
    assert not ran.exception and ran.session_state["rnd_spec"].seed == 11
    new = ran.session_state["rnd_results"]["v1"]["actual"].to_numpy()
    assert len(new) > 0 and (len(new) != len(old) or (new != old).any())
    assert len(_metrics(_tab(ran, RANDOM_TAB), "Sure")) == 1


# ---------------------------------------------------------------- the real tab
def test_real_backtest_shows_the_same_full_panel_as_the_random_lab(at):
    _tab(at, REAL_TAB).radio(key="real_mode").set_value("Backtest").run()
    assert not at.exception, [e.value for e in at.exception]
    tab = _tab(at, REAL_TAB)
    for want in ("Accuracy (bands)", "Busy: precision", "Busy: recall", "Busy: F1", "MAE (points)", "R2", "Latency p50", "Sure", "Unsure", "Wrong"):
        assert len(_metrics(tab, want)) >= 1, want
    conf = next(d.value for d in tab.dataframe if d.value.index.name == "actual")
    assert sum(_counts(tab).values()) == conf.to_numpy().sum() > 0
    assert _metrics(tab, "Latency p50")[0].value.endswith("ms")
    assert len(tab.get("vega_lite_chart")) >= 5                                         # heatmap, stacked bars, daily line, scatter
    assert any(b.label == "Download the results (CSV)" for b in tab.get("download_button"))


def test_real_holdout_button_reproduces_the_projects_numbers(at):
    tab = _tab(at, REAL_TAB)
    assert tab.button(key="btn_holdout").label == "Evaluate on the full real holdout (1 Oct-4 Nov 2018, all shows)"
    tab.button(key="btn_holdout").click().run()
    assert not at.exception, [e.value for e in at.exception]
    tab = _tab(at, REAL_TAB)
    assert _num(_metrics(tab, "MAE (points)")[0].value) == pytest.approx(8.9478, abs=0.01)
    assert sum(_counts(tab).values()) == 22125
    conf = next(d.value for d in tab.dataframe if d.value.index.name == "actual")
    assert conf.to_numpy().sum() == 22125
    within = next(d.value for d in tab.dataframe if "Within (points)" in d.value.columns).set_index("Within (points)")
    assert within.loc["5", "Share of shows %"] == pytest.approx(53.9, abs=0.05)
    assert within.loc["10", "Share of shows %"] == pytest.approx(71.6, abs=0.05)


def test_surprise_sellouts_is_a_main_control_and_a_low_mean_is_warned_about(at):
    tab = _tab(at, RANDOM_TAB)
    assert not any("almost every show" in w.value for w in tab.warning)                  # the default average (20%) is fine
    tab.number_input(key="rnd_mean_occupancy").set_value(3.0).run()
    assert any("almost every show" in w.value for w in _tab(at, RANDOM_TAB).warning)
    _setup_small(at)
    at.tabs[RANDOM_TAB].number_input(key="rnd_sellout_prob").set_value(0.0)
    at.tabs[RANDOM_TAB].button(key="rnd_btn_generate").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["rnd_spec"].sellout_prob == 0.0
