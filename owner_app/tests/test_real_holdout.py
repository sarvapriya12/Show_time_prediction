"""The full real holdout (1 Oct - 4 Nov 2018, every show) through the app's vectorised path reproduces the project's numbers."""
import math

import numpy as np
import pandas as pd
import pytest

import metrics as K
import model_access as M
import real_data as R


@pytest.fixture(scope="module")
def ho_v1():
    return R.holdout_eval_cached(M.V1)


def test_holdout_v1_reproduces_the_projects_numbers(ho_v1):
    assert len(ho_v1) == 22125
    reg = K.regression_report(ho_v1["actual"], ho_v1["predicted"])
    assert reg["mae"] == pytest.approx(8.9478, abs=0.01)
    assert round(reg["within_5"] * 100, 1) == 53.9 and round(reg["within_10"] * 100, 1) == 71.6
    assert reg["median_ae"] == pytest.approx(4.26, abs=0.01)
    assert reg["r2"] == pytest.approx(0.54, abs=0.01)
    assert ho_v1["date"].min() == pd.Timestamp("2018-10-01") and ho_v1["date"].max() == pd.Timestamp("2018-11-04")
    assert ho_v1["record_id"].is_unique and ho_v1["predicted"].between(0, 100).all()


def test_holdout_panel_numbers_are_consistent(ho_v1):
    P = K.full_metrics_panel(ho_v1)
    assert P["n"] == 22125 and P["bands"]["confusion"].to_numpy().sum() == 22125
    assert P["categories"]["overall"]["count"].sum() == 22125
    ct = P["categories"]["by_evidence"]
    assert ct["n"].sum() == 22125 and list(ct.index) == ["Strong", "Medium", "Weak"]
    assert P["categories"]["by_segment"]["n"].sum() == 22125
    c = P["categories"]["overall"]["count"]
    assert c["Sure"] / 22125 == pytest.approx((ho_v1["abs_error"] <= 5).mean())            # Sure = within 5 points
    assert (c["Sure"] + c["Unsure"]) / 22125 == pytest.approx((ho_v1["abs_error"] <= 10).mean())
    for k in ("accuracy", "precision", "recall", "f1"):
        assert math.isfinite(P["busy"][k]) and 0 <= P["busy"][k] <= 1
    assert (ho_v1["evidence"] == K.evidence_strength(ho_v1).astype(str)).all()


def test_holdout_prediction_equals_the_one_query_at_a_time_path_for_a_few_rows(ho_v1):
    history = M.get_snapshot()[0]
    for i in (0, 7000, 22124):
        r = ho_v1.iloc[i]
        q = pd.DataFrame({"cinema_code": [int(r["cinema_code"])], "film_code": [float(r["film_code"])], "date": [r["date"]],
                          "planned_shows": [int(r["planned_shows"])]})
        assert M.predict_queries(history, q, M.V1)["prediction"].iloc[0] == pytest.approx(r["predicted"], abs=1e-9)


def test_holdout_uses_only_history_up_to_seven_days_before(ho_v1):
    """Tamper every history row dated after D-7 for one holdout day D: that day's predictions do not move."""
    history = M.get_snapshot()[0].copy()
    D = pd.Timestamp("2018-10-20")
    late = history["date"] > D - pd.Timedelta(days=7)
    keep_shows = late & (history["date"] != D)
    rng = np.random.default_rng(1)
    history.loc[late, "occu_perc"] = rng.uniform(0, 100, int(late.sum()))
    history.loc[keep_shows, "show_time"] = 9
    cinemas = ho_v1.loc[ho_v1["date"] == D, "cinema_code"].unique()[:15]
    day = ho_v1[(ho_v1["date"] == D) & ho_v1["cinema_code"].isin(cinemas)]
    q = pd.DataFrame({"cinema_code": day["cinema_code"].astype(int).to_numpy(), "film_code": day["film_code"].astype(float).to_numpy(),
                      "date": day["date"].to_numpy(), "planned_shows": day["planned_shows"].astype(int).to_numpy()})
    again = M.predict_queries(history, q, M.V1)["prediction"].to_numpy()
    assert len(q) > 0 and np.array_equal(again, day["predicted"].to_numpy())
