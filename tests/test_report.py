import math

import pytest
import yaml

from showtime import report

ISSUES = {
    "leaking_column": {"present": True, "column": "capacity", "also": ["ticket_price"]},
    "unit_mixup": {"present": False, "column": "x", "group_value": None, "factor": None},
    "sentinel_value": {"present": True, "column": "capacity", "value": -2, "count": 54},
    "duplicate_rows": {"present": True, "count": 106},
    "stuck_sensor": {"present": True, "column": "occu_perc", "start_date": "2018-09-29", "end_date": "2018-10-13"},
    "target_typos": {"present": False, "count": None, "n_over_100": 164},
    "spelling_variants": {"present": False, "column": None, "true_levels": None},
}
TRACKING = {"experiment_name": "e", "best_run_id": "abc", "registered_model_name": "m", "champion_version": "1"}
MON = {"psi": {"dow": 0.01, "occu_perc": 0.2}, "most_drifted_feature": "dow",
       "mae_by_group": {"small": 10.123456, "medium": 8.0, "large": 4.0, "unknown": 9.0},
       "worst_served_group": "small", "mae_v1_on_check": 8.12345678, "mae_v2_on_check": 8.0, "decision": "keep"}


def test_build_findings_shape_and_no_nulls_where_present():
    f = report.build_findings("G115", "MP307", ISSUES, TRACKING, MON)
    assert f["group_id"] == "G115" and f["problem_id"] == "MP307"
    assert list(f["data_issues"]) == list(report.ISSUE_KEYS)
    for name, block in f["data_issues"].items():
        assert set(block) == {"present", *report.ISSUE_KEYS[name]}
        if block["present"]:
            assert all(v is not None for v in block.values()), name
        else:
            assert all(v is None for k, v in block.items() if k != "present"), name
    assert f["data_issues"]["unit_mixup"] == {"present": False, "column": None, "group_value": None, "factor": None}
    assert f["tracking"]["champion_version"] == 1 and isinstance(f["tracking"]["champion_version"], int)
    assert f["monitoring"]["mae_by_group"] == {"small": 10.1235, "medium": 8.0, "large": 4.0, "unknown": 9.0}
    assert f["monitoring"]["mae_v1_on_check"] == 8.1235


def test_findings_yaml_roundtrip_quotes_dates_and_has_header(tmp_path):
    f = report.build_findings("G115", "MP307", ISSUES, TRACKING, MON)
    path = tmp_path / "sub" / "findings.yaml"
    report.write_findings(f, path)
    text = path.read_text(encoding="utf-8")
    assert "cinema_size_band" in text.split("group_id")[0] and "OpenML Cinema-Tickets" in text and "faculty" in text
    back = yaml.safe_load(text)
    assert back == f
    assert back["data_issues"]["stuck_sensor"]["start_date"] == "2018-09-29"     # a string, not a date object


def test_present_issue_with_missing_field_is_rejected():
    bad = {**ISSUES, "duplicate_rows": {"present": True, "count": None}}
    with pytest.raises(ValueError):
        report.build_findings("G115", "MP307", bad, TRACKING, MON)


def test_nan_or_missing_group_is_rejected():
    bad = {**MON, "mae_by_group": {"small": 1.0, "medium": math.nan, "large": 2.0, "unknown": 3.0}}
    with pytest.raises(ValueError):
        report.build_findings("G115", "MP307", ISSUES, TRACKING, bad)
    bad = {**MON, "mae_by_group": {"small": 1.0, "medium": 1.0, "large": 2.0}}
    with pytest.raises(ValueError):
        report.build_findings("G115", "MP307", ISSUES, TRACKING, bad)
