"""Write reports/findings.yaml from the numbers the pipeline computed (real OpenML Cinema-Tickets data)."""
from __future__ import annotations

import math
from pathlib import Path

import yaml

HEADER = """# MP307 findings --- written by `python -m showtime.monitor` from real runs.
# Data: the real OpenML Cinema-Tickets dataset (OpenML 43388, daily film x cinema x date rows), used with faculty approval.
# Group column: cinema_size_band (small / medium / large / unknown), a tertile of the per-cinema seats_per_show estimate.
# Every value below comes from code in src/showtime on our own data files.
"""

# the keys each data issue may carry (everything else in reports/data_issues.json stays out of the form)
ISSUE_KEYS = {
    "leaking_column": ["column"],
    "unit_mixup": ["column", "group_value", "factor"],
    "sentinel_value": ["column", "value", "count"],
    "duplicate_rows": ["count"],
    "stuck_sensor": ["column", "start_date", "end_date"],
    "target_typos": ["count"],
    "spelling_variants": ["column", "true_levels"],
}
DATE_KEYS = ("start_date", "end_date")
GROUP_BANDS = ("small", "medium", "large", "unknown")
TRACKING_KEYS = ("experiment_name", "best_run_id", "registered_model_name", "champion_version")
MONITORING_KEYS = ("psi", "most_drifted_feature", "mae_by_group", "worst_served_group", "mae_v1_on_check",
                   "mae_v2_on_check", "decision")


def _issue_block(name: str, found: dict) -> dict:
    block = {"present": bool(found["present"])}
    for key in ISSUE_KEYS[name]:
        value = found.get(key) if found["present"] else None
        if key in DATE_KEYS and value is not None:
            value = str(value)[:10]                      # dates are quoted strings in the YAML
        if found["present"] and value is None:
            raise ValueError(f"data issue {name!r} is present but {key!r} is missing")
        block[key] = value
    return block


def _is_bad(x) -> bool:
    return x is None or (isinstance(x, float) and not math.isfinite(x))


def _round(x, digits=4):
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    if isinstance(x, float):
        return round(x, digits)
    return x


def _tracking_block(tracking: dict) -> dict:
    block = {k: tracking[k] for k in TRACKING_KEYS}
    block["champion_version"] = int(block["champion_version"])
    bad = [k for k, v in block.items() if _is_bad(v)]
    if bad:
        raise ValueError(f"findings values missing or NaN: tracking.{bad}")
    return block


def _monitoring_block(monitoring: dict) -> dict:
    mon = {k: monitoring[k] for k in MONITORING_KEYS}
    mon["psi"] = {str(k): float(v) for k, v in mon["psi"].items()}
    mon["mae_by_group"] = {b: monitoring["mae_by_group"].get(b) for b in GROUP_BANDS}
    for key in ("mae_v1_on_check", "mae_v2_on_check"):
        mon[key] = float(mon[key])
    mon = _round(mon)
    flat = {**{k: v for k, v in mon.items() if not isinstance(v, dict)},
            **{f"psi.{k}": v for k, v in mon["psi"].items()},
            **{f"mae_by_group.{k}": v for k, v in mon["mae_by_group"].items()}}
    bad = [k for k, v in flat.items() if _is_bad(v)]
    if bad:
        raise ValueError(f"findings values missing or NaN: monitoring.{bad}")
    return mon


def build_findings(group_id: str, problem_id: str, issues: dict, tracking: dict, monitoring: dict) -> dict:
    """The findings document (plain dicts). Raises if a required value is missing or NaN.

    Empty `tracking` / `monitoring` dicts are passed through empty (used by the data-check tests).
    """
    tracking_block = _tracking_block(tracking) if tracking else {}
    mon = _monitoring_block(monitoring) if monitoring else {}
    return {
        "group_id": group_id,
        "problem_id": problem_id,
        "data_issues": {n: _issue_block(n, issues[n]) for n in ISSUE_KEYS},
        "tracking": tracking_block,
        "monitoring": mon,
    }


def write_findings(findings: dict, path) -> None:
    path = Path(path)
    text = HEADER + yaml.safe_dump(findings, sort_keys=False, default_flow_style=False, allow_unicode=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
