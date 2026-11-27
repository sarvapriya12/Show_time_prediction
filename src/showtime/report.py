"""Write reports/findings.yaml from the numbers the pipeline computed."""
from __future__ import annotations

import yaml

HEADER = """# MP307 findings --- written by `python -m showtime.monitor` from real runs.
# Every value below comes from code in src/showtime on our own data files.
"""

# the keys each data issue may carry (everything else stays out of the form)
ISSUE_KEYS = {
    "leaking_column": ["column"],
    "unit_mixup": ["column", "group_value", "factor"],
    "sentinel_value": ["column", "value", "count"],
    "duplicate_rows": ["count"],
    "stuck_sensor": ["column", "start_date", "end_date"],
    "target_typos": ["count"],
    "spelling_variants": ["column", "true_levels"],
}


def _issue_block(name: str, found: dict) -> dict:
    block = {"present": bool(found["present"])}
    for key in ISSUE_KEYS[name]:
        block[key] = found.get(key) if found["present"] else None
    return block


def build_findings(group_id: str, problem_id: str, issues: dict, tracking: dict, monitoring: dict) -> dict:
    return {
        "group_id": group_id,
        "problem_id": problem_id,
        "data_issues": {n: _issue_block(n, issues[n]) for n in ISSUE_KEYS},
        "tracking": tracking,
        "monitoring": monitoring,
    }


def write_findings(findings: dict, path) -> None:
    text = HEADER + yaml.safe_dump(findings, sort_keys=False, default_flow_style=False, allow_unicode=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
