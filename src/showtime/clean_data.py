"""DVC stage `clean`: raw parquet -> cleaned parquet + cleaning report (`python -m showtime.clean_data`)."""
from __future__ import annotations

import json
import logging

import pandas as pd

from showtime.cleaning import clean
from showtime.config import load_params, resolve
from showtime.eda import jsonable
from showtime.validate import validate_clean

log = logging.getLogger("showtime.clean_data")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    params = load_params()
    paths = params["contract"]["paths"]
    raw = pd.read_parquet(resolve(paths["raw"]))
    df, report = clean(raw, params)

    failures = validate_clean(df, params)
    report["validation_failures"] = failures
    if failures:
        raise SystemExit("validate_clean failed:\n  " + "\n  ".join(failures))

    out = resolve(paths["clean"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    rep = resolve(paths["cleaning_report"])
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(jsonable(report), indent=2) + "\n", encoding="utf-8")
    log.info("cleaned %d -> %d rows, wrote %s and %s", report["rows_raw"], report["rows_final"], out, rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
