"""Download the OpenML Cinema-Tickets dataset, verify its md5, write a canonical parquet.

Run with ``python -m showtime.ingest``. The ARFF file is tried first, then the
parquet file; whichever matches the OpenML md5 is the verified original. If
neither matches, nothing is written and the process exits with an error.
"""
from __future__ import annotations

import hashlib
import io
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

from showtime.config import load_params, resolve, sha256_of

CHUNK = 1 << 20


def download(url: str, dest: str | Path) -> Path:
    """Stream `url` into `dest` via a temp file; raise on any non-200 status."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=120) as resp:
            if resp.status != 200:
                raise RuntimeError(f"GET {url} returned HTTP {resp.status}")
            while chunk := resp.read(CHUNK):
                out.write(chunk)
        os.replace(tmp_name, dest)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return dest


def md5_of(path: str | Path) -> str:
    """MD5 hex digest of a file's raw bytes (streamed)."""
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        while chunk := fh.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify_md5(path: str | Path, expected: str) -> bool:
    """True when the file's md5 equals `expected` (case-insensitive)."""
    return md5_of(path) == expected.strip().lower()


ARFF_DTYPES = {"INTEGER": "int64", "NUMERIC": "float64", "REAL": "float64", "STRING": "str"}


def parse_arff_header(lines: list[str]) -> tuple[dict[str, str], int]:
    """Return ({column: pandas dtype}, index of first data line) from ARFF lines.

    scipy.io.arff rejects STRING attributes (the `date` column), hence this
    small parser for the flat ARFF layout this dataset uses.
    """
    dtypes: dict[str, str] = {}
    for i, line in enumerate(lines):
        parts = line.strip().split(None, 2)
        if parts and parts[0].upper() == "@ATTRIBUTE":
            dtypes[parts[1]] = ARFF_DTYPES[parts[2].strip().upper()]
        elif parts and parts[0].upper() == "@DATA":
            return dtypes, i + 1
    raise ValueError("ARFF file has no @DATA section")


def read_arff(path: str | Path) -> pd.DataFrame:
    """Parse a flat ARFF file; original column names kept, `date` stays a string."""
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    dtypes, start = parse_arff_header(lines)
    body = "\n".join(line for line in lines[start:] if line.strip() and not line.startswith("%"))
    return pd.read_csv(io.StringIO(body), names=list(dtypes), dtype=dtypes, na_values=["?"])


def find_verified(candidates: list[tuple[str, Path]], expected: str) -> tuple[str, Path] | None:
    """First (kind, path) whose md5 matches `expected`, else None."""
    for kind, path in candidates:
        if verify_md5(path, expected):
            return kind, path
    return None


def to_canonical(kind: str, path: Path) -> pd.DataFrame:
    """Load the verified original (ARFF or parquet) as a DataFrame."""
    return read_arff(path) if kind == "arff" else pd.read_parquet(path)


def main() -> int:
    cfg = load_params()["ingest"]
    arff_path = download(cfg["arff_url"], resolve(cfg["arff_file"]))
    pq_path = download(cfg["parquet_url"], resolve(cfg["parquet_file"]))
    candidates = [("arff", arff_path), ("parquet", pq_path)]

    match = find_verified(candidates, cfg["md5"])
    if match is None:
        print("FAIL: no downloaded file matches the OpenML md5")
        print(f"expected md5: {cfg['md5']}")
        for kind, path in candidates:
            print(f"  {kind}: {md5_of(path)}  ({path})")
        return 1
    kind, path = match
    print(f"verified original: {kind} ({path.name}) md5={cfg['md5']}")

    df = to_canonical(kind, path)
    out = resolve(cfg["canonical"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"rows: {len(df)} (expected {cfg['expected_rows']})")
    print("columns:")
    for name, dtype in df.dtypes.items():
        print(f"  {name}: {dtype}")
    print(f"canonical sha256: {sha256_of(out)}")
    return 0 if len(df) == cfg["expected_rows"] else 1


if __name__ == "__main__":
    sys.exit(main())
