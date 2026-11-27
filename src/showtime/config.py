"""Loading params.yaml and small shared helpers."""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(path: str | Path | None = None) -> dict:
    """Read params.yaml (the project root one unless a path is given)."""
    path = Path(path) if path else ROOT / "params.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(relative: str) -> Path:
    """Turn a path from params.yaml into an absolute path inside the repo."""
    return ROOT / relative


def sha256_of(path: str | Path) -> str:
    """SHA-256 of a file's raw bytes (used as the `data_sha256` MLflow param)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
