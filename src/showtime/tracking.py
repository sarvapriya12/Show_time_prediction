"""MLflow helpers (P5): SQLite tracking, idempotent registration, champion alias, `data_sha256` on EVERY run.

Settings come from params["mlflow"]. The tracking root is the repo root unless `root` (or the env var
SHOWTIME_MLFLOW_ROOT) points elsewhere; tests use that to keep the repo's mlflow.db untouched.
"""
from __future__ import annotations

import contextlib
import os
import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from showtime.config import ROOT, resolve, sha256_of

ROOT_ENV = "SHOWTIME_MLFLOW_ROOT"
STAGES = ("v1", "v2", "v3")


def mlflow_root(root: str | Path | None = None) -> Path:
    return Path(root or os.environ.get(ROOT_ENV) or ROOT)


@contextlib.contextmanager
def _cwd(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def setup_mlflow(params: dict, reset: bool = False, root: str | Path | None = None) -> str:
    """Point MLflow at <root>/mlflow.db, make sure the experiment exists and is active; return its id.

    The experiment is first created with the RELATIVE artifact location `artifact_root`. MLflow resolves a relative
    location to an absolute file URI at creation time (verified for 3.18), so in practice the stored location is
    absolute; `artifact_location_is_relative` (see `artifact_location_info`) tells which one happened.
    """
    cfg = params["mlflow"]
    base = mlflow_root(root)
    base.mkdir(parents=True, exist_ok=True)
    if reset:
        db = base / "mlflow.db"
        if db.exists():
            db.unlink()
        shutil.rmtree(base / cfg["artifact_root"], ignore_errors=True)
    mlflow.set_tracking_uri(f"sqlite:///{(base / 'mlflow.db').as_posix()}")
    client = MlflowClient()
    exp = client.get_experiment_by_name(cfg["experiment_name"])
    if exp is None:
        (base / cfg["artifact_root"]).mkdir(parents=True, exist_ok=True)
        with _cwd(base):                       # a relative location is resolved against the cwd
            exp_id = client.create_experiment(cfg["experiment_name"], artifact_location=cfg["artifact_root"])
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def artifact_location_info(params: dict) -> dict:
    exp = MlflowClient().get_experiment_by_name(params["mlflow"]["experiment_name"])
    loc = exp.artifact_location
    rel = not (loc.startswith("file:") or Path(loc).is_absolute() or "://" in loc)
    return {"artifact_location": loc, "artifact_location_is_relative": rel}


def data_sha256(params: dict) -> str:
    """SHA-256 of the canonical raw parquet (data/raw/cinema_tickets.parquet)."""
    return sha256_of(resolve(params["contract"]["paths"]["raw"]))


@contextlib.contextmanager
def start_run(run_name: str, params: dict, tags: dict | None = None, nested: bool = False):
    """Start a run that ALWAYS carries the `data_sha256` param (also nested Optuna and baseline runs)."""
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.log_param("data_sha256", data_sha256(params))
        if tags:
            mlflow.set_tags(tags)
        yield run


@contextlib.contextmanager
def resume_run(run_id: str):
    """Re-open a finished run to add metrics (its params, including data_sha256, are already there)."""
    with mlflow.start_run(run_id=run_id) as run:
        yield run


def log_metrics(metrics: dict) -> None:
    """Log metrics; every name must start with `mae_` (project convention)."""
    bad = [k for k in metrics if not k.startswith("mae_")]
    if bad:
        raise ValueError(f"metric names must start with 'mae_': {bad}")
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})


def log_params(values: dict) -> None:
    """Log params as strings (MLflow limits values to 6000 characters)."""
    mlflow.log_params({k: str(v)[:6000] for k, v in values.items()})


def log_sklearn_model(pipe, input_example, params: dict):
    """Log a fitted estimator as the run's `model` artifact."""
    return mlflow.sklearn.log_model(
        pipe, name="model", input_example=input_example,
        serialization_format=params["mlflow"]["serialization_format"])


# ----------------------------------------------------------------------------- registry
def _model_name(params: dict) -> str:
    return params["mlflow"]["registered_model_name"]


def _versions(params: dict):
    client = MlflowClient()
    try:
        return list(client.search_model_versions(f"name='{_model_name(params)}'"))
    except mlflow.exceptions.MlflowException:
        return []


def find_version_by_stage(params: dict, stage: str) -> str | None:
    """Latest registered version tagged stage=<stage>, or None."""
    hits = [int(v.version) for v in _versions(params) if (v.tags or {}).get("stage") == stage]
    return str(max(hits)) if hits else None


def register(run_id: str, params: dict, stage: str) -> str:
    """Register runs:/<run_id>/model and tag run + version with stage=v1|v2|v3. Idempotent per run_id."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    client = MlflowClient()
    existing = [v for v in _versions(params) if v.run_id == run_id]
    if existing:
        version = str(max(int(v.version) for v in existing))
    else:
        version = str(mlflow.register_model(f"runs:/{run_id}/model", _model_name(params)).version)
    client.set_model_version_tag(_model_name(params), version, "stage", stage)
    client.set_tag(run_id, "stage", stage)
    return version


def set_champion(version: str, params: dict) -> None:
    MlflowClient().set_registered_model_alias(_model_name(params), "champion", version)


def champion_version(params: dict) -> str:
    return str(MlflowClient().get_model_version_by_alias(_model_name(params), "champion").version)


def load_version(version: str, params: dict):
    """Load a registered version back as the fitted sklearn estimator."""
    return mlflow.sklearn.load_model(f"models:/{_model_name(params)}/{version}")


def export_champion(params: dict, path: str | Path | None = None) -> Path:
    """Write the @champion estimator to models/model.joblib (params paths.model_path)."""
    import joblib

    est = load_version(champion_version(params), params)
    path = Path(path) if path else resolve(params["paths"]["model_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(est, path)
    return path
