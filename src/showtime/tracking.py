"""MLflow helpers: tracking to a SQLite file, registry and the champion alias."""
from __future__ import annotations

import shutil
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from showtime.config import ROOT


def setup_mlflow(params: dict, reset: bool = False) -> str:
    """Point MLflow at mlflow.db in the repo root; return the experiment id."""
    cfg = params["mlflow"]
    if reset:
        db = ROOT / "mlflow.db"
        if db.exists():
            db.unlink()
        shutil.rmtree(ROOT / cfg["artifact_root"], ignore_errors=True)
    # the tracking DB is always the repo-root file, whatever the working dir is
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    client = MlflowClient()
    exp = client.get_experiment_by_name(cfg["experiment_name"])
    if exp is None:
        art = (ROOT / cfg["artifact_root"]).resolve()
        art.mkdir(parents=True, exist_ok=True)
        return client.create_experiment(cfg["experiment_name"], artifact_location=art.as_uri())
    return exp.experiment_id


def log_sklearn_model(pipe, input_example, params: dict):
    """Log a fitted pipeline as the run's `model` artifact."""
    return mlflow.sklearn.log_model(
        pipe, name="model", input_example=input_example,
        serialization_format=params["mlflow"]["serialization_format"])


def register(run_id: str, params: dict) -> str:
    """Register runs:/<run_id>/model and return the new version number."""
    mv = mlflow.register_model(f"runs:/{run_id}/model", params["mlflow"]["registered_model_name"])
    return str(mv.version)


def set_champion(version: str, params: dict) -> None:
    MlflowClient().set_registered_model_alias(params["mlflow"]["registered_model_name"], "champion", version)


def champion_version(params: dict) -> str:
    mv = MlflowClient().get_model_version_by_alias(params["mlflow"]["registered_model_name"], "champion")
    return str(mv.version)


def load_version(version: str, params: dict):
    """Load a registered version back as a plain sklearn pipeline."""
    return mlflow.sklearn.load_model(f"models:/{params['mlflow']['registered_model_name']}/{version}")


def export_champion(params: dict) -> Path:
    """Write the @champion pipeline to models/model.joblib for the API."""
    import joblib

    from showtime.config import resolve

    pipe = load_version(champion_version(params), params)
    path = resolve(params["paths"]["model_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return path
