"""Один ручной MLflow run на эксперимент; CSV — только экспорт Tracking."""

import json
import math
import os
import subprocess
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from fraud_risk.config import PROJECT_DIR, read_config


def json_compatible(value):
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_compatible(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_compatible(value.tolist())
    if isinstance(value, np.generic):
        return json_compatible(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_params(params: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            json_compatible(params), indent=2, ensure_ascii=False, default=str, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )


def save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def get_model_params(model) -> dict:
    if hasattr(model, "training_config"):
        return dict(model.training_config)
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    return estimator.get_params(deep=False) if hasattr(estimator, "get_params") else {}


def git_metadata() -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=PROJECT_DIR, text=True).strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")),
        }
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_commit": "unavailable", "git_dirty": "unavailable"}


def configure_tracking(uri: str | None = None, mode: str = "full") -> None:
    mlflow.set_tracking_uri(
        uri or os.environ.get("MLFLOW_TRACKING_URI", read_config()["tracking_uri"])
    )
    mlflow.autolog(disable=True)
    mlflow.set_experiment(f"Fraud Risk / {mode}")


def export_tracking(path: Path, mode: str = "full") -> pd.DataFrame:
    experiment = mlflow.get_experiment_by_name(f"Fraud Risk / {mode}")
    if experiment is None:
        raise ValueError("Эксперимент ещё не создан")
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    path.parent.mkdir(parents=True, exist_ok=True)
    # Абсолютные локальные URI не нужны читателю GitHub.
    private_columns = {"artifact_uri", "tags.mlflow.user", "tags.mlflow.source.name"}
    columns = [col for col in runs if col not in private_columns]
    runs[columns].to_csv(path, index=False)
    return runs


class RiskPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from fraud_risk.inference import load_bundle

        self.bundle = load_bundle(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        from fraud_risk.inference import predict_frame

        return predict_frame(self.bundle, model_input)


def register_bundle(path: Path, name: str = "fraud-risk-engine") -> str:
    mlflow.pyfunc.log_model(
        name="inference_pipeline",
        python_model=RiskPyfunc(),
        artifacts={"bundle": str(path)},
        code_paths=[str(PROJECT_DIR / "src" / "fraud_risk")],
        registered_model_name=name,
        pip_requirements=[
            f"{name}=={version}"
            for name, version in [("pandas", pd.__version__), ("mlflow", mlflow.__version__)]
        ]
        + ["scikit-learn", "catboost", "lightgbm", "xgboost", "torch", "pyyaml", "joblib"],
    )
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{name}'")
    matching = [
        version for version in versions if version.run_id == mlflow.active_run().info.run_id
    ]
    version = max(matching, key=lambda item: int(item.version))
    client.set_registered_model_alias(name, "champion", version.version)
    return str(version.version)
