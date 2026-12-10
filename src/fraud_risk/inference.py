"""Полный путь инференса из одного сохранённого артефакта."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from fraud_risk.data import validate_data
from fraud_risk.decisioning import decide
from fraud_risk.features import add_features
from fraud_risk.train import predict_scores


def load_bundle(path: str | Path) -> dict:
    # joblib загружает Python-объекты: используем только собственные доверенные артефакты.
    bundle = joblib.load(path)
    required = {"model", "calibrator", "policy", "feature_columns", "model_version"}
    if not required.issubset(bundle):
        raise ValueError("Артефакт не содержит полный inference pipeline")
    return bundle


def score_frame(bundle: dict, frame: pd.DataFrame):
    if "fraud_bool" in frame.columns:
        raise ValueError("Целевая переменная не должна поступать на инференс")
    validate_data(frame, require_target=False)
    features = add_features(
        frame, tuple(bundle["groups"]), bundle["feature_set"], bundle["sentinel_strategy"]
    )
    features = features.loc[:, bundle["feature_columns"]]
    scores = predict_scores(bundle["model"], features)
    return bundle["calibrator"].predict(scores)


def predict_frame(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    probabilities = score_frame(bundle, frame)
    ids = (
        frame["application_id"].tolist()
        if "application_id" in frame
        else [str(uuid4()) for _ in range(len(frame))]
    )
    if any(not isinstance(value, str) or not value or len(value) > 128 for value in ids):
        raise ValueError("application_id должен быть непустой строкой длиной до 128 символов")
    if len(set(ids)) != len(ids):
        raise ValueError("В одном batch application_id не должны повторяться")
    return pd.DataFrame(
        {
            "application_id": ids,
            "risk_score": probabilities,
            "decision": decide(probabilities, bundle["policy"]),
            "model_version": bundle["model_version"],
            "timestamp": datetime.now(UTC).isoformat(),
        }
    )
