"""Эти проверки используют только отдельную тестовую БД из TEST_DATABASE_URL."""

import os

import mlflow
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from fraud_risk.api.main import create_app
from fraud_risk.database import (
    ingest_csv,
    load_database,
    make_engine,
    record_model_version,
)
from fraud_risk.experiment import configure_tracking, register_bundle, save_model
from fraud_risk.inference import predict_frame

pytestmark = pytest.mark.integration


def test_postgres_repeat_import_and_api_storage(applications, bundle, tmp_path):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Для интеграции задайте TEST_DATABASE_URL отдельной тестовой БД")
    engine = make_engine(url)
    path = tmp_path / "unit_data.csv"
    applications.to_csv(path, index=False)
    first = ingest_csv(path, engine)
    second = ingest_csv(path, engine)
    assert first["rows"] == len(applications)
    assert second["already_imported"]
    loaded = load_database(engine, first["dataset_id"])
    assert len(loaded) == len(applications)
    record_model_version(engine, bundle["model_version"], "logistic", "unit-run")
    payload = applications.drop(columns=["month", "fraud_bool"]).iloc[-1].to_dict()
    payload["application_id"] = f"unit-{first['sha256'][:12]}"
    with TestClient(create_app(bundle, database_engine=engine, persist=True)) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200, response.text
        assert client.post("/predict", json={**payload, "income": 0.95}).status_code == 422
    with engine.connect() as connection:
        count = connection.execute(
            text("SELECT count(*) FROM predictions WHERE application_id = :id"),
            {"id": payload["application_id"]},
        ).scalar_one()
        labels = connection.execute(
            text("SELECT count(*) FROM fraud_labels WHERE application_id = :id"),
            {"id": payload["application_id"]},
        ).scalar_one()
    assert count >= 1 and labels == 0


def test_registry_roundtrip(bundle, applications, tmp_path):
    uri = os.getenv("TEST_MLFLOW_TRACKING_URI")
    if not uri:
        pytest.skip("Для Registry задайте TEST_MLFLOW_TRACKING_URI")
    configure_tracking(uri, mode="integration")
    path = tmp_path / "bundle.joblib"
    save_model(bundle, path)
    with mlflow.start_run(run_name="registry-roundtrip"):
        version = register_bundle(path, name="fraud-risk-engine-unit")
    restored = mlflow.pyfunc.load_model(f"models:/fraud-risk-engine-unit/{version}")
    frame = applications.drop(columns=["month", "fraud_bool"]).tail(3).copy()
    frame["application_id"] = ["unit-a", "unit-b", "unit-c"]
    expected = predict_frame(bundle, frame)
    actual = restored.predict(frame)
    np.testing.assert_allclose(expected.risk_score, actual.risk_score, atol=1e-12)
    assert expected.decision.equals(actual.decision)
