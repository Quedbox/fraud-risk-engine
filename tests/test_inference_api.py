import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraud_risk.api.main import create_app
from fraud_risk.experiment import save_model
from fraud_risk.inference import load_bundle, predict_frame


def test_roundtrip_and_unseen_categories(bundle, applications, tmp_path):
    frame = applications.drop(columns=["fraud_bool", "month"]).tail(3).copy()
    frame["payment_type"] = "never_seen"
    before = predict_frame(bundle, frame)
    save_model(bundle, tmp_path / "bundle.joblib")
    after = predict_frame(load_bundle(tmp_path / "bundle.joblib"), frame)
    np.testing.assert_allclose(before.risk_score, after.risk_score, atol=1e-12)
    assert before.decision.equals(after.decision)


def test_target_is_not_an_input(bundle, applications):
    with pytest.raises(ValueError, match="Целевая"):
        predict_frame(bundle, applications.head(1))


def test_api_predict_batch_explain_and_validation(bundle, applications):
    payload = applications.drop(columns=["fraud_bool", "month"]).iloc[-1].to_dict()
    payload["application_id"] = "unit-application"
    with TestClient(create_app(bundle, persist=False)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/model/info").json()["model_version"] == "test-1"
        result = client.post("/predict", json=payload)
        assert result.status_code == 200, result.text
        batch = client.post("/predict/batch", json={"applications": [payload]})
        assert batch.status_code == 200
        assert result.json()["risk_score"] == batch.json()[0]["risk_score"]
        explanation = client.post("/explain", json=payload)
        assert explanation.status_code == 200, explanation.text
        assert len(explanation.json()["factors"]) == 5
        assert client.post("/predict", json={**payload, "fraud_bool": 1}).status_code == 422
        assert client.post("/predict", json={**payload, "income": 4}).status_code == 422
        assert client.post("/predict/batch", json={"applications": []}).status_code == 422
        assert (
            client.post("/predict/batch", json={"applications": [payload] * 501}).status_code == 422
        )
        assert (
            client.post("/predict/batch", json={"applications": [payload] * 2}).status_code == 422
        )


def test_health_without_model(tmp_path):
    with TestClient(create_app(model_path=tmp_path / "absent.joblib", persist=False)) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/model/info").status_code == 503
