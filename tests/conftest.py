import numpy as np
import pandas as pd
import pytest

from fraud_risk.calibration import ProbabilityCalibrator
from fraud_risk.config import BINARY_FEATURES, CATEGORICAL, RAW_FEATURES, SENTINEL_RULES
from fraud_risk.decisioning import DecisionPolicy
from fraud_risk.features import add_features
from fraud_risk.train import fit_model


@pytest.fixture
def applications():
    rng = np.random.default_rng(42)
    rows = 320
    frame = pd.DataFrame(
        {col: rng.normal(5, 1, rows) for col in RAW_FEATURES if col not in CATEGORICAL}
    )
    for col in CATEGORICAL:
        frame[col] = rng.choice(["A", "B"], rows)
    for col in BINARY_FEATURES:
        frame[col] = rng.integers(0, 2, rows)
    for col in SENTINEL_RULES:
        frame[col] = rng.integers(0, 20, rows).astype(float)
        frame.loc[::11, col] = -1
    frame["income"] = rng.uniform(0.1, 0.9, rows)
    frame["name_email_similarity"] = rng.uniform(0, 1, rows)
    frame["customer_age"] = rng.choice([20, 30, 40, 50, 60], rows)
    frame["credit_risk_score"] = rng.integers(-100, 300, rows)
    frame.loc[0, "credit_risk_score"] = -1
    frame["days_since_request"] = rng.uniform(0, 10, rows)
    frame["device_fraud_count"] = 0
    frame["month"] = np.repeat(np.arange(8), rows // 8)
    frame["fraud_bool"] = np.tile(np.r_[np.ones(8), np.zeros(32)], 8).astype(int)
    return frame


@pytest.fixture
def bundle(applications):
    train = applications.loc[applications.month.lt(6)]
    validation = applications.loc[applications.month.eq(6)]
    X_train, X_val = add_features(train), add_features(validation)
    model, _ = fit_model("logistic", X_train, train.fraud_bool, X_val, validation.fraud_bool)
    return {
        "model": model,
        "model_name": "logistic",
        "model_version": "test-1",
        "run_id": "test",
        "dataset_id": "synthetic_unit_fixture",
        "mode": "quick",
        "feature_set": "conservative",
        "groups": ("missing", "address", "velocity", "contact"),
        "sentinel_strategy": "nan",
        "feature_columns": list(X_train.columns),
        "calibrator": ProbabilityCalibrator(),
        "policy": DecisionPolicy(),
        "metrics": {},
        "shap_background": X_train.head(40),
    }
