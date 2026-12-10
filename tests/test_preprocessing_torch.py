import numpy as np
import torch

from fraud_risk.features import add_features
from fraud_risk.models.neural_network import TabularMLP, TabularPreprocessor
from fraud_risk.models.torch_training import classification_loss, train_torch
from fraud_risk.preprocessing import make_preprocessor


def test_preprocessing_does_not_fit_on_inference(applications):
    frame = add_features(applications)
    categories = frame.select_dtypes(exclude="number").columns.tolist()
    numeric = frame.select_dtypes("number").columns.tolist()
    transformer = make_preprocessor(numeric, categories).fit(frame.head(100))
    median_before = (
        transformer.named_transformers_["numeric"].named_steps["imputer"].statistics_.copy()
    )
    transformer.transform(frame.tail(10).assign(payment_type="unseen"))
    np.testing.assert_array_equal(
        median_before, transformer.named_transformers_["numeric"].named_steps["imputer"].statistics_
    )


def test_embedding_unknown_index_and_finite_loss(applications):
    frame = add_features(applications)
    preprocessor = TabularPreprocessor().fit(frame.head(100))
    numeric, categorical = preprocessor.transform(frame.tail(3).assign(payment_type="unseen"))
    assert (categorical[:, 0] == 0).all()
    network = TabularMLP(numeric.shape[1], preprocessor.cardinalities)
    logits = network(torch.from_numpy(numeric), torch.from_numpy(categorical))
    for loss in ["bce", "weighted_bce", "focal"]:
        value = classification_loss(logits, torch.tensor([0.0, 1.0, 0.0]), loss, torch.tensor(10.0))
        assert torch.isfinite(value)


def test_torch_best_checkpoint_roundtrip_and_singleton_batch(applications, tmp_path):
    features = add_features(applications)
    model, history = train_torch(
        features.iloc[:129],
        applications.fraud_bool.iloc[:129],
        features.iloc[240:280],
        applications.fraud_bool.iloc[240:280],
        epochs=2,
        params={"batch_size": 64, "device": "cpu"},
        checkpoint=tmp_path / "best.pt",
    )
    assert (tmp_path / "best.pt").exists()
    assert len(history) == 2
    scores = model.predict_proba(features.tail(3))
    assert scores.shape == (3, 2)
    assert np.isfinite(scores).all()


def test_torch_local_shap_additivity(applications):
    from fraud_risk.explainability import shap_values

    features = add_features(applications)
    model, _ = train_torch(
        features.iloc[:129],
        applications.fraud_bool.iloc[:129],
        features.iloc[240:280],
        applications.fraud_bool.iloc[240:280],
        epochs=1,
        params={"batch_size": 64, "device": "cpu"},
    )
    bundle = {
        "model": model,
        "model_name": "pytorch",
        "feature_set": "conservative",
        "groups": ("missing", "address", "velocity", "contact"),
        "sentinel_strategy": "nan",
        "feature_columns": list(features.columns),
        "shap_background": features.head(5),
    }
    raw = applications.tail(1)
    values, bases, names = shap_values(bundle, raw)
    score = model.predict_proba(features.tail(1))[0, 1]
    margin = np.log(score / (1 - score))
    assert len(names) == features.shape[1]
    np.testing.assert_allclose(values.sum(axis=1) + bases, [margin], atol=1e-4)
