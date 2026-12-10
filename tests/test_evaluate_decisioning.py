import numpy as np
import pytest

from fraud_risk.decisioning import DecisionPolicy, decide, optimize_policy, policy_metrics
from fraud_risk.evaluate import evaluate_model, fixed_threshold_metrics, recall_by_thresholds


def test_perfect_classifier():
    metrics = evaluate_model([0, 0, 1, 1], [0.01, 0.02, 0.98, 0.99])
    assert metrics["ap"] == metrics["roc_auc"] == 1
    assert metrics["oracle_recall_fpr_001"] == 1
    assert metrics["fp"] == metrics["fn"] == 0


def test_ties_never_split_a_score_group():
    point = recall_by_thresholds([0, 1, 0, 1], [0.5] * 4, 0.05)
    assert point["recall"] == point["fpr"] == 0
    assert np.isfinite(point["threshold"]) and point["threshold"] > 1
    fixed = fixed_threshold_metrics([0, 1, 0, 1], [0.5] * 4, point["threshold"])
    assert fixed["tp"] == fixed["fp"] == 0


@pytest.mark.parametrize(
    "labels,scores", [([], []), ([0, 0], [0.2, 0.3]), ([0, 1], [0.2, np.nan]), ([0, 1], [0.2, 1.1])]
)
def test_metrics_reject_degenerate_inputs(labels, scores):
    with pytest.raises(ValueError):
        evaluate_model(labels, scores)


def test_operating_threshold_remains_fixed():
    threshold = recall_by_thresholds([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], 0)["threshold"]
    metrics = fixed_threshold_metrics([0, 0, 1, 1], [0.1, 0.35, 0.3, 0.4], threshold)
    assert metrics["fpr"] == 0.5


def test_decision_boundaries_and_expected_cost():
    policy = DecisionPolicy(review_threshold=0.1, high_risk_threshold=0.5)
    assert decide([0.099, 0.1, 0.5], policy).tolist() == ["ALLOW", "MANUAL_REVIEW", "HIGH_RISK"]
    metrics = policy_metrics([1, 1, 0], [0.01, 0.2, 0.8], policy)
    assert metrics["simulated_cost"] == pytest.approx(100 + 20 + 5 + 0.25)


def test_invalid_policy_and_capacity():
    with pytest.raises(ValueError):
        DecisionPolicy(review_threshold=0.8, high_risk_threshold=0.2)
    config = DecisionPolicy(max_review_rate=0.1).to_dict()
    policy = optimize_policy([0, 0, 1, 1], [0.01, 0.1, 0.2, 0.9], config)
    assert policy_metrics([0, 0, 1, 1], [0.01, 0.1, 0.2, 0.9], policy)["review_rate"] <= 0.1
