"""Два порога и прозрачная симуляция стоимости решений."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class DecisionPolicy:
    review_threshold: float = 0.02
    high_risk_threshold: float = 0.2
    false_negative_cost: float = 100.0
    false_positive_cost: float = 5.0
    review_cost: float = 0.25
    review_effectiveness: float = 0.8
    max_review_rate: float = 0.05

    def __post_init__(self) -> None:
        upper = float(np.nextafter(1.0, 2.0))
        if not 0 <= self.review_threshold <= self.high_risk_threshold <= upper:
            raise ValueError("Нужны пороги 0 <= review <= high_risk <= 1 (или запрет срабатываний)")
        if not 0 <= self.review_effectiveness <= 1 or not 0 <= self.max_review_rate <= 1:
            raise ValueError("Доли должны лежать в [0, 1]")
        costs = [self.false_negative_cost, self.false_positive_cost, self.review_cost]
        if any(not np.isfinite(cost) or cost < 0 for cost in costs):
            raise ValueError("Стоимость должна быть неотрицательным конечным числом")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def decide(scores: object, policy: DecisionPolicy) -> np.ndarray:
    probabilities = np.asarray(scores, dtype=float)
    if probabilities.ndim != 1 or not np.isfinite(probabilities).all():
        raise ValueError("Ожидается вектор конечных вероятностей")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Вероятности должны лежать в [0, 1]")
    return np.where(
        probabilities >= policy.high_risk_threshold,
        "HIGH_RISK",
        np.where(probabilities >= policy.review_threshold, "MANUAL_REVIEW", "ALLOW"),
    )


def policy_metrics(y_true: object, scores: object, policy: DecisionPolicy) -> dict[str, float]:
    labels = np.asarray(y_true)
    decisions = decide(scores, policy)
    if labels.shape != decisions.shape or not len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Нужны непустые бинарные метки той же длины")
    review = decisions == "MANUAL_REVIEW"
    high = decisions == "HIGH_RISK"
    allow = decisions == "ALLOW"
    missed = float(labels[allow].sum() + labels[review].sum() * (1 - policy.review_effectiveness))
    false_high = float(((labels == 0) & high).sum())
    cost = (
        missed * policy.false_negative_cost
        + false_high * policy.false_positive_cost
        + review.sum() * policy.review_cost
    )
    return {
        "review_rate": float(review.mean()),
        "high_risk_rate": float(high.mean()),
        "allow_rate": float(allow.mean()),
        "expected_missed_fraud": missed,
        "false_high_risk": false_high,
        "simulated_cost": float(cost),
        "cost_per_application": float(cost / len(labels)),
        "expected_fraud_detection": float(1 - missed / labels.sum()) if labels.sum() else 0.0,
        "review_capacity_exceeded": float(review.mean() > policy.max_review_rate),
    }


def optimize_policy(y_true: object, scores: object, config: dict[str, float]) -> DecisionPolicy:
    from fraud_risk.evaluate import validate_scores

    labels, probabilities = validate_scores(y_true, scores)
    candidates = np.unique(
        np.r_[0.0, np.quantile(probabilities, np.linspace(0.5, 1, 55)), np.nextafter(1.0, 2.0)]
    )
    order = np.argsort(probabilities, kind="stable")
    ordered = probabilities[order]
    positives = np.r_[0, np.cumsum(labels[order])]
    size = len(labels)
    if not size:
        raise ValueError("Пустая выборка для настройки политики")
    total_positive = int(positives[-1])
    best_policy = DecisionPolicy(**config)
    best_cost = float("inf")
    for review_threshold in candidates:
        low = int(np.searchsorted(ordered, review_threshold, side="left"))
        for high_threshold in candidates[candidates >= review_threshold]:
            high = int(np.searchsorted(ordered, high_threshold, side="left"))
            review_count = high - low
            if review_count / size > config["max_review_rate"]:
                continue
            missed = positives[low] + (positives[high] - positives[low]) * (
                1 - config["review_effectiveness"]
            )
            false_high = (size - high) - (total_positive - positives[high])
            cost = (
                missed * config["false_negative_cost"]
                + false_high * config["false_positive_cost"]
                + review_count * config["review_cost"]
            )
            if cost < best_cost:
                best_cost = float(cost)
                best_policy = DecisionPolicy(
                    **{
                        **config,
                        "review_threshold": float(review_threshold),
                        "high_risk_threshold": float(high_threshold),
                    }
                )
    return best_policy


def business_policy_candidates(
    labels: object, scores: object, config: dict[str, float]
) -> dict[str, DecisionPolicy]:
    from fraud_risk.evaluate import recall_by_thresholds

    disabled = float(np.nextafter(1.0, 2.0))
    fpr_threshold = recall_by_thresholds(labels, scores, 0.01)["threshold"]
    review_threshold = float(
        np.quantile(np.asarray(scores, dtype=float), 1 - config["max_review_rate"])
    )
    policies = {
        "allow_all": DecisionPolicy(
            **{**config, "review_threshold": disabled, "high_risk_threshold": disabled}
        ),
        "single_0.5": DecisionPolicy(
            **{**config, "review_threshold": 0.5, "high_risk_threshold": 0.5}
        ),
        "fixed_validation_fpr_1pct": DecisionPolicy(
            **{
                **config,
                "review_threshold": fpr_threshold,
                "high_risk_threshold": fpr_threshold,
            }
        ),
        "review_capacity": DecisionPolicy(
            **{**config, "review_threshold": review_threshold, "high_risk_threshold": disabled}
        ),
        "cost_sensitive": optimize_policy(labels, scores, config),
    }
    for cost in [50.0, 200.0]:
        changed = {**config, "false_negative_cost": cost}
        policies[f"fn_cost_{int(cost)}"] = optimize_policy(labels, scores, changed)
    for capacity in [0.01, 0.10]:
        changed = {**config, "max_review_rate": capacity}
        policies[f"capacity_{capacity:.2f}"] = optimize_policy(labels, scores, changed)
    for effectiveness in [0.5, 0.95]:
        changed = {**config, "review_effectiveness": effectiveness}
        policies[f"review_effectiveness_{effectiveness:.2f}"] = optimize_policy(
            labels, scores, changed
        )
    return policies
