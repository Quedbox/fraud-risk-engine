"""Калибраторы обучаются отдельно от выбора модели и операционных порогов."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def logit(scores):
    probabilities = np.clip(np.asarray(scores), 1e-7, 1 - 1e-7)
    return np.log(probabilities / (1 - probabilities)).reshape(-1, 1)


class ProbabilityCalibrator:
    def __init__(self, method: str = "none"):
        if method not in {"none", "platt", "isotonic"}:
            raise ValueError("Неизвестный метод калибровки")
        self.method = method

    def fit(self, scores, labels):
        if self.method == "platt":
            self.estimator = LogisticRegression(C=1e6, max_iter=500).fit(logit(scores), labels)
        elif self.method == "isotonic":
            self.estimator = IsotonicRegression(out_of_bounds="clip").fit(scores, labels)
        return self

    def predict(self, scores):
        if self.method == "platt":
            return self.estimator.predict_proba(logit(scores))[:, 1]
        if self.method == "isotonic":
            return np.clip(self.estimator.predict(scores), 0, 1)
        return np.asarray(scores)


def select_calibrator(fit_scores, fit_labels, selection_scores, selection_labels):
    records, calibrators = [], {}
    for method in ["none", "platt", "isotonic"]:
        calibrator = ProbabilityCalibrator(method).fit(fit_scores, fit_labels)
        scores = calibrator.predict(selection_scores)
        records.append(
            {
                "method": method,
                "brier": brier_score_loss(selection_labels, scores),
                "log_loss": log_loss(selection_labels, scores),
            }
        )
        calibrators[method] = calibrator
    # Log Loss сильнее штрафует чрезмерную уверенность на редком классе.
    selected = min(records, key=lambda record: record["log_loss"])["method"]
    return calibrators[selected], records
