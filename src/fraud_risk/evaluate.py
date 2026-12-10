"""Метрики ранжирования и отдельная оценка заранее выбранного порога."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def validate_scores(y_true: object, y_score: object) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores) or not len(labels):
        raise ValueError("Метки и вероятности должны быть непустыми векторами одинаковой длины")
    if not np.isin(labels, [0, 1]).all() or len(np.unique(labels)) != 2:
        raise ValueError("Для оценки нужны оба класса с метками 0 и 1")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Вероятности должны быть конечными числами в [0, 1]")
    return labels.astype(int), scores


def recall_by_thresholds(
    y_true: object, y_score: object, max_fpr: float = 0.05
) -> dict[str, float]:
    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr должен лежать в [0, 1]")
    labels, scores = validate_scores(y_true, y_score)
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    valid = np.flatnonzero(fpr <= max_fpr)
    best = int(valid[np.argmax(recall[valid])])
    threshold = float(thresholds[best])
    # roc_curve начинает с inf; конечное число выше 1 означает «не помечать никого».
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(1.0, 2.0))
    return {"recall": float(recall[best]), "fpr": float(fpr[best]), "threshold": threshold}


def fixed_threshold_metrics(
    y_true: object, y_score: object, threshold: float
) -> dict[str, float | int]:
    labels, scores = validate_scores(y_true, y_score)
    if not np.isfinite(threshold) or not 0 <= threshold <= np.nextafter(1.0, 2.0):
        raise ValueError("Некорректный порог")
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "fpr": float(fp / (tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_model(
    y_true: object,
    y_score: object,
    threshold: float = 0.5,
    k: float | int = 0.01,
    *,
    include_oracle: bool = True,
) -> dict[str, float | int]:
    labels, scores = validate_scores(y_true, y_score)
    if isinstance(k, float):
        if not 0 < k <= 1:
            raise ValueError("Доля K должна лежать в (0, 1]")
        count = max(1, int(np.ceil(len(labels) * k)))
    else:
        if k <= 0:
            raise ValueError("K должно быть положительным")
        count = min(k, len(labels))
    # При равных вероятностях top-K зависит от исходного порядка; это отмечается в отчёте.
    top = np.argsort(-scores, kind="stable")[:count]
    metrics = {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        "brier": float(brier_score_loss(labels, scores)),
        "precision_at_k": float(labels[top].mean()),
        "recall_at_k": float(labels[top].sum() / labels.sum()),
        "k_count": count,
        **fixed_threshold_metrics(labels, scores, threshold),
    }
    if include_oracle:
        for name, limit in [("001", 0.001), ("01", 0.01), ("05", 0.05)]:
            point = recall_by_thresholds(labels, scores, limit)
            metrics[f"oracle_recall_fpr_{name}"] = point["recall"]
            metrics[f"oracle_threshold_fpr_{name}"] = point["threshold"]
    return metrics
