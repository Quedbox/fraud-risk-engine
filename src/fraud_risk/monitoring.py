"""Сдвиг распределений и сегментные метрики при неизменном пороге."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from fraud_risk.evaluate import fixed_threshold_metrics


def population_stability_index(reference, current, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    valid = reference[np.isfinite(reference)]
    if not len(valid):
        return float("nan")
    unique = np.unique(valid)
    if len(unique) <= bins:
        # Квантильные границы схлопываются у бинарных полей: разделяем их по серединам.
        if len(unique) == 1:
            value = unique[0]
            tolerance = max(1e-8, abs(value) * 1e-8)
            edges = np.r_[-np.inf, value - tolerance, value + tolerance, np.inf]
        else:
            edges = np.r_[-np.inf, (unique[:-1] + unique[1:]) / 2, np.inf]
    else:
        edges = np.unique(np.quantile(valid, np.linspace(0, 1, bins + 1)))
        edges = np.unique(np.r_[-np.inf, edges[1:-1], np.inf])

    def distribution(values):
        counts = np.histogram(values[np.isfinite(values)], bins=edges)[0]
        counts = np.r_[counts, (~np.isfinite(values)).sum()].astype(float)
        return np.maximum(counts / max(1, len(values)), 1e-6)

    expected, actual = distribution(reference), distribution(current)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    records = []
    for col in reference.columns:
        missing_stats = {
            "reference_missing_rate": float(reference[col].isna().mean()),
            "current_missing_rate": float(current[col].isna().mean()),
            "missing_rate_delta": float(current[col].isna().mean() - reference[col].isna().mean()),
        }
        if pd.api.types.is_numeric_dtype(reference[col]):
            left, right = reference[col].dropna(), current[col].dropna()
            records.append(
                {
                    "feature": col,
                    **missing_stats,
                    "kind": "numeric",
                    "psi": population_stability_index(reference[col], current[col]),
                    "ks_statistic": float(ks_2samp(left, right).statistic)
                    if len(left) and len(right)
                    else np.nan,
                }
            )
        else:
            expected = reference[col].fillna("<missing>").value_counts(normalize=True)
            actual = current[col].fillna("<missing>").value_counts(normalize=True)
            levels = expected.index.union(actual.index)
            new_levels = actual.index.difference(expected.index).difference(["<missing>"])
            records.append(
                {
                    "feature": col,
                    **missing_stats,
                    "kind": "categorical",
                    "new_categories": ", ".join(map(str, new_levels)),
                    "new_category_rate": float(
                        current[col].fillna("<missing>").isin(new_levels).mean()
                    ),
                    "js_divergence": float(
                        jensenshannon(
                            expected.reindex(levels, fill_value=0),
                            actual.reindex(levels, fill_value=0),
                            base=2,
                        )
                        ** 2
                    ),
                }
            )
    return pd.DataFrame(records)


def segment_metrics(labels, scores, segments, threshold: float, policy=None) -> pd.DataFrame:
    frame = pd.DataFrame(
        {"label": np.asarray(labels), "score": np.asarray(scores), "segment": np.asarray(segments)}
    )
    records = []
    for segment, part in frame.groupby("segment", observed=True, dropna=False):
        record = {
            "segment": str(segment),
            "rows": len(part),
            "positives": int(part.label.sum()),
            "fraud_rate": float(part.label.mean()),
        }
        if part.label.nunique() == 2:
            record.update(fixed_threshold_metrics(part.label, part.score, threshold))
        if policy is not None:
            from fraud_risk.decisioning import decide

            decisions = decide(part.score, policy)
            record["review_rate"] = float((decisions == "MANUAL_REVIEW").mean())
            record["high_risk_rate"] = float((decisions == "HIGH_RISK").mean())
        records.append(record)
    return pd.DataFrame(records)
