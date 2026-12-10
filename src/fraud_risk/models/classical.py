"""Создание моделей без отдельного фреймворка обучения."""

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraud_risk.config import CATEGORICAL, RANDOM_STATE, read_config
from fraud_risk.preprocessing import make_preprocessor

MODEL_NAMES = ("dummy", "logistic", "catboost", "xgboost", "lightgbm", "pytorch")


def prepare_catboost(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for col in CATEGORICAL:
        if col in result:
            result[col] = result[col].fillna("unknown").astype(str)
    return result


def make_model(
    name: str,
    X: pd.DataFrame,
    iterations: int = 600,
    imbalance: str = "none",
    positive_weight: float = 1.0,
    params: dict | None = None,
    threads: int = 4,
):
    categorical = [col for col in CATEGORICAL if col in X]
    numeric = [col for col in X if col not in categorical]
    settings = read_config("models").get(name, {}).copy()
    settings.update(params or {})
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic":
        classifier = LogisticRegression(
            max_iter=500,
            solver="lbfgs",
            random_state=RANDOM_STATE,
            class_weight="balanced" if imbalance == "weighted" else None,
            **(params or {}),
        )
    elif name == "catboost":
        settings.pop("early_stopping_rounds", None)
        if imbalance == "weighted":
            settings["class_weights"] = [1.0, positive_weight]
        return CatBoostClassifier(
            iterations=iterations,
            random_seed=RANDOM_STATE,
            cat_features=categorical,
            verbose=False,
            allow_writing_files=False,
            thread_count=threads,
            **settings,
        )
    elif name == "xgboost":
        from xgboost import XGBClassifier

        classifier = XGBClassifier(
            n_estimators=iterations,
            random_state=RANDOM_STATE,
            n_jobs=threads,
            eval_metric="logloss",
            early_stopping_rounds=60,
            scale_pos_weight=positive_weight if imbalance == "weighted" else 1.0,
            **settings,
        )
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier

        classifier = LGBMClassifier(
            n_estimators=iterations,
            random_state=RANDOM_STATE,
            n_jobs=threads,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            scale_pos_weight=positive_weight if imbalance == "weighted" else 1.0,
            **settings,
        )
    else:
        raise ValueError(f"Неизвестная классическая модель: {name}")
    return Pipeline(
        [
            ("preprocessing", make_preprocessor(numeric, categorical)),
            ("classifier", classifier),
        ]
    )
