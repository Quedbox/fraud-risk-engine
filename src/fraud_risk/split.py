"""Хронологическое разбиение и независимые части validation."""

import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_risk.config import RANDOM_STATE, TARGET


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if set(df["month"].unique()) != set(range(8)):
        raise ValueError("Для основного протокола нужны все месяцы 0–7")
    if not df.index.is_unique:
        raise ValueError("Индекс заявок должен быть уникальным до разбиения")
    parts = (
        df.loc[df["month"].lt(6)].copy(),
        df.loc[df["month"].eq(6)].copy(),
        df.loc[df["month"].eq(7)].copy(),
    )
    for part in parts:
        if part[TARGET].nunique() != 2:
            raise ValueError("В каждой выборке должны присутствовать оба класса")
    return parts


def split_validation(df: pd.DataFrame, seed: int = RANDOM_STATE) -> dict[str, pd.DataFrame]:
    # Внутри месяца нет точных дат: используем явно заданное стратифицированное разбиение.
    selection, remaining = train_test_split(
        df, test_size=0.6, random_state=seed, stratify=df[TARGET]
    )
    calibration_fit, remaining = train_test_split(
        remaining, test_size=2 / 3, random_state=seed, stratify=remaining[TARGET]
    )
    calibration_select, policy = train_test_split(
        remaining, test_size=0.5, random_state=seed, stratify=remaining[TARGET]
    )
    return {
        "selection": selection,
        "calibration_fit": calibration_fit,
        "calibration_select": calibration_select,
        "policy": policy,
    }


def walk_forward_splits(df: pd.DataFrame):
    for month in [3, 4, 5]:
        train = df.loc[df["month"].lt(month)]
        validation = df.loc[df["month"].eq(month)]
        if train.empty or validation.empty or validation[TARGET].nunique() != 2:
            raise ValueError(f"Недостаточно данных для окна {month}")
        yield train, validation


def sample_train(df: pd.DataFrame, rows: int | None, seed: int = RANDOM_STATE) -> pd.DataFrame:
    if rows is None or len(df) <= rows:
        return df
    sample, _ = train_test_split(df, train_size=rows, stratify=df[TARGET], random_state=seed)
    return sample
