"""Загрузка и проверка исходных банковских заявок."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_risk.config import BINARY_FEATURES, CATEGORICAL, RAW_FEATURES, TARGET


def load_data(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    validate_data(data)
    return data


def save_data(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def validate_data(df: pd.DataFrame, *, require_target: bool = True) -> None:
    required = set(RAW_FEATURES)
    if require_target:
        required.update([TARGET, "month"])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {sorted(missing)}")
    if df.empty:
        raise ValueError("Получена пустая таблица заявок")
    for col in required.difference(CATEGORICAL):
        if not pd.api.types.is_numeric_dtype(df[col]) and not df[col].isna().all():
            raise ValueError(f"{col}: ожидается числовой тип")
        if np.isinf(df[col].to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError(f"{col}: бесконечные значения недопустимы")
    for col in CATEGORICAL:
        if not df[col].dropna().map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"{col}: ожидаются строковые категории")
    for col in BINARY_FEATURES:
        if not df[col].dropna().isin([0, 1]).all():
            raise ValueError(f"{col}: допустимы только 0 и 1")
    for col in ["income", "name_email_similarity"]:
        if not df[col].dropna().between(0, 1).all():
            raise ValueError(f"{col}: допустим диапазон [0, 1]")
    if require_target:
        if df[TARGET].isna().any() or not df[TARGET].isin([0, 1]).all():
            raise ValueError("fraud_bool должен содержать только 0 и 1 без пропусков")
        if df["month"].isna().any() or not df["month"].isin(range(8)).all():
            raise ValueError("month должен содержать целые периоды от 0 до 7")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_quality(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "fraud_count": int(df[TARGET].sum()),
        "fraud_rate": float(df[TARGET].mean()),
        "months": sorted(map(int, df["month"].unique())),
        "duplicate_rows": int(df.duplicated(subset=[*RAW_FEATURES, TARGET, "month"]).sum()),
        "missing": {col: int(value) for col, value in df.isna().sum().items()},
        "constant_features": [col for col in RAW_FEATURES if df[col].nunique() <= 1],
        "negative_credit_scores": int(df["credit_risk_score"].lt(0).sum()),
        "minus_one_credit_scores": int(df["credit_risk_score"].eq(-1).sum()),
    }
