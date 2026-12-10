"""Простые признаки, которые одинаково вычисляются при обучении и инференсе."""

import numpy as np
import pandas as pd

from fraud_risk.config import RAW_FEATURES, SENTINEL_RULES, UNCERTAIN_FEATURES

MINUS_ONE_COLS = tuple(col for col, rule in SENTINEL_RULES.items() if rule == -1)
FEATURE_GROUPS = ("missing", "address", "velocity", "contact", "session", "financial")


def minus_one_marker(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col, sentinel in SENTINEL_RULES.items():
        if col in result:
            result[f"{col}_missing"] = (
                result[col].isna()
                | (result[col].lt(0) if sentinel == "negative" else result[col].eq(sentinel))
            ).astype("int8")
    return result


def minus_one_del(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col, sentinel in SENTINEL_RULES.items():
        if col in result:
            mask = result[col].lt(0) if sentinel == "negative" else result[col].eq(sentinel)
            result[col] = result[col].mask(mask, np.nan)
    return result


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator.div(denominator.where(denominator.abs() > 1e-8)).replace(
        [np.inf, -np.inf], np.nan
    )


def add_features(
    df: pd.DataFrame,
    groups: tuple[str, ...] = ("missing", "address", "velocity", "contact"),
    feature_set: str = "conservative",
    sentinel_strategy: str = "nan",
) -> pd.DataFrame:
    if feature_set not in {"conservative", "extended"}:
        raise ValueError("feature_set: допустимы conservative и extended")
    if sentinel_strategy not in {"nan", "raw"}:
        raise ValueError("sentinel_strategy: допустимы nan и raw")
    if set(groups).difference(FEATURE_GROUPS):
        raise ValueError("Неизвестная группа признаков")
    columns = [col for col in RAW_FEATURES if col != "device_fraud_count"]
    if feature_set == "conservative":
        columns = [col for col in columns if col not in UNCERTAIN_FEATURES]
    result = df.loc[:, columns].copy()
    if "missing" in groups:
        result = minus_one_marker(result)
        indicators = [col for col in result if col.endswith("_missing")]
        result["missing_count"] = result[indicators].sum(axis=1).astype("int8")
    if sentinel_strategy == "nan":
        result = minus_one_del(result)
    if "address" in groups:
        result["has_previous_address"] = result["prev_address_months_count"].ge(0).astype("int8")
        result["known_address_months"] = (
            result[["prev_address_months_count", "current_address_months_count"]]
            .clip(lower=0)
            .sum(axis=1, min_count=1)
        )
    if "velocity" in groups:
        # В документации velocity уже задана в заявках в час: домножать на 4 нельзя.
        result["velocity_6h_to_24h"] = safe_ratio(result["velocity_6h"], result["velocity_24h"])
        result["velocity_24h_to_4w"] = safe_ratio(result["velocity_24h"], result["velocity_4w"])
    if "contact" in groups:
        result["valid_phones_count"] = result["phone_home_valid"] + result["phone_mobile_valid"]
        result["free_email_low_similarity"] = result["email_is_free"] * (
            1 - result["name_email_similarity"]
        )
    if "session" in groups and "session_length_in_minutes" in result:
        result["session_per_device_email"] = safe_ratio(
            result["session_length_in_minutes"], result["device_distinct_emails_8w"] + 1
        )
    if "financial" in groups and "proposed_credit_limit" in result:
        # income — децильная группа, поэтому это взаимодействие, а не debt-to-income.
        result["limit_income_interaction"] = result["proposed_credit_limit"] * result["income"]
    return result
