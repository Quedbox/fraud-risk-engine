"""Общие настройки экспериментов и пути проекта."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]
TARGET = "fraud_bool"
RANDOM_STATE = 42
CATEGORICAL = (
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
)
RAW_FEATURES = (
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "payment_type",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "employment_status",
    "credit_risk_score",
    "email_is_free",
    "housing_status",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "source",
    "session_length_in_minutes",
    "device_os",
    "keep_alive_session",
    "device_distinct_emails_8w",
    "device_fraud_count",
)
BINARY_FEATURES = (
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
)
# Эти поля требуют отдельного подтверждения времени их появления в реальной системе.
UNCERTAIN_FEATURES = (
    "days_since_request",
    "session_length_in_minutes",
    "keep_alive_session",
    "credit_risk_score",
    "proposed_credit_limit",
    "intended_balcon_amount",
)
SENTINEL_RULES: dict[str, int | str] = {
    "intended_balcon_amount": "negative",
    "prev_address_months_count": -1,
    "current_address_months_count": -1,
    "bank_months_count": -1,
    "session_length_in_minutes": -1,
    "device_distinct_emails_8w": -1,
}


def read_config(name: str = "base") -> dict[str, Any]:
    with (PROJECT_DIR / "configs" / f"{name}.yaml").open(encoding="utf-8") as handle:
        return dict(yaml.safe_load(handle))
