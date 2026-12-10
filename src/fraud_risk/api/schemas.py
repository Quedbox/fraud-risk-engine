"""Контракт API: метка fraud_bool не является входом модели."""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Application(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    application_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1, max_length=128)
    income: float = Field(ge=0, le=1)
    name_email_similarity: float = Field(ge=0, le=1)
    prev_address_months_count: float | None = Field(ge=-1)
    current_address_months_count: float | None = Field(ge=-1)
    customer_age: float = Field(ge=10, le=100)
    payment_type: str = Field(min_length=1, max_length=100)
    zip_count_4w: float = Field(ge=0)
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: float = Field(ge=0)
    date_of_birth_distinct_emails_4w: float = Field(ge=0)
    employment_status: str = Field(min_length=1, max_length=100)
    email_is_free: Literal[0, 1]
    housing_status: str = Field(min_length=1, max_length=100)
    phone_home_valid: Literal[0, 1]
    phone_mobile_valid: Literal[0, 1]
    bank_months_count: float | None = Field(ge=-1)
    has_other_cards: Literal[0, 1]
    foreign_request: Literal[0, 1]
    source: str = Field(min_length=1, max_length=100)
    device_os: str = Field(min_length=1, max_length=100)
    device_distinct_emails_8w: float | None = Field(ge=-1)
    days_since_request: float | None = Field(default=None, ge=0)
    intended_balcon_amount: float | None = None
    credit_risk_score: float | None = None
    proposed_credit_limit: float | None = Field(default=None, ge=0)
    session_length_in_minutes: float | None = Field(default=None, ge=-1)
    keep_alive_session: Literal[0, 1] | None = None
    device_fraud_count: float | None = Field(default=None, ge=0)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    applications: list[Application] = Field(min_length=1, max_length=500)


class Prediction(BaseModel):
    application_id: str
    risk_score: float
    decision: Literal["ALLOW", "MANUAL_REVIEW", "HIGH_RISK"]
    model_version: str
    timestamp: str
