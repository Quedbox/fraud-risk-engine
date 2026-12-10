-- Метки отделены от заявок: новая заявка может ещё не иметь известного исхода.
CREATE TABLE IF NOT EXISTS dataset_imports (
    dataset_id text PRIMARY KEY,
    sha256 text NOT NULL UNIQUE,
    row_count bigint NOT NULL CHECK (row_count >= 0),
    imported_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS applications (
    application_id text PRIMARY KEY,
    dataset_id text REFERENCES dataset_imports(dataset_id),
    row_number bigint,
    income double precision,
    name_email_similarity double precision,
    prev_address_months_count double precision,
    current_address_months_count double precision,
    customer_age double precision,
    days_since_request double precision,
    intended_balcon_amount double precision,
    payment_type text,
    zip_count_4w double precision,
    velocity_6h double precision,
    velocity_24h double precision,
    velocity_4w double precision,
    bank_branch_count_8w double precision,
    date_of_birth_distinct_emails_4w double precision,
    employment_status text,
    credit_risk_score double precision,
    email_is_free double precision CHECK (email_is_free IN (0, 1)),
    housing_status text,
    phone_home_valid double precision CHECK (phone_home_valid IN (0, 1)),
    phone_mobile_valid double precision CHECK (phone_mobile_valid IN (0, 1)),
    bank_months_count double precision,
    has_other_cards double precision CHECK (has_other_cards IN (0, 1)),
    proposed_credit_limit double precision,
    foreign_request double precision CHECK (foreign_request IN (0, 1)),
    source text,
    session_length_in_minutes double precision,
    device_os text,
    keep_alive_session double precision CHECK (keep_alive_session IN (0, 1)),
    device_distinct_emails_8w double precision,
    device_fraud_count double precision,
    month smallint CHECK (month BETWEEN 0 AND 7),
    UNIQUE(dataset_id, row_number)
);
CREATE TABLE IF NOT EXISTS fraud_labels (
    application_id text PRIMARY KEY REFERENCES applications(application_id),
    fraud_bool smallint NOT NULL CHECK (fraud_bool IN (0, 1))
);
CREATE TABLE IF NOT EXISTS model_versions (
    model_version text PRIMARY KEY,
    mlflow_run_id text NOT NULL,
    model_name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    status text NOT NULL CHECK (status IN ('candidate', 'champion', 'archived'))
);
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    application_id text NOT NULL REFERENCES applications(application_id),
    model_version text NOT NULL REFERENCES model_versions(model_version),
    risk_score double precision NOT NULL CHECK (risk_score BETWEEN 0 AND 1),
    decision text NOT NULL CHECK (decision IN ('ALLOW', 'MANUAL_REVIEW', 'HIGH_RISK')),
    created_at timestamptz NOT NULL DEFAULT now()
);
