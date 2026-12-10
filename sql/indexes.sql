CREATE INDEX IF NOT EXISTS applications_month_idx ON applications(month);
CREATE INDEX IF NOT EXISTS applications_dataset_month_idx ON applications(dataset_id, month);
CREATE INDEX IF NOT EXISTS predictions_application_idx ON predictions(application_id);
CREATE INDEX IF NOT EXISTS predictions_version_created_idx ON predictions(model_version, created_at);
