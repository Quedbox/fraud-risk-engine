CREATE OR REPLACE VIEW monthly_fraud AS
SELECT a.dataset_id, a.month, count(*) AS applications,
       sum(f.fraud_bool) AS fraud_count, avg(f.fraud_bool) AS fraud_rate
FROM applications a JOIN fraud_labels f USING (application_id)
GROUP BY a.dataset_id, a.month;

CREATE OR REPLACE VIEW prediction_outcomes AS
SELECT p.*, a.month, f.fraud_bool,
       CASE WHEN p.decision = 'HIGH_RISK' AND f.fraud_bool = 0 THEN 'false_positive'
            WHEN p.decision = 'ALLOW' AND f.fraud_bool = 1 THEN 'false_negative'
            WHEN f.fraud_bool IS NULL THEN 'unlabelled'
            ELSE 'other' END AS outcome
FROM predictions p JOIN applications a USING (application_id)
LEFT JOIN fraud_labels f USING (application_id);
