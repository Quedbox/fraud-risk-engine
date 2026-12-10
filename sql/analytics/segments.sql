-- HAVING отсеивает малые сегменты, где оценка доли особенно нестабильна.
WITH segments AS (
    SELECT a.dataset_id, a.housing_status, a.payment_type, count(*) AS applications,
           avg(f.fraud_bool) AS fraud_rate
    FROM applications a JOIN fraud_labels f USING (application_id)
    GROUP BY a.dataset_id, a.housing_status, a.payment_type HAVING count(*) >= 1000
)
SELECT *, dense_rank() OVER (PARTITION BY dataset_id ORDER BY fraud_rate DESC) AS risk_rank
FROM segments ORDER BY dataset_id, risk_rank;
