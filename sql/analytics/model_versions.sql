-- Сравниваем только общие размеченные заявки двух явно выбранных версий.
WITH ranked AS (
    SELECT p.*, row_number() OVER (
        PARTITION BY application_id, model_version ORDER BY created_at DESC, prediction_id DESC
    ) AS position
    FROM predictions p WHERE model_version IN (:first_version, :second_version)
), common_applications AS (
    SELECT application_id FROM ranked WHERE position = 1
    GROUP BY application_id HAVING count(DISTINCT model_version) = 2
)
SELECT r.model_version, split_part(r.model_version, '-', 1) AS experiment_mode,
       count(*) AS labelled_applications, sum(f.fraud_bool) AS fraud_count,
       avg(power(r.risk_score - f.fraud_bool, 2)) AS brier_score,
       count(*) FILTER (WHERE r.decision = 'ALLOW' AND f.fraud_bool = 1) AS allowed_fraud,
       count(*) FILTER (WHERE r.decision = 'MANUAL_REVIEW') AS manual_reviews,
       count(*) FILTER (WHERE r.decision = 'HIGH_RISK' AND f.fraud_bool = 0) AS false_high_risk
FROM ranked r JOIN common_applications c USING (application_id)
JOIN fraud_labels f USING (application_id)
WHERE r.position = 1 GROUP BY r.model_version ORDER BY r.model_version;
