-- Все повторы скоринга одной заявки сохраняются; для витрины берём последний прогноз версии.
WITH ranked AS (
    SELECT *, row_number() OVER (
        PARTITION BY application_id, model_version ORDER BY created_at DESC, prediction_id DESC
    ) AS position FROM prediction_outcomes
)
SELECT model_version, decision, count(*) AS applications, avg(risk_score) AS mean_risk,
       count(*) FILTER (WHERE outcome = 'false_positive') AS false_positives,
       count(*) FILTER (WHERE outcome = 'false_negative') AS false_negatives,
       count(*) FILTER (WHERE fraud_bool IS NULL) AS pending_labels,
       count(*) * 1.0 / sum(count(*)) OVER (PARTITION BY model_version) AS decision_share
FROM ranked WHERE position = 1 GROUP BY model_version, decision ORDER BY model_version, decision;
