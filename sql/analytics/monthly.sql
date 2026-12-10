-- Динамика доли мошенничества и накопленного числа положительных меток.
SELECT *, sum(fraud_count) OVER (PARTITION BY dataset_id ORDER BY month) AS cumulative_fraud,
       fraud_rate - lag(fraud_rate) OVER (PARTITION BY dataset_id ORDER BY month) AS rate_change
FROM monthly_fraud ORDER BY dataset_id, month;
