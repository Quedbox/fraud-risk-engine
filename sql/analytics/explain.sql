-- Выполняйте после ANALYZE: стоимость плана зависит от реального объёма и статистики.
EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT)
SELECT a.month, count(*), avg(f.fraud_bool)
FROM applications a JOIN fraud_labels f USING (application_id)
WHERE a.month = 6 GROUP BY a.month;
