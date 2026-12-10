SELECT dataset_id, month, count(*) AS applications,
       avg(CASE WHEN prev_address_months_count = -1 OR prev_address_months_count IS NULL
                THEN 1.0 ELSE 0.0 END) AS previous_address_missing,
       avg(CASE WHEN bank_months_count = -1 OR bank_months_count IS NULL
                THEN 1.0 ELSE 0.0 END) AS bank_history_missing
FROM applications GROUP BY dataset_id, month ORDER BY dataset_id, month;
