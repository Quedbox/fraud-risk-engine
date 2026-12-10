# Реальные планы PostgreSQL 17

Сняты после ANALYZE на локальном миллионе строк. Это одиночные измерения; сравнения до/после индекса и заявлений об ускорении нет.

## monthly_join

```sql
SELECT a.month, count(*), avg(f.fraud_bool) FROM applications a JOIN fraud_labels f USING(application_id) WHERE a.month=6 GROUP BY a.month
```

```text
Finalize GroupAggregate  (cost=9742.93..28572.47 rows=1 width=42) (actual time=135.525..137.462 rows=1 loops=1)
  Buffers: shared hit=3532 read=16056
  ->  Gather  (cost=9742.93..28572.45 rows=2 width=42) (actual time=135.234..137.456 rows=3 loops=1)
        Workers Planned: 2
        Workers Launched: 2
        Buffers: shared hit=3532 read=16056
        ->  Partial GroupAggregate  (cost=8742.93..27572.25 rows=1 width=42) (actual time=131.924..131.925 rows=1 loops=3)
              Buffers: shared hit=3532 read=16056
              ->  Parallel Hash Join  (cost=8742.93..27343.35 rows=45778 width=4) (actual time=101.399..130.130 rows=36056 loops=3)
                    Hash Cond: (f.application_id = a.application_id)
                    Buffers: shared hit=3532 read=16056
                    ->  Parallel Seq Scan on fraud_labels f  (cost=0.00..17506.67 rows=416667 width=73) (actual time=0.141..30.428 rows=333333 loops=3)
                          Buffers: shared hit=1991 read=11349
                    ->  Parallel Hash  (cost=7935.30..7935.30 rows=64610 width=73) (actual time=42.382..42.382 rows=36056 loops=3)
                          Buckets: 131072  Batches: 1  Memory Usage: 12928kB
                          Buffers: shared hit=1469 read=4707
                          ->  Parallel Index Scan using applications_month_idx on applications a  (cost=0.42..7935.30 rows=64610 width=73) (actual time=0.414..35.565 rows=36056 loops=3)
                                Index Cond: (month = 6)
                                Buffers: shared hit=1469 read=4707
Planning:
  Buffers: shared hit=25
Planning Time: 0.164 ms
Execution Time: 137.482 ms
```

## historical_segment

```sql
SELECT a.housing_status, count(*), avg(f.fraud_bool) FROM applications a JOIN fraud_labels f USING(application_id) WHERE a.month < 6 GROUP BY a.housing_status HAVING count(*) >= 1000
```

```text
Finalize GroupAggregate  (cost=101192.39..101194.23 rows=2 width=43) (actual time=1025.709..1291.694 rows=6 loops=1)
  Group Key: a.housing_status
  Filter: (count(*) >= 1000)
  Rows Removed by Filter: 1
  Buffers: shared hit=416 read=58134 written=1036, temp read=20174 written=20308
  ->  Gather Merge  (cost=101192.39..101194.02 rows=14 width=43) (actual time=1025.702..1291.683 rows=21 loops=1)
        Workers Planned: 2
        Workers Launched: 2
        Buffers: shared hit=416 read=58134 written=1036, temp read=20174 written=20308
        ->  Sort  (cost=100192.37..100192.38 rows=7 width=43) (actual time=1022.695..1022.697 rows=7 loops=3)
              Sort Key: a.housing_status
              Sort Method: quicksort  Memory: 25kB
              Buffers: shared hit=416 read=58134 written=1036, temp read=20174 written=20308
              Worker 0:  Sort Method: quicksort  Memory: 25kB
              Worker 1:  Sort Method: quicksort  Memory: 25kB
              ->  Partial HashAggregate  (cost=100192.20..100192.27 rows=7 width=43) (actual time=1022.673..1022.675 rows=7 loops=3)
                    Group Key: a.housing_status
                    Batches: 1  Memory Usage: 24kB
                    Buffers: shared hit=400 read=58134 written=1036, temp read=20174 written=20308
                    Worker 0:  Batches: 1  Memory Usage: 24kB
                    Worker 1:  Batches: 1  Memory Usage: 24kB
                    ->  Parallel Hash Join  (cost=64325.34..97708.76 rows=331125 width=5) (actual time=919.505..995.630 rows=264996 loops=3)
                          Hash Cond: (f.application_id = a.application_id)
                          Buffers: shared hit=400 read=58134 written=1036, temp read=20174 written=20308
                          ->  Parallel Seq Scan on fraud_labels f  (cost=0.00..17506.67 rows=416667 width=73) (actual time=0.125..38.870 rows=333333 loops=3)
                                Buffers: shared read=13340
                          ->  Parallel Hash  (cost=55984.40..55984.40 rows=331035 width=74) (actual time=399.970..399.971 rows=264996 loops=3)
                                Buckets: 131072  Batches: 16  Memory Usage: 6528kB
                                Buffers: shared hit=394 read=44794 written=1036, temp written=8736
                                ->  Parallel Index Scan using applications_month_idx on applications a  (cost=0.42..55984.40 rows=331035 width=74) (actual time=0.250..186.148 rows=264996 loops=3)
                                      Index Cond: (month < 6)
                                      Buffers: shared hit=394 read=44794 written=1036
Planning:
  Buffers: shared hit=23
Planning Time: 0.154 ms
Execution Time: 1291.722 ms
```

## single_application

```sql
SELECT * FROM applications WHERE application_id = (SELECT application_id FROM applications ORDER BY application_id LIMIT 1)
```

```text
Index Scan using applications_pkey on applications  (cost=1.20..9.21 rows=1 width=378) (actual time=0.789..0.789 rows=1 loops=1)
  Index Cond: (application_id = (InitPlan 1).col1)
  Buffers: shared hit=5 read=5
  InitPlan 1
    ->  Limit  (cost=0.55..0.65 rows=1 width=71) (actual time=0.776..0.776 rows=1 loops=1)
          Buffers: shared hit=1 read=4
          ->  Index Only Scan using applications_pkey on applications applications_1  (cost=0.55..95025.93 rows=999728 width=71) (actual time=0.776..0.776 rows=1 loops=1)
                Heap Fetches: 0
                Buffers: shared hit=1 read=4
Planning:
  Buffers: shared hit=120 read=9 dirtied=4
Planning Time: 2.464 ms
Execution Time: 0.800 ms
```

План для точечного поиска показывает пользу первичного ключа. Агрегации и JOIN могут выбирать последовательное или bitmap-чтение: наличие индекса не означает, что он выгоден для любой доли таблицы.
