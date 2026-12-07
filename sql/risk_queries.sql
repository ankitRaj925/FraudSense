-- name: fraud_by_type
SELECT type,
       COUNT(*) AS txns,
       SUM(isFraud) AS frauds,
       ROUND(100.0 * SUM(isFraud) / COUNT(*), 2) AS fraud_pct
FROM transactions
GROUP BY type
ORDER BY frauds DESC;

-- name: account_emptied_pattern
SELECT COUNT(*) AS emptied_txns,
       SUM(isFraud) AS frauds_among_them,
       ROUND(100.0 * SUM(isFraud) / COUNT(*), 2) AS fraud_pct
FROM transactions
WHERE type IN ('TRANSFER', 'CASH_OUT')
  AND oldbalanceOrg > 0
  AND amount = oldbalanceOrg;

-- name: fraud_by_amount_bucket
SELECT CASE
         WHEN amount < 10000 THEN '1. < 10K'
         WHEN amount < 100000 THEN '2. 10K-100K'
         WHEN amount < 1000000 THEN '3. 100K-1M'
         ELSE '4. > 1M'
       END AS amount_bucket,
       COUNT(*) AS txns,
       SUM(isFraud) AS frauds,
       ROUND(100.0 * SUM(isFraud) / COUNT(*), 2) AS fraud_pct
FROM transactions
GROUP BY amount_bucket
ORDER BY amount_bucket;

-- name: fraud_by_hour_of_day
SELECT (step % 24) AS hour_of_day,
       COUNT(*) AS txns,
       SUM(isFraud) AS frauds
FROM transactions
GROUP BY hour_of_day
ORDER BY frauds DESC
LIMIT 5;

-- name: top_10_largest_transactions
SELECT txn_id, type, amount, isFraud
FROM transactions
ORDER BY amount DESC
LIMIT 10;