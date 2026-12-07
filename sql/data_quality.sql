-- name: total_rows
SELECT COUNT(*) AS total_rows FROM transactions;

-- name: null_check
SELECT
  SUM(amount IS NULL) AS null_amount,
  SUM(type IS NULL) AS null_type,
  SUM(nameOrig IS NULL) AS null_orig,
  SUM(nameDest IS NULL) AS null_dest
FROM transactions;

-- name: duplicate_check
SELECT COUNT(*) AS duplicate_groups FROM (
  SELECT step, type, amount, nameOrig, nameDest, COUNT(*) AS c
  FROM transactions
  GROUP BY step, type, amount, nameOrig, nameDest
  HAVING c > 1
);

-- name: invalid_amount
SELECT COUNT(*) AS zero_or_negative_amount FROM transactions WHERE amount <= 0;

-- name: origin_balance_mismatch
SELECT COUNT(*) AS origin_mismatch_rows,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM transactions), 2) AS pct
FROM transactions
WHERE ABS(
  CASE WHEN type = 'CASH_IN' THEN oldbalanceOrg + amount ELSE oldbalanceOrg - amount END
  - newbalanceOrig
) > 0.01;

-- name: destination_balance_mismatch
SELECT COUNT(*) AS dest_mismatch_rows,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM transactions WHERE type IN ('TRANSFER','CASH_OUT')), 2) AS pct_of_transfer_cashout
FROM transactions
WHERE type IN ('TRANSFER', 'CASH_OUT')
  AND ABS(oldbalanceDest + amount - newbalanceDest) > 0.01;