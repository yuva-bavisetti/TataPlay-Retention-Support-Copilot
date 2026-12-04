-- Q1. Successful recharge revenue by plan.
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    AVG(r.amount_inr) AS average_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count
FROM recharges AS r
INNER JOIN subscribers AS s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans AS p ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC, p.plan_name;

-- Q2. Keep subscribers for whom the join found no successful recharge.
SELECT s.subscriber_id, s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3. Rank subscribers within each city by their total successful spend.
WITH subscriber_totals AS (
    SELECT s.city, s.subscriber_id, COALESCE(SUM(r.amount_inr), 0) AS total_inr
    FROM subscribers AS s
    LEFT JOIN recharges AS r
        ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT
    city,
    subscriber_id,
    total_inr,
    RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS spend_rank,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city ORDER BY total_inr DESC, subscriber_id
    ) AS row_number
FROM subscriber_totals
ORDER BY city, row_number;

-- Q4. Running successful spend for TP00010 in deterministic payment order.
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
