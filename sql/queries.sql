-- name: cleaning_summary
SELECT
    (SELECT count(*) FROM raw)                                            AS raw_lines,
    (SELECT count(*) FROM raw WHERE CustomerID IS NULL)                   AS no_customer_id,
    (SELECT count(*) FROM raw WHERE starts_with(InvoiceNo, 'C'))          AS cancellation_lines,
    (SELECT count(*) FROM orders)                                         AS clean_lines,
    (SELECT count(DISTINCT invoice) FROM orders)                          AS invoices,
    (SELECT count(DISTINCT customer_id) FROM orders)                      AS customers,
    (SELECT round(sum(line_revenue), 0) FROM orders)                      AS revenue_gbp;

-- name: cohort_retention
-- % of each monthly cohort that bought again N months after their first month.
WITH activity AS (
    SELECT DISTINCT customer_id, cohort_month,
           date_diff('month', cohort_month, order_month) AS month_number
    FROM invoices
),
sizes AS (
    SELECT cohort_month, count(*) AS cohort_size FROM activity WHERE month_number = 0 GROUP BY cohort_month
)
SELECT a.cohort_month, s.cohort_size, a.month_number,
       count(*) AS active_customers,
       round(100.0 * count(*) / s.cohort_size, 1) AS retention_pct
FROM activity a JOIN sizes s USING (cohort_month)
GROUP BY a.cohort_month, s.cohort_size, a.month_number
ORDER BY a.cohort_month, a.month_number;

-- name: retention_curves
-- Compare like with like. The Dec 2010 "cohort" holds every customer already active when the data starts
-- (they are not new customers), so it is shown separately from genuinely new 2011 cohorts.
-- Jan-Jun 2011 cohorts are all observed for 5 full months, so months 0-5 use the same customers throughout.
WITH activity AS (
    SELECT DISTINCT customer_id, cohort_month, date_diff('month', cohort_month, order_month) AS month_number
    FROM invoices
),
grouped AS (
    SELECT *, CASE WHEN cohort_month = DATE '2010-12-01' THEN 'Dec 2010 (existing customers)'
                   WHEN cohort_month BETWEEN DATE '2011-01-01' AND DATE '2011-06-01' THEN 'Jan-Jun 2011 (new customers)'
              END AS cohort_group
    FROM activity
),
counts AS (
    SELECT cohort_group, month_number, count(*) AS customers_active
    FROM grouped
    WHERE (cohort_group LIKE 'Dec 2010%' AND month_number <= 11)
       OR (cohort_group LIKE 'Jan-Jun%' AND month_number <= 5)
    GROUP BY cohort_group, month_number
)
SELECT cohort_group, month_number, customers_active,
       round(100.0 * customers_active / first_value(customers_active) OVER (PARTITION BY cohort_group ORDER BY month_number), 1) AS retention_pct
FROM counts
ORDER BY cohort_group, month_number;

-- name: repeat_purchase
WITH c AS (
    SELECT customer_id, count(*) AS n_invoices, sum(revenue) AS revenue, min(invoice_ts) AS first_ts
    FROM invoices GROUP BY customer_id
),
second_order AS (
    SELECT customer_id, invoice_ts AS second_ts
    FROM (SELECT customer_id, invoice_ts,
                 row_number() OVER (PARTITION BY customer_id ORDER BY invoice_ts) AS rn
          FROM invoices)
    WHERE rn = 2
)
SELECT count(*) AS customers,
       count(*) FILTER (WHERE n_invoices >= 2) AS repeat_customers,
       round(100.0 * count(*) FILTER (WHERE n_invoices >= 2) / count(*), 1) AS repeat_rate_pct,
       median(date_diff('day', first_ts, second_ts)) AS median_days_to_2nd_order,
       round(100 * sum(revenue) FILTER (WHERE n_invoices >= 2) / sum(revenue), 1) AS repeat_customer_revenue_pct
FROM c LEFT JOIN second_order USING (customer_id);

-- name: rfm_segments
-- RFM scoring with quintiles. Reference date = day after the last invoice.
WITH base AS (
    SELECT customer_id,
           date_diff('day', max(invoice_ts), (SELECT max(invoice_ts) FROM invoices) + INTERVAL 1 DAY) AS recency_days,
           count(*) AS frequency,
           sum(revenue) AS monetary
    FROM invoices GROUP BY customer_id
),
scored AS (
    SELECT *,
           6 - ntile(5) OVER (ORDER BY recency_days) AS r,   -- recent = 5
           ntile(5) OVER (ORDER BY frequency)       AS f,
           ntile(5) OVER (ORDER BY monetary)        AS m
    FROM base
),
segmented AS (
    SELECT *,
        CASE
            WHEN r >= 4 AND f >= 4                THEN 'Champions'
            WHEN r >= 3 AND f >= 3                THEN 'Loyal'
            WHEN r >= 4 AND f <= 2                THEN 'New / promising'
            WHEN r <= 2 AND f >= 3                THEN 'At risk'
            WHEN r = 3 AND f <= 2                 THEN 'Needs attention'
            ELSE 'Hibernating'
        END AS segment
    FROM scored
)
SELECT segment, count(*) AS customers,
       round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct_customers,
       round(sum(monetary), 0) AS revenue_gbp,
       round(100 * sum(monetary) / sum(sum(monetary)) OVER (), 1) AS pct_revenue,
       round(median(recency_days), 0) AS median_recency_days,
       round(avg(frequency), 1) AS avg_orders,
       round(avg(monetary), 0) AS avg_spend_gbp
FROM segmented GROUP BY segment ORDER BY revenue_gbp DESC;

-- name: retention_by_country
-- First-month cohort behaviour for the largest markets: share of customers who ever returned.
SELECT country, count(*) AS customers,
       round(100.0 * count(*) FILTER (WHERE n >= 2) / count(*), 1) AS repeat_rate_pct,
       round(avg(revenue), 0) AS avg_customer_revenue_gbp
FROM (SELECT customer_id, any_value(country) AS country, count(*) AS n, sum(revenue) AS revenue
      FROM invoices GROUP BY customer_id)
GROUP BY country HAVING count(*) >= 25
ORDER BY customers DESC;
