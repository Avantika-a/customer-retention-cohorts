-- Cleaning: keep real, completed product purchases by identified customers.
CREATE OR REPLACE TABLE raw AS SELECT * FROM read_parquet('data/raw/online_retail.parquet');

CREATE OR REPLACE TABLE orders AS
SELECT DISTINCT                                        -- drop exact duplicate lines
    InvoiceNo AS invoice, StockCode AS stock_code, Description AS description,
    Quantity AS quantity, UnitPrice AS unit_price, Quantity * UnitPrice AS line_revenue,
    InvoiceDate AS invoice_ts, CAST(CustomerID AS INTEGER) AS customer_id, Country AS country
FROM raw
WHERE CustomerID IS NOT NULL                           -- guest checkouts can't be tracked over time
  AND NOT starts_with(InvoiceNo, 'C')                  -- cancellations
  AND Quantity > 0 AND UnitPrice > 0                   -- returns, adjustments, free samples
  AND StockCode NOT IN ('POST', 'D', 'M', 'BANK CHARGES', 'DOT', 'CRUK', 'C2', 'PADS', 'AMAZONFEE');  -- fees, not products

-- One row per invoice, tagged with the customer's first-purchase (cohort) month.
CREATE OR REPLACE TABLE invoices AS
WITH inv AS (
    SELECT invoice, customer_id, country, min(invoice_ts) AS invoice_ts, sum(line_revenue) AS revenue
    FROM orders GROUP BY invoice, customer_id, country
)
SELECT *,
    date_trunc('month', invoice_ts) AS order_month,
    date_trunc('month', min(invoice_ts) OVER (PARTITION BY customer_id)) AS cohort_month
FROM inv;
