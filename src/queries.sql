-- DuckDB aggregation layer (optional; the Python core uses pandas).
-- Load the generated CSV, then aggregate a period comparison.
-- Example: duckdb -c ".read src/queries.sql"

CREATE OR REPLACE VIEW daily_kpi AS
SELECT * FROM read_csv_auto('data/daily_kpi.csv');

-- Period totals (edit the dates for the comparison you want).
SELECT
    CASE
        WHEN date BETWEEN DATE '2026-02-23' AND DATE '2026-03-01'
            THEN 'before'
        WHEN date BETWEEN DATE '2026-03-02' AND DATE '2026-03-08'
            THEN 'after'
    END AS period,
    SUM(sessions) AS sessions,
    SUM(orders) AS orders,
    SUM(revenue) AS revenue,
    SUM(orders)::DOUBLE / SUM(sessions) AS cvr,
    SUM(revenue) / SUM(orders) AS aov
FROM daily_kpi
WHERE date BETWEEN DATE '2026-02-23' AND DATE '2026-03-08'
GROUP BY period
ORDER BY period;

-- Segment revenue by channel and period (input to contribution analysis).
SELECT
    channel,
    SUM(CASE WHEN date <= DATE '2026-03-01' THEN revenue ELSE 0 END)
        AS revenue_before,
    SUM(CASE WHEN date >= DATE '2026-03-02' THEN revenue ELSE 0 END)
        AS revenue_after
FROM daily_kpi
WHERE date BETWEEN DATE '2026-02-23' AND DATE '2026-03-08'
GROUP BY channel
ORDER BY ABS(revenue_after - revenue_before) DESC;

-- Completeness check: rows per day (expected 240 = 5x4x3x4 combos).
SELECT date, COUNT(*) AS rows_present
FROM daily_kpi
GROUP BY date
HAVING COUNT(*) < 240
ORDER BY date;
