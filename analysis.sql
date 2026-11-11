-- =============================================================================
-- DataPilot AI — Enterprise Analytics SQL Architecture
-- =============================================================================
-- Author:    DataPilot AI (Senior Data Analyst & BI Engineer)
-- Version:   2.0.0
-- Engine:    DuckDB (compatible with PostgreSQL / Snowflake / BigQuery syntax)
-- Purpose:   Full analytical pipeline from staging through RFM segmentation,
--            trend analysis, delivery variance, and category revenue aggregation.
--
-- Architecture:
--   CTE 1: Staging (stg_orders, stg_order_items, stg_customers, stg_products)
--   CTE 2: Fact Denormalized (fact_orders_denormalized — single grain join)
--   CTE 3: RFM Segmentation (NTILE(4) quantile scoring, 4-tier classification)
--   CTE 4: MoM & YoY Trend Window Functions (LAG-based period comparison)
--   CTE 5: Delivery Performance & Variance Analysis (SLA breach, route latency)
--   CTE 6: Category Revenue Aggregation (windowed GMV share, QoQ growth)
--
-- Hash-Key Contract (Data Vault 2.0):
--   key = UPPER(MD5(CONCAT_WS('||', COALESCE(UPPER(TRIM(CAST(col AS VARCHAR))), '') ...)))
-- =============================================================================


-- =============================================================================
-- CTE 1: STAGING LAYER
-- Cleaning, type casting, null token handling, whitespace normalisation
-- =============================================================================
WITH stg_customers AS (
    SELECT
        TRIM(customer_id)                               AS customer_id,
        TRIM(customer_unique_id)                        AS customer_unique_id,
        LPAD(TRIM(customer_zip_code_prefix), 5, '0')    AS customer_zip_code_prefix,
        LOWER(TRIM(customer_city))                      AS customer_city,
        UPPER(TRIM(customer_state))                     AS customer_state
    FROM clean_customers
    WHERE customer_id IS NOT NULL
      AND TRIM(customer_id) != ''
),

stg_orders AS (
    SELECT DISTINCT
        TRIM(order_id)                                  AS order_id,
        TRIM(customer_id)                               AS customer_id,
        LOWER(TRIM(order_status))                       AS order_status,
        CAST(order_purchase_timestamp AS TIMESTAMP)     AS order_purchase_timestamp,
        CAST(order_approved_at AS TIMESTAMP)            AS order_approved_at,
        CAST(order_delivered_carrier_date AS TIMESTAMP) AS order_delivered_carrier_date,
        CAST(order_delivered_customer_date AS TIMESTAMP) AS order_delivered_customer_date,
        CAST(order_estimated_delivery_date AS TIMESTAMP) AS order_estimated_delivery_date
    FROM clean_orders
    WHERE order_id IS NOT NULL
      AND TRIM(order_id) != ''
      AND order_purchase_timestamp IS NOT NULL
),

stg_order_items AS (
    SELECT DISTINCT
        TRIM(order_id)                                  AS order_id,
        CAST(order_item_id AS BIGINT)                   AS order_item_id,
        TRIM(product_id)                                AS product_id,
        TRIM(seller_id)                                 AS seller_id,
        CAST(shipping_limit_date AS TIMESTAMP)          AS shipping_limit_date,
        CAST(price AS DECIMAL(12, 2))                   AS price,
        CAST(freight_value AS DECIMAL(12, 2))           AS freight_value
    FROM clean_order_items
    WHERE order_id IS NOT NULL
      AND price IS NOT NULL
      AND price >= 0
),

stg_products AS (
    SELECT
        TRIM(p.product_id)                              AS product_id,
        COALESCE(
            t.product_category_name_english,
            p.product_category_name,
            'uncategorized'
        )                                               AS category
    FROM clean_products p
    LEFT JOIN clean_category_translation t
        ON t.product_category_name = p.product_category_name
),


-- =============================================================================
-- CTE 2: FACT DENORMALIZED TABLE
-- Single-grain join: one row per order item with all dimensional attributes
-- Excludes canceled/unavailable orders from revenue metrics
-- =============================================================================
fact_orders_denormalized AS (
    SELECT
        i.order_id,
        i.order_item_id,
        i.product_id,
        i.seller_id,
        o.customer_id,
        c.customer_unique_id,
        c.customer_state,
        o.order_status,
        o.order_purchase_timestamp,
        o.order_approved_at,
        o.order_delivered_carrier_date,
        o.order_delivered_customer_date,
        o.order_estimated_delivery_date,
        COALESCE(p.category, 'uncategorized')           AS category,
        i.price,
        i.freight_value,
        i.price + COALESCE(i.freight_value, 0)          AS gmv_with_freight,
        EXTRACT(YEAR FROM o.order_purchase_timestamp)   AS purchase_year,
        EXTRACT(MONTH FROM o.order_purchase_timestamp)  AS purchase_month,
        EXTRACT(QUARTER FROM o.order_purchase_timestamp) AS purchase_quarter,
        LPAD(CAST(EXTRACT(YEAR FROM o.order_purchase_timestamp) AS VARCHAR), 4, '0')
            || '-'
            || LPAD(CAST(EXTRACT(MONTH FROM o.order_purchase_timestamp) AS VARCHAR), 2, '0')
                                                        AS year_month,
        CAST(EXTRACT(YEAR FROM o.order_purchase_timestamp) AS VARCHAR)
            || '-Q'
            || CAST(EXTRACT(QUARTER FROM o.order_purchase_timestamp) AS VARCHAR)
                                                        AS year_quarter
    FROM stg_order_items i
    INNER JOIN stg_orders o
        ON o.order_id = i.order_id
    LEFT JOIN stg_customers c
        ON c.customer_id = o.customer_id
    LEFT JOIN stg_products p
        ON p.product_id = i.product_id
    WHERE o.order_status NOT IN ('canceled', 'unavailable')
),


-- =============================================================================
-- CTE 3: RFM SEGMENTATION
-- Recency, Frequency, Monetary scoring using NTILE(4) window functions.
-- Classification:
--   High-Value: R >= 3 AND (F >= 3 OR M >= 3)
--   At-Risk:    R <= 2 AND (F >= 3 OR M >= 3)
--   New:        R >= 3 AND F <= 2 AND M <= 2
--   Lost:       all others (R <= 2, F <= 2, M <= 2)
-- =============================================================================
rfm_base AS (
    SELECT
        customer_unique_id,
        MAX(order_purchase_timestamp)                   AS last_purchase_date,
        COUNT(DISTINCT order_id)                        AS frequency,
        ROUND(CAST(SUM(price) AS DOUBLE), 2)            AS monetary
    FROM fact_orders_denormalized
    WHERE customer_unique_id IS NOT NULL
    GROUP BY customer_unique_id
),

rfm_reference AS (
    SELECT MAX(last_purchase_date) AS reference_date
    FROM rfm_base
),

rfm_scored AS (
    SELECT
        r.customer_unique_id,
        CAST(EXTRACT(EPOCH FROM (ref.reference_date - r.last_purchase_date)) / 86400.0 AS INT)
                                                        AS recency_days,
        r.frequency,
        r.monetary,
        -- Recency: lower days = more recent = higher score (reverse scoring)
        NTILE(4) OVER (ORDER BY
            EXTRACT(EPOCH FROM (ref.reference_date - r.last_purchase_date)) DESC
        )                                               AS r_score,
        -- Frequency: higher count = higher score
        NTILE(4) OVER (ORDER BY r.frequency ASC)       AS f_score,
        -- Monetary: higher spend = higher score
        NTILE(4) OVER (ORDER BY r.monetary ASC)         AS m_score
    FROM rfm_base r
    CROSS JOIN rfm_reference ref
),

rfm_segmented AS (
    SELECT
        customer_unique_id,
        recency_days,
        frequency,
        monetary,
        r_score,
        f_score,
        m_score,
        CASE
            WHEN r_score >= 3 AND (f_score >= 3 OR m_score >= 3)
                THEN 'High-Value'
            WHEN r_score <= 2 AND (f_score >= 3 OR m_score >= 3)
                THEN 'At-Risk'
            WHEN r_score >= 3 AND f_score <= 2 AND m_score <= 2
                THEN 'New'
            ELSE 'Lost'
        END                                             AS rfm_segment
    FROM rfm_scored
),

-- RFM Summary Aggregation
rfm_summary AS (
    SELECT
        rfm_segment,
        COUNT(*)                                        AS customer_count,
        ROUND(CAST(SUM(monetary) AS DOUBLE), 2)         AS segment_revenue,
        ROUND(CAST(AVG(monetary) AS DOUBLE), 2)         AS avg_clv,
        ROUND(CAST(AVG(recency_days) AS DOUBLE), 1)     AS avg_recency_days,
        ROUND(CAST(AVG(frequency) AS DOUBLE), 1)        AS avg_frequency,
        ROUND(
            CAST(SUM(monetary) AS DOUBLE)
            / NULLIF((SELECT SUM(monetary) FROM rfm_segmented), 0)
            * 100.0,
        2)                                              AS revenue_share_pct
    FROM rfm_segmented
    GROUP BY rfm_segment
    ORDER BY segment_revenue DESC
),


-- =============================================================================
-- CTE 4: MoM & YoY TREND ANALYSIS
-- Month-over-Month and Year-over-Year growth using LAG() window functions
-- =============================================================================
monthly_revenue AS (
    SELECT
        year_month,
        ROUND(CAST(SUM(price) AS DOUBLE), 2)            AS gmv,
        COUNT(DISTINCT order_id)                        AS orders,
        COUNT(DISTINCT customer_unique_id)              AS unique_customers
    FROM fact_orders_denormalized
    GROUP BY year_month
    ORDER BY year_month
),

monthly_growth AS (
    SELECT
        year_month,
        gmv,
        orders,
        unique_customers,

        -- MoM Revenue Growth (LAG 1 period)
        LAG(gmv, 1) OVER (ORDER BY year_month)          AS prev_month_gmv,
        LEAD(gmv, 1) OVER (ORDER BY year_month)         AS next_month_gmv,
        ROUND(
            CASE
                WHEN LAG(gmv, 1) OVER (ORDER BY year_month) > 0
                THEN ((gmv - LAG(gmv, 1) OVER (ORDER BY year_month))
                      / LAG(gmv, 1) OVER (ORDER BY year_month)) * 100.0
                ELSE 0.0
            END,
        2)                                              AS mom_revenue_growth_pct,

        -- MoM Order Growth (LAG 1 period)
        LAG(orders, 1) OVER (ORDER BY year_month)       AS prev_month_orders,
        ROUND(
            CASE
                WHEN LAG(orders, 1) OVER (ORDER BY year_month) > 0
                THEN ((CAST(orders AS DOUBLE) - LAG(orders, 1) OVER (ORDER BY year_month))
                      / LAG(orders, 1) OVER (ORDER BY year_month)) * 100.0
                ELSE 0.0
            END,
        2)                                              AS mom_orders_growth_pct,

        -- YoY Revenue Growth (LAG 12 periods)
        LAG(gmv, 12) OVER (ORDER BY year_month)         AS prev_year_gmv,
        ROUND(
            CASE
                WHEN LAG(gmv, 12) OVER (ORDER BY year_month) > 0
                THEN ((gmv - LAG(gmv, 12) OVER (ORDER BY year_month))
                      / LAG(gmv, 12) OVER (ORDER BY year_month)) * 100.0
                ELSE 0.0
            END,
        2)                                              AS yoy_revenue_growth_pct,

        -- Running cumulative GMV
        SUM(gmv) OVER (ORDER BY year_month
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                                                        AS cumulative_gmv
    FROM monthly_revenue
),


-- =============================================================================
-- CTE 5: DELIVERY PERFORMANCE & VARIANCE ANALYSIS
-- Estimated vs Actual delivery time, SLA breach flags, route bottlenecks
-- =============================================================================
delivery_base AS (
    SELECT
        order_id,
        customer_state,
        order_purchase_timestamp,
        order_delivered_customer_date,
        order_estimated_delivery_date,

        -- Transit lead time (purchase -> delivered) in days
        ROUND(
            EXTRACT(EPOCH FROM (order_delivered_customer_date - order_purchase_timestamp))
            / 86400.0,
        2)                                              AS delivery_lead_days,

        -- Variance: positive = late, negative = early, zero = on time
        ROUND(
            EXTRACT(EPOCH FROM (order_delivered_customer_date - order_estimated_delivery_date))
            / 86400.0,
        2)                                              AS delivery_variance_days,

        -- SLA Breach Flags
        CASE
            WHEN order_delivered_customer_date > order_estimated_delivery_date
            THEN TRUE ELSE FALSE
        END                                             AS is_late,
        CASE
            WHEN order_delivered_customer_date < order_estimated_delivery_date
            THEN TRUE ELSE FALSE
        END                                             AS is_early

    FROM fact_orders_denormalized
    WHERE order_delivered_customer_date IS NOT NULL
      AND order_estimated_delivery_date IS NOT NULL
),

delivery_summary AS (
    SELECT
        COUNT(*)                                        AS total_delivered_orders,
        SUM(CASE WHEN NOT is_late THEN 1 ELSE 0 END)   AS on_time_orders,
        SUM(CASE WHEN is_late THEN 1 ELSE 0 END)       AS late_orders,
        SUM(CASE WHEN is_early THEN 1 ELSE 0 END)      AS early_orders,
        ROUND(
            CAST(SUM(CASE WHEN NOT is_late THEN 1 ELSE 0 END) AS DOUBLE)
            / NULLIF(COUNT(*), 0) * 100.0,
        2)                                              AS on_time_rate_pct,
        ROUND(AVG(delivery_lead_days), 2)               AS avg_delivery_lead_days,
        ROUND(AVG(CASE WHEN is_late THEN delivery_variance_days END), 2)
                                                        AS avg_late_delay_days
    FROM delivery_base
),

-- Top 5 bottleneck routes by late delivery rate (min 10 orders)
delivery_route_bottlenecks AS (
    SELECT
        customer_state                                  AS route,
        COUNT(*)                                        AS route_orders,
        SUM(CASE WHEN is_late THEN 1 ELSE 0 END)       AS route_late_orders,
        ROUND(
            CAST(SUM(CASE WHEN is_late THEN 1 ELSE 0 END) AS DOUBLE)
            / NULLIF(COUNT(*), 0) * 100.0,
        2)                                              AS late_rate_pct,
        ROUND(AVG(delivery_variance_days), 2)           AS avg_variance_days
    FROM delivery_base
    GROUP BY customer_state
    HAVING COUNT(*) >= 10
    ORDER BY late_rate_pct DESC
    LIMIT 5
),


-- =============================================================================
-- CTE 6: CATEGORY REVENUE AGGREGATION
-- Windowed share of platform GMV, QoQ growth, unit economics
-- =============================================================================
category_totals AS (
    SELECT
        category,
        COUNT(*)                                        AS order_items,
        COUNT(DISTINCT order_id)                        AS orders,
        ROUND(CAST(SUM(price) AS DOUBLE), 2)            AS total_revenue,
        ROUND(CAST(COALESCE(SUM(freight_value), 0) AS DOUBLE), 2)
                                                        AS total_freight,
        ROUND(
            CAST(SUM(price) AS DOUBLE)
            / NULLIF(COUNT(DISTINCT order_id), 0),
        2)                                              AS avg_order_value,
        -- Freight drag ratio (freight as % of revenue)
        ROUND(
            CAST(COALESCE(SUM(freight_value), 0) AS DOUBLE)
            / NULLIF(CAST(SUM(price) AS DOUBLE), 0) * 100.0,
        2)                                              AS freight_drag_pct
    FROM fact_orders_denormalized
    GROUP BY category
),

platform_gmv AS (
    SELECT SUM(total_revenue) AS platform_total_revenue
    FROM category_totals
),

-- Quarterly revenue per category for QoQ Growth calculation
category_quarterly AS (
    SELECT
        category,
        year_quarter,
        ROUND(CAST(SUM(price) AS DOUBLE), 2)            AS quarter_revenue,
        LAG(ROUND(CAST(SUM(price) AS DOUBLE), 2))
            OVER (PARTITION BY category ORDER BY year_quarter)
                                                        AS prev_quarter_revenue
    FROM fact_orders_denormalized
    GROUP BY category, year_quarter
),

-- Latest quarter QoQ growth per category
latest_qoq AS (
    SELECT
        category,
        ROUND(
            CASE
                WHEN prev_quarter_revenue > 0
                THEN ((quarter_revenue - prev_quarter_revenue)
                      / prev_quarter_revenue) * 100.0
                WHEN quarter_revenue > 0
                THEN 100.00
                ELSE 0.00
            END,
        2)                                              AS qoq_growth_pct
    FROM category_quarterly
    -- Keep only the latest quarter per category
    QUALIFY ROW_NUMBER() OVER (PARTITION BY category ORDER BY year_quarter DESC) = 1
),

-- Final category revenue with windowed GMV share and QoQ growth
category_revenue_final AS (
    SELECT
        c.category                                      AS "Category",
        c.total_revenue                                 AS "Total_Revenue",
        c.orders                                        AS "Order_Count",
        c.avg_order_value                               AS "Avg_Order_Value",
        ROUND(
            (c.total_revenue / p.platform_total_revenue) * 100.0,
        2)                                              AS "Revenue_Share_Pct",
        COALESCE(q.qoq_growth_pct, 0.00)                AS "QoQ_Growth_Pct",
        c.total_freight                                 AS "Total_Freight",
        c.freight_drag_pct                              AS "Freight_Drag_Pct",
        c.order_items                                   AS "Order_Items",
        -- Windowed rank by revenue
        ROW_NUMBER() OVER (ORDER BY c.total_revenue DESC)
                                                        AS revenue_rank,
        -- Cumulative revenue share (Pareto / 80-20 analysis)
        ROUND(
            SUM(c.total_revenue) OVER (
                ORDER BY c.total_revenue DESC
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) / p.platform_total_revenue * 100.0,
        2)                                              AS cumulative_revenue_share_pct
    FROM category_totals c
    CROSS JOIN platform_gmv p
    LEFT JOIN latest_qoq q
        ON c.category = q.category
    ORDER BY c.total_revenue DESC
)


-- =============================================================================
-- QUERY OUTPUTS
-- Execute each SELECT independently to retrieve results per analytical domain
-- =============================================================================

-- ▸ OUTPUT 1: Category Revenue Breakdown (matches category_revenue.csv schema)
SELECT
    "Category",
    "Total_Revenue",
    "Order_Count",
    "Avg_Order_Value",
    "Revenue_Share_Pct",
    "QoQ_Growth_Pct"
FROM category_revenue_final
ORDER BY "Total_Revenue" DESC;

-- ▸ OUTPUT 2: Category Revenue with Unit Economics & Pareto Analysis
-- SELECT
--     "Category",
--     "Total_Revenue",
--     "Order_Count",
--     "Avg_Order_Value",
--     "Revenue_Share_Pct",
--     "QoQ_Growth_Pct",
--     "Total_Freight",
--     "Freight_Drag_Pct",
--     revenue_rank,
--     cumulative_revenue_share_pct
-- FROM category_revenue_final
-- ORDER BY "Total_Revenue" DESC;

-- ▸ OUTPUT 3: RFM Customer Segmentation Summary
-- SELECT * FROM rfm_summary ORDER BY segment_revenue DESC;

-- ▸ OUTPUT 4: Individual RFM Customer Scores
-- SELECT * FROM rfm_segmented ORDER BY monetary DESC LIMIT 100;

-- ▸ OUTPUT 5: Monthly Revenue Trend with MoM & YoY Growth
-- SELECT * FROM monthly_growth ORDER BY year_month;

-- ▸ OUTPUT 6: Delivery Performance KPIs
-- SELECT * FROM delivery_summary;

-- ▸ OUTPUT 7: Top 5 Delivery Bottleneck Routes
-- SELECT * FROM delivery_route_bottlenecks;

-- ▸ OUTPUT 8: Detailed Delivery Variance (per order)
-- SELECT * FROM delivery_base ORDER BY delivery_variance_days DESC LIMIT 100;
