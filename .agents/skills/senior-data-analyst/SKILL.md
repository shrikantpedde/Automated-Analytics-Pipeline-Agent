---
name: senior-data-analyst
description: Use when building, debugging, or upgrading dataset ingestion, schema profiling, EDA, statistical analysis, anomaly detection, or LLM insight prompts in datapilot-ai.
---

# Senior & Lead Data Analyst Engineering Standard

Apply these standards whenever modifying analytics, profiling, SQL/Pandas execution, or insight generation modules:

1. **Defensive Ingestion & Semantic Profiling**
   - Always support multi-encoding fallback (`utf-8` -> `utf-8-sig` -> `latin1`), delimiter sniffing, and messy header cleanup.
   - Classify columns semantically, not just by raw dtype: distinguish IDs/keys, booleans, currency/unit strings (strip symbols before casting), percentages, datetimes, high-cardinality categoricals, and zero-variance columns.
   - Quantify data health upfront: row count, duplicate rate, null percentage per column, and skewed missingness.

2. **Distribution-Aware Statistics (No Naive Averages)**
   - Check skewness before summarizing numeric columns: report `Median + IQR` alongside `Mean + Std` whenever distribution is skewed.
   - Filter out spurious correlations: pair correlation values with sample size ($n$) and statistical/practical significance thresholds.
   - Never run numeric aggregations on ID columns or uncleaned string columns.

3. **Time-Series & Segmentation Rigor**
   - When a valid datetime column exists, compute period-over-period deltas (MoM/WoW/YoY), trend direction, and IQR/Z-score anomalies automatically.
   - Break down top KPIs across meaningful low-to-medium cardinality dimensions (Pareto 80/20 concentration, top/bottom contributors) rather than giving flat global totals.

4. **Grounded Executive Insights**
   - Pass only verified, deterministic metrics in structured JSON/markdown to the LLM—never ask the LLM to calculate numbers from raw rows.
   - Every insight must follow: **Observation (exact metric) -> Driver/Segment -> Business Action + Data Caveat**.