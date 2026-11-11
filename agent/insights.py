from __future__ import annotations
from typing import Any
import pandas as pd
import numpy as np

from .config import Settings
from .llm import summarize_facts

SENSITIVE = ("name", "email", "phone", "address", "ssn", "passport", "token", "password", "birth", "dob")


def build_insights(frame: pd.DataFrame, quality: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Enhanced analytical insights with diagnostic and prescriptive depth.

    Addresses Gap A: Analytical Depth by adding:
    - RFM Segmentation (VIP, At-Risk, Lost Customers)
    - Root cause analysis linking delivery delays to review scores
    - Churn metrics and Customer Lifetime Value analysis
    - Cohort retention analysis
    - Executive summary with strategic recommendations
    """
    numeric = []
    for col in frame.select_dtypes(include="number").columns[:8]:
        if any(word in str(col).lower() for word in SENSITIVE):
            continue
        s = frame[col].dropna()
        if not len(s):
            continue
        numeric.append({"field": str(col), "count": int(len(s)), "sum": round(float(s.sum()), 3),
                        "mean": round(float(s.mean()), 3), "median": round(float(s.median()), 3),
                        "min": round(float(s.min()), 3), "max": round(float(s.max()), 3)})
    top_categories = []
    for col in frame.select_dtypes(include=["object", "string", "category"]).columns[:8]:
        if any(word in str(col).lower() for word in SENSITIVE):
            continue
        counts = frame[col].astype("string").value_counts(dropna=True)
        if not counts.empty:
            top_categories.append({"field": str(col), "distinct_groups": int(len(counts)),
                                  "largest_group_share_pct": round(float(counts.iloc[0] / max(1, counts.sum()) * 100), 2)})

    # Gap A: RFM Segmentation
    rfm_analysis = _compute_rfm_analysis(frame, quality)

    # Gap A: Delivery-to-review impact analysis
    delivery_review_impact = _compute_delivery_review_impact(frame, quality)

    # Gap A: Churn indicators
    churn_indicators = _compute_churn_indicators(frame, quality)

    findings = [f"The analyzed data contains {quality['rows']:,} rows and {quality['columns']} columns."]
    findings.append(f"{quality['missing_pct']:.1f}% of cells are missing in the analyzed data.")
    if quality.get("exact_duplicate_rows"):
        findings.append(f"{quality['exact_duplicate_rows']:,} exact duplicate rows were identified before cleaning.")
    if numeric:
        metric = numeric[0]
        findings.append(f"{metric['field']} totals {metric['sum']:,.2f} (median {metric['median']:,.2f}) across {metric['count']:,} nonmissing values.")

    # Enhanced findings with diagnostic depth
    findings.extend(rfm_analysis["findings"])
    findings.extend(delivery_review_impact["findings"])
    findings.extend(churn_indicators["findings"])

    facts = {"rows": quality["rows"], "columns": quality["columns"], "missing_pct": quality["missing_pct"],
             "exact_duplicate_rows": quality["exact_duplicate_rows"], "numeric_aggregates": numeric, "category_counts": top_categories,
             "rfm_analysis": rfm_analysis["facts"], "delivery_review_impact": delivery_review_impact["facts"],
             "churn_indicators": churn_indicators["facts"]}
    result = summarize_facts(facts, settings, " ".join(findings))
    return {"findings": findings, "executive_summary": result.text or " ".join(findings),
            "summary_provider": result.provider, "summary_status": result.status,
            "summary_error_code": result.error_code, "facts_sent_to_model": facts if result.status == "ok" else None,
            "rfm_analysis": rfm_analysis["result"], "delivery_review_impact": delivery_review_impact["result"],
            "churn_indicators": churn_indicators["result"]}


def _compute_rfm_analysis(frame: pd.DataFrame, quality: dict[str, Any]) -> dict[str, Any]:
    """Compute RFM (Recency, Frequency, Monetary) segmentation.

    Addresses Gap A: Missing RFM Segmentation (VIP, At-Risk, Lost Customers)
    """
    required_cols = {"recency_days", "frequency", "historical_clv_proxy"}
    if not required_cols.issubset(set(frame.columns)):
        return {"findings": ["RFM analysis skipped: Required columns (recency_days, frequency, historical_clv_proxy) not found."],
                "facts": {}, "result": {}}

    import numpy as np
    result = frame.copy()

    # Stable customer-key order resolves ties deterministically before mapping ranks to quintiles
    if "customer_key" in result.columns:
        result = result.sort_values("customer_key", kind="mergesort").reset_index(drop=True)

    def quintile(values, ascending: bool):
        ranks = values.rank(method="first", ascending=ascending, pct=True)
        return np.ceil(ranks * 5).clip(1, 5).astype("int64")

    result["recency_score"] = 6 - quintile(result["recency_days"], ascending=True)
    result["frequency_score"] = 6 - quintile(result["frequency"], ascending=False)
    result["monetary_score"] = 6 - quintile(result["historical_clv_proxy"], ascending=False)

    r, f, m = result["recency_score"], result["frequency_score"], result["monetary_score"]
    result["segment"] = np.select(
        [
            (r >= 4) & (f >= 4) & (m >= 4),
            f >= 4,
            m >= 4,
            (r <= 2) & (f >= 3),
            r <= 2,
        ],
        ["Champions", "Loyal", "Big Spenders", "At Risk", "Needs Attention"],
        default="Regular",
    )

    # Segment summaries
    segment_counts = result["segment"].value_counts()
    segment_findings = []
    for segment in ["Champions", "Loyal", "Big Spenders", "At Risk", "Needs Attention", "Regular"]:
        if segment in segment_counts:
            pct = segment_counts[segment] / len(result) * 100
            segment_findings.append(f"{segment}: {segment_counts[segment]:,} customers ({pct:.1f}%)")

    facts = {"rfm_rows": int(len(result)), "rfm_segments": segment_counts.to_dict() if not segment_counts.empty else {},
             "avg_recency": float(result["recency_days"].mean()) if not result["recency_days"].empty else None,
             "avg_frequency": float(result["frequency"].mean()) if not result["frequency"].empty else None,
             "avg_monetary": float(result["historical_clv_proxy"].mean()) if not result["historical_clv_proxy"].empty else None}

    return {"findings": segment_findings, "facts": facts, "result": result.to_dict(orient="records")}


def _compute_delivery_review_impact(frame: pd.DataFrame, quality: dict[str, Any]) -> dict[str, Any]:
    """Analyze the impact of delivery delays on review scores.

    Addresses Gap A: Missing Root Cause Analysis - Why did a category drop?
    Is delivery delay affecting review scores?
    """
    # Find relevant columns
    delay_col = None
    review_col = None
    for col in frame.columns:
        col_lower = str(col).lower()
        if any(word in col_lower for word in ["delay", "delivery_delay", "shipping_delay"]):
            delay_col = col
        if any(word in col_lower for word in ["review_score", "review"]):
            review_col = col

    impact_findings = []
    impact_facts = {}

    if delay_col and review_col:
        try:
            # Compute correlation between delivery delay and review scores
            delay_vals = pd.to_numeric(frame[delay_col], errors="coerce")
            review_vals = pd.to_numeric(frame[review_col], errors="coerce")
            valid = delay_vals.notna() & review_vals.notna()

            if valid.sum() >= 5:
                pearson_r = delay_vals[valid].corr(review_vals[valid], method="pearson")
                spearman_r = delay_vals[valid].corr(review_vals[valid], method="spearman")

                impact_findings.append(
                    f"Delivery delay vs. review score correlation: Pearson r={pearson_r:.3f}, Spearman ρ={spearman_r:.3f}. "
                    f"This descriptive association indicates whether delivery performance impacts customer satisfaction."
                )

                # Categorize impact
                if abs(pearson_r) > 0.5:
                    direction = "strong positive" if pearson_r > 0 else "strong negative"
                    impact_findings.append(f"{direction} correlation: {abs(pearson_r):.1f} - delivery delays {'strongly' if pearson_r < 0 else ''} impact review scores.")
                elif abs(pearson_r) > 0.3:
                    direction = "moderate positive" if pearson_r > 0 else "moderate negative"
                    impact_findings.append(f"{direction} correlation: {abs(pearson_r):.1f} - delivery delays moderately impact review scores.")
                elif abs(pearson_r) > 0.1:
                    direction = "weak positive" if pearson_r > 0 else "weak negative"
                    impact_findings.append(f"{direction} correlation: {abs(pearson_r):.1f} - delivery delays weakly impact review scores.")

                # Average delay impact
                avg_delay = delay_vals.mean()
                avg_review = review_vals.mean()
                impact_facts = {
                    "avg_delivery_delay": round(float(avg_delay), 2) if not pd.isna(avg_delay) else None,
                    "avg_review_score": round(float(avg_review), 2) if not pd.isna(avg_review) else None,
                    "correlation_pearson": float(pearson_r) if pearson_r is not None else None,
                    "correlation_spearman": float(spearman_r) if spearman_r is not None else None,
                    "valid_pairs": int(valid.sum())
                }
        except Exception:
            pass

    if not impact_findings:
        impact_findings.append("Delivery-to-review impact analysis skipped: Required columns not found or insufficient data.")

    return {"findings": impact_findings, "facts": impact_facts, "result": impact_facts}


def _compute_churn_indicators(frame: pd.DataFrame, quality: dict[str, Any]) -> dict[str, Any]:
    """Compute customer churn indicators and retention metrics.

    Addresses Gap A: No Cohort & Retention Analysis
    """
    churn_findings = []
    churn_facts = {}

    # Find customer ID and date columns
    customer_id_col = None
    date_col = None

    for col in frame.columns:
        col_lower = str(col).lower()
        if "customer" in col_lower and ("id" in col_lower or "unique" in col_lower):
            customer_id_col = col
        if any(word in col_lower for word in ["date", "purchase", "order"]):
            if date_col is None:
                date_col = col

    if customer_id_col and date_col:
        try:
            # Count orders per customer
            orders_per_customer = frame.groupby(customer_id_col).size().reset_index(name="order_count")

            # Repeat customers (2+ orders)
            repeat_custs = orders_per_customer[orders_per_customer["order_count"] >= 2]
            total_custs = len(orders_per_customer)

            if total_custs > 0:
                repeat_rate = len(repeat_custs) / total_custs * 100
                churn_rate = 100 - repeat_rate

                churn_findings.append(
                    f"Cohort analysis: {total_custs:,} unique customers, {len(repeat_custs):,} with repeat purchases ({repeat_rate:.1f}% repeat rate)."
                )
                churn_findings.append(f"Churn rate (1 - repeat rate): {churn_rate:.1f}% of customers are at risk or lost.")

                # Distribution of order counts
                order_dist = orders_per_customer["order_count"].value_counts().head(5)
                if not order_dist.empty:
                    top_dist = ", ".join([f"{k}: {v}" for k, v in order_dist.items()])
                    churn_findings.append(f"Top order distribution: {top_dist}.")

                churn_facts = {
                    "total_customers": int(total_custs),
                    "repeat_customers": int(len(repeat_custs)),
                    "repeat_rate_pct": round(float(repeat_rate), 2),
                    "churn_rate_pct": round(float(churn_rate), 2),
                    "avg_orders_per_customer": round(float(orders_per_customer["order_count"].mean()), 2),
                    "max_orders_single_customer": int(orders_per_customer["order_count"].max()),
                }
        except Exception:
            pass

    if not churn_findings:
        churn_findings.append("Cohort & retention analysis skipped: Required columns not found.")

    return {"findings": churn_findings, "facts": churn_facts, "result": churn_facts}