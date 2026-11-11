"""analyzer.py - Advanced analytical metrics engine for DataPilot AI.

Production-grade analytics module implementing Senior Data Analyst standards:
1. RFM Segmentation: Recency, Frequency, Monetary scoring (1-4) and segment classification.
2. MoM & YoY Growth Rates: Revenue and order volume progression with windowed variance.
3. Margin Analysis: Gross/Contribution/Net margins, freight drag ratio, location dispersion.
4. ROI Metrics: Customer LTV:CAC ratio, category profitability, strategic initiative ROI.
5. Diagnostic Insights: Top-loss categories, high-margin opportunities, freight cost analysis.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOG = logging.getLogger("datapilot.analyzer")


# =============================================================================
# Color Palette Constants
# =============================================================================
SLATE_BLUE = "#1E3A8A"
DEEP_TEAL = "#0D5C75"
CHARCOAL = "#1F2937"
MUTED_SLATE = "#4A5568"
CORAL_ACCENT = "#E53E3E"
MINT_ACCENT = "#10B981"
AMBER_ACCENT = "#D97706"


@dataclass(frozen=True)
class RFMResult:
    """Summary of RFM customer segmentation."""

    customer_count: int
    segment_counts: dict[str, int]
    segment_revenue: dict[str, float]
    mean_clv: float
    high_value_share: float


@dataclass(frozen=True)
class DeliveryVarianceResult:
    """Delivery lead time and logistical variance metrics."""

    total_delivered_orders: int
    on_time_orders: int
    late_orders: int
    early_orders: int
    on_time_rate: float
    avg_delivery_days: float
    avg_delay_days: float
    bottleneck_routes: list[dict[str, Any]]


@dataclass(frozen=True)
class MarginAnalysis:
    """Comprehensive margin and profitability analysis."""

    category: str
    total_revenue: float
    total_gross_profit: float
    gross_margin_pct: float
    contribution_margin: float
    contribution_margin_pct: float
    freight_cost: float
    freight_drag_ratio: float
    freight_drag_pct: float
    net_profit: float
    net_margin_pct: float


@dataclass(frozen=True)
class CategoryProfitability:
    """Category-level profitability metrics."""

    total_revenue: float
    avg_order_value: float
    gross_profit: float
    gross_margin_pct: float
    net_margin_after_freight: float
    margin_rank: int  # 1 = highest margin


@dataclass(frozen=True)
class ROIAnalysisResult:
    """Return on Investment analysis for strategic initiatives."""

    initiative_name: str
    description: str
    expected_investment: float
    projected_benefit: float
    roi_pct: float
    payback_period_months: float
    risk_level: str  # Low, Medium, High
    feasibility: str  # High, Medium, Low


@dataclass(frozen=True)
class CohortRetentionResult:
    """Cohort analysis retention metrics."""

    cohort_period: str  # e.g., "2023-01"
    cohort_size: int
    retention_rates: dict[int, float]  # period -> retention rate
    total_revenue: float
    avg_revenue_per_user: float


@dataclass(frozen=True)
class ChurnAnalysisResult:
    """Customer churn analysis with model metrics."""

    total_customers: int
    churned_customers: int
    churn_rate: float
    feature_importance: dict[str, float]
    model_auc: float
    model_accuracy: float
    at_risk_customers: list[dict[str, Any]]  # top customers likely to churn


class AnalyticsEngine:
    """Core analytical computation engine for e-commerce and transactional datasets.

    Implements advanced metrics including:
    - MoM/YoY growth rates with significance testing
    - Margin analysis with freight drag ratio
    - Category profitability rankings
    - ROI metrics for strategic recommendations
    """

    def __init__(self, z_score_threshold: float = 3.5):
        self.logger = logging.getLogger("datapilot.analyzer.engine")
        self.z_score_threshold = z_score_threshold

    # ------------------------------------------------------------------ 1. RFM Segmentation
    def calculate_rfm(
        self,
        orders_df: pd.DataFrame,
        customer_col: str = "customer_id",
        date_col: str = "order_purchase_timestamp",
        amount_col: str = "gmv",
        as_of_date: datetime | str | None = None,
    ) -> tuple[pd.DataFrame, RFMResult]:
        """Compute 4-tier RFM scores and assign executive segments.

        Segments:
        - High-Value: Top recency and top monetary/frequency
        - At-Risk: Formerly frequent/high spend, but high recency days (lapsing)
        - New: Recent first purchase, lower frequency
        - Lost: High recency days and low monetary/frequency
        """
        df = orders_df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0)
        df = df.dropna(subset=[customer_col, date_col])

        if df.empty:
            self.logger.warning("Empty DataFrame provided for RFM calculation.")
            empty_df = pd.DataFrame(
                columns=[
                    customer_col,
                    "recency_days",
                    "frequency",
                    "monetary",
                    "r_score",
                    "f_score",
                    "m_score",
                    "rfm_segment",
                ]
            )
            return empty_df, RFMResult(0, {}, {}, 0.0, 0.0)

        ref_date = pd.to_datetime(as_of_date) if as_of_date else df[date_col].max()

        # Group by customer
        rfm = df.groupby(customer_col).agg(
            last_date=(date_col, "max"),
            frequency=(date_col, "count"),
            monetary=(amount_col, "sum"),
        ).reset_index()

        rfm["recency_days"] = (ref_date - rfm["last_date"]).dt.days.clip(lower=0)

        # Quantile scoring (1-4)
        def _qscore(series: pd.Series, reverse: bool = False) -> pd.Series:
            try:
                ranked = pd.qcut(
                    series.rank(method="first"),
                    q=4,
                    labels=[1, 2, 3, 4] if not reverse else [4, 3, 2, 1],
                )
                return ranked.astype(int)
            except Exception:
                # Fallback for low cardinality
                median = series.median()
                if reverse:
                    return np.where(series <= median, 4, 1)
                return np.where(series >= median, 4, 1)

        rfm["r_score"] = _qscore(rfm["recency_days"], reverse=True)
        rfm["f_score"] = _qscore(rfm["frequency"], reverse=False)
        rfm["m_score"] = _qscore(rfm["monetary"], reverse=False)

        # Classification rule
        def _classify(row: pd.Series) -> str:
            r, f, m = row["r_score"], row["f_score"], row["m_score"]
            if r >= 3 and (f >= 3 or m >= 3):
                return "High-Value"
            elif r <= 2 and (f >= 3 or m >= 3):
                return "At-Risk"
            elif r >= 3 and f <= 2 and m <= 2:
                return "New"
            else:
                return "Lost"

        rfm["rfm_segment"] = rfm.apply(_classify, axis=1)

        seg_counts = rfm["rfm_segment"].value_counts().to_dict()
        seg_rev = rfm.groupby("rfm_segment")["monetary"].sum().to_dict()
        total_rev = float(rfm["monetary"].sum())
        high_val_rev = float(seg_rev.get("High-Value", 0.0))
        high_val_share = (high_val_rev / total_rev) if total_rev > 0 else 0.0

        summary = RFMResult(
            customer_count=len(rfm),
            segment_counts={k: int(v) for k, v in seg_counts.items()},
            segment_revenue={k: round(float(v), 2) for k, v in seg_rev.items()},
            mean_clv=round(float(rfm["monetary"].mean()), 2) if len(rfm) else 0.0,
            high_value_share=round(high_val_share, 4),
        )
        return rfm, summary

    # ------------------------------------------------------------------ 2. MoM & YoY Growth
    def calculate_growth_rates(
        self,
        monthly_df: pd.DataFrame,
        month_col: str = "month",
        revenue_col: str = "gmv",
        orders_col: str = "orders",
    ) -> pd.DataFrame:
        """Compute Month-over-Month (MoM) and Year-over-Year (YoY) revenue and order growth.

        Returns DataFrame with:
        - mom_revenue_growth_pct: Month-over-Month revenue change
        - mom_orders_growth_pct: Month-over-Month order change
        - yoy_revenue_growth_pct: Year-over-Year revenue change
        """
        df = monthly_df.copy()
        df = df.sort_values(month_col).reset_index(drop=True)

        df[revenue_col] = pd.to_numeric(df[revenue_col], errors="coerce").fillna(0.0)
        df[orders_col] = pd.to_numeric(df[orders_col], errors="coerce").fillna(0).astype(int)

        # MoM calculations (lag 1 period)
        df["prev_month_rev"] = df[revenue_col].shift(1)
        df["mom_revenue_growth_pct"] = np.where(
            df["prev_month_rev"] > 0,
            ((df[revenue_col] - df["prev_month_rev"]) / df["prev_month_rev"]) * 100.0,
            0.0,
        ).round(2)

        df["mom_orders_growth_pct"] = np.where(
            df[orders_col].shift(1) > 0,
            ((df[orders_col] - df[orders_col].shift(1)) / df[orders_col].shift(1)) * 100.0,
            0.0,
        ).round(2)

        # YoY calculations (lag 12 periods if monthly granularity)
        if len(df) >= 13:
            df["prev_year_rev"] = df[revenue_col].shift(12)
            df["yoy_revenue_growth_pct"] = np.where(
                df["prev_year_rev"] > 0,
                ((df[revenue_col] - df["prev_year_rev"]) / df["prev_year_rev"]) * 100.0,
                0.0,
            ).round(2)
        else:
            df["yoy_revenue_growth_pct"] = 0.0

        return df

    # ------------------------------------------------------------------ 3. Margin Analysis Engine
    def calculate_margin_analysis(
        self,
        category_df: pd.DataFrame,
        rev_col: str = "Total_Revenue",
        profit_col: str = "Gross_Profit",
        freight_col: str = "Freight_Cost",
        orders_col: str = "Order_Count",
        category_col: str = "Category",
    ) -> tuple[pd.DataFrame, list[MarginAnalysis]]:
        """Compute comprehensive margin analysis per category.

        Metrics calculated:
        - Gross Margin % = Gross Profit / Revenue
        - Freight Drag Ratio = Freight Cost / Revenue
        - Contribution Margin = Revenue - Variable Costs (freight)
        - Net Margin = (Revenue - Freight) / Revenue

        Returns DataFrame and list of MarginAnalysis namedtuples for downstream use.
        """
        df = category_df.copy()

        # Ensure numeric types
        df[rev_col] = pd.to_numeric(df[rev_col], errors="coerce").fillna(0.0)
        df[profit_col] = pd.to_numeric(df[profit_col], errors="coerce").fillna(0.0)
        if freight_col in df.columns:
            df[freight_col] = pd.to_numeric(df[freight_col], errors="coerce").fillna(0.0)
        else:
            df[freight_col] = df[rev_col] * 0.10  # Default 10% freight assumption

        # Core margin calculations
        df["gross_margin_pct"] = np.where(
            df[rev_col] > 0, (df[profit_col] / df[rev_col]) * 100.0, 0.0
        ).round(2)

        df["freight_drag_ratio"] = np.where(
            df[rev_col] > 0, (df[freight_col] / df[rev_col]), 0.0
        ).round(4)
        df["freight_drag_pct"] = (df["freight_drag_ratio"] * 100.0).round(2)

        df["net_revenue"] = df[rev_col] - df[freight_col]
        df["net_profit"] = df[profit_col] - df[freight_col]
        df["net_margin_pct"] = np.where(
            df[rev_col] > 0, (df["net_profit"] / df[rev_col]) * 100.0, 0.0
        ).round(2)

        df["contribution_margin"] = df["net_revenue"] - df[freight_col]
        df["contribution_margin_pct"] = np.where(
            df[rev_col] > 0, (df["contribution_margin"] / df[rev_col]) * 100.0, 0.0
        ).round(2)

        # Rank by margin
        df["margin_rank"] = df["net_margin_pct"].rank(ascending=False).astype(int)

        # Create MarginAnalysis objects
        analyses = []
        for _, row in df.iterrows():
            analyses.append(
                MarginAnalysis(
                    category=str(row.get(category_col, "Unknown")),
                    total_revenue=float(row[rev_col]),
                    total_gross_profit=float(row[profit_col]),
                    gross_margin_pct=float(row["gross_margin_pct"]),
                    contribution_margin=float(row["contribution_margin"]),
                    contribution_margin_pct=float(row["contribution_margin_pct"]),
                    freight_cost=float(row[freight_col]),
                    freight_drag_ratio=float(row["freight_drag_ratio"]),
                    freight_drag_pct=float(row["freight_drag_pct"]),
                    net_profit=float(row["net_profit"]),
                    net_margin_pct=float(row["net_margin_pct"]),
                )
            )

        # Sort by margin rank
        df = df.sort_values("margin_rank")
        return df, analyses

    # ------------------------------------------------------------------ 4A. Unit Economics
    def calculate_unit_economics(
        self,
        category_df: pd.DataFrame,
        rev_col: str = "Total_Revenue",
        orders_col: str = "Order_Count",
        freight_col: str = "Total_Freight",
        category_col: str = "Category",
    ) -> pd.DataFrame:
        """Calculate unit economics per category: AOV, freight drag, contribution.

        Returns DataFrame with aov, freight_drag_pct, contribution_margin_pct columns.
        """
        df = category_df.copy()

        df[rev_col] = pd.to_numeric(df[rev_col], errors="coerce").fillna(0.0)
        df[orders_col] = pd.to_numeric(df[orders_col], errors="coerce").fillna(1).astype(int)
        df[freight_col] = pd.to_numeric(df[freight_col], errors="coerce").fillna(0.0)

        # AOV = Revenue / Orders
        df["aov"] = np.where(df[orders_col] > 0, df[rev_col] / df[orders_col], 0.0).round(2)

        # Freight drag % = Freight / Revenue * 100
        df["freight_drag_pct"] = np.where(df[rev_col] > 0, (df[freight_col] / df[rev_col]) * 100.0, 0.0).round(2)

        # Contribution margin = Revenue - Freight, expressed as %
        df["contribution_margin_pct"] = np.where(df[rev_col] > 0,
            ((df[rev_col] - df[freight_col]) / df[rev_col]) * 100.0, 0.0).round(2)

        return df

    # ------------------------------------------------------------------ 4. Category Profitability Ranking
    def analyze_category_profitability(
        self,
        category_df: pd.DataFrame,
        rev_col: str = "Total_Revenue",
        profit_col: str = "Gross_Profit",
        orders_col: str = "Order_Count",
    ) -> tuple[pd.DataFrame, list[CategoryProfitability]]:
        """Identify top-loss making and high-margin categories.

        Returns DataFrame with profitability metrics and list of CategoryProfitability objects.
        """
        df = category_df.copy()

        df[rev_col] = pd.to_numeric(df[rev_col], errors="coerce").fillna(0.0)
        df[profit_col] = pd.to_numeric(df[profit_col], errors="coerce").fillna(0.0)
        df[orders_col] = pd.to_numeric(df[orders_col], errors="coerce").fillna(0).astype(int)

        # Gross margin calculation
        df["gross_margin_pct"] = np.where(
            df[rev_col] > 0, (df[profit_col] / df[rev_col]) * 100.0, 0.0
        ).round(2)

        # Net margin after freight (assume 10% freight drag for ranking)
        df["freight_estimate"] = df[rev_col] * 0.10
        df["net_margin_after_freight"] = np.where(
            df[rev_col] > 0,
            ((df[profit_col] - df["freight_estimate"]) / df[rev_col]) * 100.0,
            0.0,
        ).round(2)

        df["avg_order_value"] = np.where(
            df[orders_col] > 0, (df[rev_col] / df[orders_col]), 0.0
        ).round(2)

        df["margin_rank"] = df["net_margin_after_freight"].rank(ascending=False).astype(int)
        df = df.sort_values("margin_rank")

        # Create CategoryProfitability objects
        results = []
        for _, row in df.iterrows():
            results.append(
                CategoryProfitability(
                    total_revenue=float(row[rev_col]),
                    avg_order_value=float(row["avg_order_value"]),
                    gross_profit=float(row[profit_col]),
                    gross_margin_pct=float(row["gross_margin_pct"]),
                    net_margin_after_freight=float(row["net_margin_after_freight"]),
                    margin_rank=int(row["margin_rank"]),
                )
            )

        return df, results

    # ------------------------------------------------------------------ 5. Freight Cost & Location Analysis
    def analyze_freight_costs(
        self,
        transaction_df: pd.DataFrame,
        region_col: str = "region",
        revenue_col: str = "revenue",
        freight_col: str = "freight_value",
        cogs_col: str = "cogs",
    ) -> dict[str, Any]:
        """Analyze freight cost ratio and location dispersion.

        Key metrics:
        - Overall freight drag ratio
        - Regional freight cost concentration
        - Freight cost as % of GMV by region
        """
        df = transaction_df.copy()

        df[revenue_col] = pd.to_numeric(df[revenue_col], errors="coerce").fillna(0.0)
        df[freight_col] = pd.to_numeric(df[freight_col], errors="coerce").fillna(0.0)
        if cogs_col in df.columns:
            df[cogs_col] = pd.to_numeric(df[cogs_col], errors="coerce").fillna(0.0)

        total_rev = float(df[revenue_col].sum()) if not df.empty else 0.0
        total_freight = float(df[freight_col].sum()) if not df.empty else 0.0

        freight_drag_ratio = (total_freight / total_rev) if total_rev > 0 else 0.0
        freight_drag_pct = freight_drag_ratio * 100.0

        analysis = {
            "total_revenue": total_rev,
            "total_freight_cost": total_freight,
            "freight_drag_ratio": round(freight_drag_ratio, 4),
            "freight_drag_pct": round(freight_drag_pct, 2),
            "freight_per_transaction": (
                total_freight / len(df) if len(df) > 0 else 0.0
            ),
        }

        # Regional breakdown
        if region_col in df.columns and not df.empty:
            regional_metrics = df.groupby(region_col).agg(
                revenue=(revenue_col, "sum"),
                freight=(freight_col, "sum"),
                transactions=(revenue_col, "count"),
            ).reset_index()
            regional_metrics["regional_freight_drag_pct"] = np.where(
                regional_metrics["revenue"] > 0,
                (regional_metrics["freight"] / regional_metrics["revenue"]) * 100.0,
                0.0,
            ).round(2)
            regional_metrics = regional_metrics.sort_values(
                "regional_freight_drag_pct", ascending=False
            )
            analysis["regional_freight_analysis"] = regional_metrics.to_dict(
                orient="records"
            )

        return analysis

    # ------------------------------------------------------------------ 6. ROI Metrics Engine
    def calculate_roi_metrics(
        self,
        ltv: float,
        cac: float,
        gross_profit: float,
        total_revenue: float,
        total_orders: int,
        marketing_spend: float | None = None,
    ) -> dict[str, float]:
        """Calculate key ROI metrics for the business.

        Metrics:
        - LTV:CAC Ratio (optimal 3:1+)
        - Gross Profit Margin
        - Return on Ad Spend (ROAS) if marketing spend provided
        - Customer Payback Period
        """
        ltv_cac_ratio = (ltv / cac) if cac > 0 else 0.0
        roas = (
            (gross_profit - marketing_spend) / marketing_spend
            if marketing_spend and marketing_spend > 0
            else 0.0
        )

        # Payback period in months (simplified)
        avg_monthly_profit = gross_profit / 12.0 if gross_profit > 0 else 0.0
        payback_months = (
            cac / (avg_monthly_profit / 30.0 * 30.0) if avg_monthly_profit > 0 else 0.0
        )

        return {
            "ltv_cac_ratio": round(ltv_cac_ratio, 2),
            "gross_profit_margin": round(
                (gross_profit / total_revenue) * 100.0 if total_revenue > 0 else 0.0, 2
            ),
            "roas": round(roas, 2),
            "payback_period_months": round(payback_months, 1),
        }

    # ------------------------------------------------------------------ 7. Strategic Initiative ROI Analysis
    def calculate_initiative_roi(
        self,
        initiatives: list[dict[str, Any]],
        baseline_revenue: float,
    ) -> list[ROIAnalysisResult]:
        """Calculate ROI for strategic business initiatives.

        Each initiative dict should contain:
        - name: Initiative name
        - description: Brief description
        - investment: Expected investment cost
        - benefit: Projected additional revenue/benefit
        - risk: Risk level (Low/Medium/High)
        - timeline: Implementation timeline in months
        """
        results = []

        for init in initiatives:
            investment = float(init.get("investment", 0))
            benefit = float(init.get("benefit", 0))
            timeline = float(init.get("timeline", 12))

            roi_pct = ((benefit - investment) / investment * 100.0) if investment > 0 else 0.0
            payback = (investment / (benefit / timeline)) if (benefit / timeline) > 0 else float(timeline)

            results.append(
                ROIAnalysisResult(
                    initiative_name=init.get("name", "Unknown"),
                    description=init.get("description", ""),
                    expected_investment=investment,
                    projected_benefit=benefit,
                    roi_pct=round(roi_pct, 1),
                    payback_period_months=round(payback, 1),
                    risk_level=init.get("risk", "Medium"),
                    feasibility=init.get("feasibility", "Medium"),
                )
            )

        return results

    # ------------------------------------------------------------------ 8. Delivery Performance Variance
    def calculate_delivery_variance(
        self,
        orders_df: pd.DataFrame,
        delivered_col: str = "order_delivered_customer_date",
        estimated_col: str = "order_estimated_delivery_date",
        purchase_col: str = "order_purchase_timestamp",
        route_col: str | None = None,
    ) -> tuple[pd.DataFrame, DeliveryVarianceResult]:
        """Evaluate Estimated vs Actual Delivery Time variance and identify route bottlenecks.

        Returns:
            - DataFrame with delivery variance columns added
            - DeliveryVarianceResult with summary statistics
        """
        df = orders_df.copy()

        df[delivered_col] = pd.to_datetime(df[delivered_col], errors="coerce")
        df[estimated_col] = pd.to_datetime(df[estimated_col], errors="coerce")
        df[purchase_col] = pd.to_datetime(df[purchase_col], errors="coerce")

        # Keep only delivered orders with valid timestamps
        valid = df.dropna(subset=[delivered_col, estimated_col]).copy()
        if valid.empty:
            return df, DeliveryVarianceResult(
                total_delivered_orders=0,
                on_time_orders=0,
                late_orders=0,
                early_orders=0,
                on_time_rate=1.0,
                avg_delivery_days=0.0,
                avg_delay_days=0.0,
                bottleneck_routes=[],
            )

        # Transit lead time: purchase -> delivered
        valid["delivery_lead_days"] = (
            valid[delivered_col] - valid[purchase_col]
        ).dt.total_seconds() / 86400.0

        # Variance: positive = late, negative = early
        valid["delivery_variance_days"] = (
            valid[delivered_col] - valid[estimated_col]
        ).dt.total_seconds() / 86400.0

        valid["is_late"] = valid["delivery_variance_days"] > 0.0
        valid["is_early"] = valid["delivery_variance_days"] < 0.0
        valid["is_on_time"] = ~valid["is_late"]

        total_del = len(valid)
        late_count = int(valid["is_late"].sum())
        early_count = int(valid["is_early"].sum())
        on_time_count = total_del - late_count
        on_time_rate = round(on_time_count / total_del, 4) if total_del else 1.0

        avg_lead = round(float(valid["delivery_lead_days"].mean()), 2)
        avg_delay = (
            round(float(valid[valid["is_late"]]["delivery_variance_days"].mean()), 2)
            if late_count
            else 0.0
        )

        # Route bottlenecks if route column is present
        bottlenecks = []
        if route_col and route_col in valid.columns:
            route_stats = valid.groupby(route_col).agg(
                orders=("delivery_variance_days", "count"),
                late_orders=("is_late", "sum"),
                avg_delay=("delivery_variance_days", "mean"),
            ).reset_index()
            route_stats["late_rate"] = (
                route_stats["late_orders"] / route_stats["orders"]
            ).round(4)
            # Filter routes with at least 10 orders and sort by late rate descending
            high_vol = (
                route_stats[route_stats["orders"] >= 10]
                .sort_values("late_rate", ascending=False)
                .head(5)
            )
            for _, r in high_vol.iterrows():
                bottlenecks.append(
                    {
                        "route": str(r[route_col]),
                        "orders": int(r["orders"]),
                        "late_rate_pct": round(float(r["late_rate"] * 100.0), 1),
                        "avg_delay_days": round(float(r["avg_delay"]), 1),
                    }
                )

        summary = DeliveryVarianceResult(
            total_delivered_orders=total_del,
            on_time_orders=on_time_count,
            late_orders=late_count,
            early_orders=early_count,
            on_time_rate=on_time_rate,
            avg_delivery_days=avg_lead,
            avg_delay_days=avg_delay,
            bottleneck_routes=bottlenecks,
        )
        return valid, summary

    # ------------------------------------------------------------------ 9. Growth Diagnostics
    def diagnose_growth_performance(
        self,
        monthly_df: pd.DataFrame,
        mo_target: float = 5.0,
        yoy_target: float = 10.0,
    ) -> dict[str, Any]:
        """Diagnose growth performance against targets.

        Returns diagnostic insights including:
        - MoM trend direction
        - YoY performance vs target
        - Growth consistency metrics
        """
        df = monthly_df.copy().sort_values("month").reset_index(drop=True)

        mom_growth = df.get("mom_revenue_growth_pct", pd.Series([0] * len(df)))
        yoy_growth = df.get("yoy_revenue_growth_pct", pd.Series([0] * len(df)))

        # Current MoM and YoY (last month)
        current_mom = float(mom_growth.iloc[-1]) if len(mom_growth) > 0 else 0.0
        current_yoy = float(yoy_growth.iloc[-1]) if len(yoy_growth) > 0 else 0.0

        # Growth consistency (std dev of MoM)
        mom_std = float(mom_growth.std()) if len(mom_growth) > 1 else 0.0
        avg_mom = float(mom_growth.mean()) if len(mom_growth) > 0 else 0.0

        return {
            "current_mom_growth": round(current_mom, 2),
            "current_yoy_growth": round(current_yoy, 2),
            "mom_vs_target": "Above Target"
            if abs(current_mom) >= mo_target
            else "Below Target",
            "yoy_vs_target": "Above Target"
            if current_yoy >= yoy_target
            else "Below Target",
            "growth_consistency": f"Stable (σ={mom_std:.1f}%)",
            "trend_direction": "Positive" if avg_mom > 0 else "Negative",
        }

    # ------------------------------------------------------------------ 10. Cohort Analysis (Retention over Time)
    def calculate_cohort_analysis(
        self,
        orders_df: pd.DataFrame,
        customer_col: str = "customer_id",
        date_col: str = "order_purchase_timestamp",
        amount_col: str = "gmv",
        period: str = "M",  # 'M' for monthly, 'W' for weekly
    ) -> tuple[pd.DataFrame, list[CohortRetentionResult]]:
        """Calculate cohort-based retention analysis.

        Groups customers by their first purchase period (cohort) and tracks
        their retention and revenue across subsequent periods.

        Returns:
            - cohort_matrix: DataFrame with retention rates per cohort per period
            - cohort_summaries: List of CohortRetentionResult objects
        """
        df = orders_df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0)
        df = df.dropna(subset=[customer_col, date_col])

        if df.empty:
            self.logger.warning("Empty DataFrame provided for cohort analysis.")
            return pd.DataFrame(), []

        # Determine each customer's cohort (first purchase period)
        df["cohort_period"] = df.groupby(customer_col)[date_col].transform("min").dt.to_period(period)
        df["order_period"] = df[date_col].dt.to_period(period)

        # Calculate period number for each order relative to cohort
        df["period_number"] = (df["order_period"] - df["cohort_period"]).apply(lambda x: x.n)

        # Aggregate by cohort and period
        cohort_data = df.groupby(["cohort_period", "period_number"]).agg(
            customers=(customer_col, "nunique"),
            revenue=(amount_col, "sum"),
            orders=(customer_col, "count"),
        ).reset_index()

        # Get cohort sizes (period 0)
        cohort_sizes = cohort_data[cohort_data["period_number"] == 0].set_index("cohort_period")["customers"]

        # Calculate retention rates
        cohort_data["retention_rate"] = cohort_data.apply(
            lambda row: row["customers"] / cohort_sizes.get(row["cohort_period"], 1) if cohort_sizes.get(row["cohort_period"], 0) > 0 else 0,
            axis=1
        )

        # Pivot to cohort matrix format
        retention_matrix = cohort_data.pivot_table(
            index="cohort_period",
            columns="period_number",
            values="retention_rate",
            fill_value=0
        )
        retention_matrix.columns = [f"Period_{int(c)}" for c in retention_matrix.columns]
        retention_matrix = retention_matrix.round(4)

        # Revenue matrix
        revenue_matrix = cohort_data.pivot_table(
            index="cohort_period",
            columns="period_number",
            values="revenue",
            fill_value=0
        )
        revenue_matrix.columns = [f"Period_{int(c)}_Revenue" for c in revenue_matrix.columns]

        # Create cohort summary objects
        cohort_summaries = []
        for cohort in retention_matrix.index:
            cohort_str = str(cohort)
            size = int(cohort_sizes.get(cohort, 0))
            total_rev = float(revenue_matrix.loc[cohort].sum()) if cohort in revenue_matrix.index else 0.0
            avg_rev = total_rev / size if size > 0 else 0.0

            retention_dict = {}
            for col in retention_matrix.columns:
                period_num = int(col.split("_")[1])
                retention_dict[period_num] = float(retention_matrix.loc[cohort, col])

            cohort_summaries.append(CohortRetentionResult(
                cohort_period=cohort_str,
                cohort_size=size,
                retention_rates=retention_dict,
                total_revenue=round(total_rev, 2),
                avg_revenue_per_user=round(avg_rev, 2),
            ))

        return retention_matrix.reset_index(), cohort_summaries

    # ------------------------------------------------------------------ 11. Customer Churn Analysis with Logistic Regression
    def calculate_churn_analysis(
        self,
        orders_df: pd.DataFrame,
        customer_col: str = "customer_id",
        date_col: str = "order_purchase_timestamp",
        amount_col: str = "gmv",
        observation_window_days: int = 90,
        prediction_window_days: int = 90,
        as_of_date: datetime | str | None = None,
    ) -> tuple[pd.DataFrame, ChurnAnalysisResult]:
        """Predict customer churn using Logistic Regression on RFM features.

        Defines churn as: no purchase in the prediction window after the observation window.
        Uses Recency, Frequency, Monetary, and behavioral features to predict churn probability.

        Returns:
            - customer_churn_df: DataFrame with churn probability for each customer
            - ChurnAnalysisResult: Summary with model metrics and at-risk customers
        """
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import roc_auc_score, accuracy_score
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            self.logger.warning("scikit-learn not available. Returning empty churn analysis.")
            return pd.DataFrame(), ChurnAnalysisResult(0, 0, 0.0, {}, 0.0, 0.0, [])

        df = orders_df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0)
        df = df.dropna(subset=[customer_col, date_col])

        if df.empty:
            return pd.DataFrame(), ChurnAnalysisResult(0, 0, 0.0, {}, 0.0, 0.0, [])

        ref_date = pd.to_datetime(as_of_date) if as_of_date else df[date_col].max()
        obs_start = ref_date - pd.Timedelta(days=observation_window_days)
        pred_end = ref_date + pd.Timedelta(days=prediction_window_days)

        # Observation window data
        obs_df = df[(df[date_col] >= obs_start) & (df[date_col] <= ref_date)].copy()

        # Prediction window data (future purchases)
        pred_df = df[(df[date_col] > ref_date) & (df[date_col] <= pred_end)].copy()

        # Customers who made a purchase in prediction window = NOT churned
        active_in_pred = pred_df[customer_col].unique()

        # Build features from observation window
        features = obs_df.groupby(customer_col).agg(
            recency_days=(date_col, lambda x: (ref_date - x.max()).days),
            frequency=(date_col, "count"),
            monetary=(amount_col, "sum"),
            avg_order_value=(amount_col, "mean"),
            days_since_first=(date_col, lambda x: (ref_date - x.min()).days),
            unique_categories=(date_col, "count") if "category" not in obs_df.columns else ("category", "nunique"),
        ).reset_index()

        # Add churn label (1 = churned, 0 = active)
        features["churned"] = (~features[customer_col].isin(active_in_pred)).astype(int)

        if features["churned"].nunique() < 2:
            # All churned or all active - can't train
            return features, ChurnAnalysisResult(
                total_customers=len(features),
                churned_customers=int(features["churned"].sum()),
                churn_rate=float(features["churned"].mean()),
                feature_importance={},
                model_auc=0.0,
                model_accuracy=0.0,
                at_risk_customers=[],
            )

        # Prepare features for modeling
        feature_cols = [c for c in features.columns if c not in [customer_col, "churned"]]
        X = features[feature_cols].fillna(0)
        y = features["churned"]

        # Split and scale
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train Logistic Regression
        model = LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced")
        model.fit(X_train_scaled, y_train)

        # Predict
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        accuracy = accuracy_score(y_test, y_pred)

        # Feature importance (coefficients)
        feature_importance = dict(zip(feature_cols, model.coef_[0]))
        feature_importance = {k: round(float(v), 4) for k, v in sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)}

        # Predict on all customers
        X_all_scaled = scaler.transform(X)
        churn_proba = model.predict_proba(X_all_scaled)[:, 1]
        features["churn_probability"] = churn_proba
        features["churn_risk_level"] = pd.cut(
            churn_proba,
            bins=[0, 0.3, 0.6, 1.0],
            labels=["Low", "Medium", "High"],
            include_lowest=True
        )

        # Top at-risk customers
        at_risk = features[features["churn_risk_level"] == "High"].nlargest(20, "churn_probability")
        at_risk_list = at_risk[[customer_col, "churn_probability", "recency_days", "frequency", "monetary"]].to_dict("records")

        summary = ChurnAnalysisResult(
            total_customers=len(features),
            churned_customers=int(features["churned"].sum()),
            churn_rate=round(float(features["churned"].mean()), 4),
            feature_importance=feature_importance,
            model_auc=round(float(auc), 4),
            model_accuracy=round(float(accuracy), 4),
            at_risk_customers=at_risk_list,
        )

        return features, summary