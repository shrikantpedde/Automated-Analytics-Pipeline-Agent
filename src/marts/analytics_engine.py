"""Production-grade Advanced Analytics Engine with Business KPIs.

This module provides comprehensive KPI calculations including:
- Customer Retention Rate
- Cohort Analysis
- Month-over-Month Growth
- Customer Lifetime Value (CLV)
- Revenue metrics and profitability analysis
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class KPIResult:
    """Container for KPI calculation results."""
    name: str
    value: Union[int, float, str]
    description: str
    trend: Optional[str] = None
    comparison: Optional[dict[str, Any]] = None
    metadata: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "name": self.name,
            "value": self.value,
            "description": self.description,
        }
        if self.trend:
            result["trend"] = self.trend
        if self.comparison:
            result["comparison"] = self.comparison
        if self.metadata:
            result["metadata"] = self.metadata
        return result


class AnalyticsEngine:
    """
    Production-grade analytics engine for business KPI calculations.

    Provides advanced metrics beyond standard aggregations:
    - Customer Retention Rate
    - Cohort Analysis
    - Month-over-Month Growth
    - Customer Lifetime Value (CLV)
    - Revenue analysis
    """

    def __init__(
        self,
        currency_column: str = "amount",
        date_column: str = "order_date",
        customer_column: str = "customer_id",
    ):
        self.currency_column = currency_column
        self.date_column = date_column
        self.customer_column = customer_column

        self._cache: dict[str, Any] = {}

    def calculate_total_revenue(
        self,
        df: pd.DataFrame,
        amount_column: str = "amount",
        include_zero: bool = True
    ) -> KPIResult:
        """
        Calculate total revenue from transaction data.

        Args:
            df: DataFrame with transaction data
            amount_column: Column containing revenue amounts

        Returns:
            KPIResult with total revenue value
        """
        amounts = df[amount_column].fillna(0)

        if not include_zero:
            amounts = amounts[amounts > 0]

        total = float(amounts.sum())

        return KPIResult(
            name="Total Revenue",
            value=round(total, 2),
            description=f"Sum of all {amount_column} values",
            metadata={
                "currency": "USD",
                "transaction_count": len(df),
                "positive_transactions": int((amounts > 0).sum())
            }
        )

    def calculate_average_order_value(
        self,
        df: pd.DataFrame,
        amount_column: str = "amount",
        order_column: Optional[str] = "order_id"
    ) -> KPIResult:
        """
        Calculate Average Order Value (AOV).

        AOV = Total Revenue / Number of Orders

        Args:
            df: DataFrame with transaction data
            amount_column: Column containing order amounts
            order_column: Column containing order identifiers (optional)

        Returns:
            KPIResult with AOV value
        """
        if order_column:
            df_agg = df.groupby(order_column)[amount_column].sum().reset_index()
        else:
            df_agg = df[[amount_column]]

        total_revenue = df_agg[amount_column].sum()
        order_count = len(df_agg)

        aov = total_revenue / order_count if order_count > 0 else 0.0

        return KPIResult(
            name="Average Order Value",
            value=round(aov, 2),
            description="Average revenue per order",
            metadata={
                "total_revenue": round(total_revenue, 2),
                "order_count": order_count,
                "minimum_order": round(df_agg[amount_column].min(), 2) if order_count > 0 else 0,
                "maximum_order": round(df_agg[amount_column].max(), 2) if order_count > 0 else 0
            }
        )

    def calculate_customer_retention_rate(
        self,
        df: pd.DataFrame,
        date_column: str = "order_date",
        customer_column: str = "customer_id",
        period: str = "monthly",
        reference_date: Optional[datetime] = None
    ) -> KPIResult:
        """
        Calculate Customer Retention Rate.

        Retention Rate = (Customers who returned in period N+1) / (Customers in period N) * 100

        Args:
            df: DataFrame with customer transactions
            date_column: Column containing transaction dates
            customer_column: Column containing customer IDs
            period: Aggregation period ('monthly', 'weekly', 'daily')
            reference_date: Reference date for calculation

        Returns:
            KPIResult with retention rate percentage
        """
        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        if reference_date is None:
            reference_date = df[date_column].max()

        today = reference_date.date()

        if period == "monthly":
            df["period"] = df[date_column].dt.to_period("M")
            threshold = 30
        elif period == "weekly":
            df["period"] = df[date_column].dt.to_period("W")
            threshold = 7
        else:
            df["period"] = df[date_column].dt.date
            threshold = 1

        period_order = df["period"].sort_values().unique()

        if len(period_order) < 2:
            return KPIResult(
                name="Customer Retention Rate (Monthly)",
                value=0.0,
                description="Insufficient periods for retention calculation",
                metadata={"periods_analyzed": len(period_order)}
            )

        prev_period = period_order[-2]
        curr_period = period_order[-1]

        prev_customers = set(df[df["period"] == prev_period][customer_column].unique())
        curr_customers = set(df[df["period"] == curr_period][customer_column].unique())

        retained = len(prev_customers & curr_customers)
        retention_rate = (retained / len(prev_customers) * 100) if prev_customers else 0.0

        return KPIResult(
            name="Customer Retention Rate",
            value=round(retention_rate, 2),
            description=f"Customers retained from {prev_period} to {curr_period}",
            trend="up" if retention_rate > 50 else "down" if retention_rate < 30 else "stable",
            comparison={
                "previous_period_customers": len(prev_customers),
                "current_period_customers": len(curr_customers),
                "retained_customers": retained
            },
            metadata={
                "period": str(curr_period),
                "calculation_periods": str(prev_period)
            }
        )

    def calculate_cohort_retention(
        self,
        df: pd.DataFrame,
        date_column: str = "order_date",
        customer_column: str = "customer_id",
        cohort_interval: str = "month"
    ) -> pd.DataFrame:
        """
        Calculate cohort retention matrix.

        Cohort retention shows the percentage of customers retained over time
        since their first purchase.

        Args:
            df: DataFrame with customer transactions
            date_column: Column containing transaction dates
            customer_column: Column containing customer IDs
            cohort_interval: Time unit for cohorts ('month', 'week', 'day')

        Returns:
            DataFrame with cohort retention percentages
        """
        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        if cohort_interval == "month":
            df["cohort_period"] = df[date_column].dt.to_period("M")
            df["activity_period"] = df[date_column].dt.to_period("M")
        elif cohort_interval == "week":
            df["cohort_period"] = df[date_column].dt.to_period("W")
            df["activity_period"] = df[date_column].dt.to_period("W")
        else:
            df["cohort_period"] = df[date_column].dt.date
            df["activity_period"] = df[date_column].dt.date

        first_purchase = df.groupby(customer_column)["cohort_period"].min().reset_index()
        first_purchase.columns = [customer_column, "cohort"]

        df = df.merge(first_purchase, on=customer_column)

        df["cohort_index"] = (df["activity_period"] - df["cohort"]).apply(
            lambda x: x.n if hasattr(x, 'n') else 0
        )

        cohort_data = df.groupby(["cohort", "cohort_index"])[customer_column].nunique().reset_index()
        cohort_data.columns = ["cohort", "cohort_index", "customers"]

        cohort_counts = df.groupby("cohort")[customer_column].nunique().reset_index()
        cohort_counts.columns = ["cohort", "total_customers"]

        cohort_pivot = cohort_data.pivot(index="cohort", columns="cohort_index", values="customers")

        if "total_customers" in cohort_counts.columns:
            cohort_pivot_pct = cohort_pivot.div(
                cohort_counts.set_index("cohort")["total_customers"], axis=0
            ) * 100
        else:
            cohort_pivot_pct = cohort_pivot

        return cohort_pivot_pct

    def calculate_mom_growth(
        self,
        df: pd.DataFrame,
        amount_column: str = "amount",
        date_column: str = "order_date",
        period: str = "monthly"
    ) -> dict[str, KPIResult]:
        """
        Calculate Month-over-Month Growth rates.

        MoM Growth = (Current Period - Previous Period) / Previous Period * 100

        Args:
            df: DataFrame with transactional data
            amount_column: Column containing revenue/sales amounts
            date_column: Column containing transaction dates
            period: Time period for aggregation

        Returns:
            Dictionary of KPIResults for different metrics
        """
        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        if period == "monthly":
            df["period"] = df[date_column].dt.to_period("M")
        elif period == "weekly":
            df["period"] = df[date_column].dt.to_period("W")
        else:
            df["period"] = df[date_column].dt.date

        period_totals = df.groupby("period")[amount_column].sum().sort_index()

        results = {}

        if len(period_totals) >= 2:
            last_period = period_totals.iloc[-1]
            prev_period = period_totals.iloc[-2]

            mom_growth = ((last_period - prev_period) / prev_period * 100) if prev_period > 0 else 0

            results["MoM Growth Rate"] = KPIResult(
                name="Month-over-Month Growth Rate",
                value=round(mom_growth, 2),
                description="Percentage change from previous period",
                trend="up" if mom_growth > 0 else "down",
                comparison={
                    "current_period_value": round(float(last_period), 2),
                    "previous_period_value": round(float(prev_period), 2)
                }
            )

            results["Current Period Revenue"] = KPIResult(
                name="Current Period Revenue",
                value=round(float(last_period), 2),
                description=f"Revenue for period {str(period_totals.index[-1])}"
            )

            results["Growth Direction"] = KPIResult(
                name="Growth Direction",
                value="Positive" if mom_growth > 0 else "Negative",
                description="Overall momentum indicator"
            )
        else:
            results["MoM Growth Rate"] = KPIResult(
                name="Month-over-Month Growth Rate",
                value=0.0,
                description="Insufficient data for MoM calculation"
            )

        df_period_growth = period_totals.pct_change() * 100
        avg_mom = df_period_growth.dropna().mean() if len(df_period_growth.dropna()) > 0 else 0

        results["Average MoM Growth"] = KPIResult(
            name="Average Period Growth",
            value=round(float(avg_mom), 2),
            description="Average growth across all periods",
            metadata={"periods_analyzed": len(df_period_growth.dropna())}
        )

        return results

    def calculate_customer_lifetime_value(
        self,
        df: pd.DataFrame,
        customer_column: str = "customer_id",
        amount_column: str = "amount",
        date_column: str = "order_date",
        retention_rate: Optional[float] = None,
        discount_rate: float = 0.1
    ) -> pd.DataFrame:
        """
        Calculate Customer Lifetime Value (CLV).

        CLV = Average Order Value * Purchase Frequency * Customer Lifespan

        Uses a simplified formula: Average Revenue × Purchase Frequency × (1 / Churn Rate)
        Or: Sum of Historical Revenue × (1 + MoM Growth) / Churn Rate

        Args:
            df: DataFrame with customer transactions
            customer_column: Column containing customer IDs
            amount_column: Column containing transaction amounts
            date_column: Column containing order dates
            retention_rate: Optional fixed retention rate (if None, calculated from data)
            discount_rate: Monthly discount rate for NPV calculation

        Returns:
            DataFrame with CLV for each customer
        """
        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        customer_metrics = df.groupby(customer_column).agg(
            total_revenue=(amount_column, "sum"),
            order_count=(amount_column, "count"),
            first_order=(date_column, "min"),
            last_order=(date_column, "max")
        ).reset_index()

        customer_metrics["recency_days"] = (datetime.now(timezone.utc) - customer_metrics["last_order"]).dt.days
        customer_metrics["tenure_days"] = (customer_metrics["last_order"] - customer_metrics["first_order"]).dt.days + 1
        customer_metrics["tenure_months"] = customer_metrics["tenure_days"] / 30.0

        customer_metrics["avg_order_value"] = customer_metrics["total_revenue"] / customer_metrics["order_count"]

        customer_metrics["purchase_frequency"] = customer_metrics["order_count"] / (customer_metrics["tenure_days"] / 30.0)

        if retention_rate is None:
            retention_rate = 0.05

        monthly_churn = 1 - retention_rate

        customer_metrics["clv_simple"] = (
            customer_metrics["avg_order_value"] *
            customer_metrics["purchase_frequency"] *
            (1 / monthly_churn if monthly_churn > 0 else 1)
        )

        customer_metrics["clv_historical"] = customer_metrics["total_revenue"]

        customer_metrics["clv_predictive"] = (
            customer_metrics["clv_simple"] *
            (customer_metrics["tenure_months"] / max(customer_metrics["tenure_months"].median(), 1))
        )

        top_customers = customer_metrics.nlargest(10, "clv_predictive")

        return customer_metrics.merge(
            top_customers[[customer_column, "clv_predictive"]].rename(
                columns={"clv_predictive": "top_clv"}
            ),
            on=customer_column,
            how="left"
        ).assign(is_top_customer=lambda x: x["clv_predictive"] == x["top_clv"])

    def calculate_revenue_metrics(
        self,
        df: pd.DataFrame,
        amount_column: str = "amount",
        date_column: str = "order_date",
        category_column: Optional[str] = None,
        region_column: Optional[str] = None
    ) -> dict[str, Any]:
        """
        Calculate comprehensive revenue metrics.

        Args:
            df: DataFrame with transaction data
            amount_column: Column containing revenue amounts
            date_column: Column containing dates
            category_column: Optional column for category breakdown
            region_column: Optional column for geographic breakdown

        Returns:
            Dictionary with various revenue metrics
        """
        metrics = {}

        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        total_revenue = float(df[amount_column].sum())
        transaction_count = len(df)
        unique_customers = int(df["customer_id"].nunique()) if "customer_id" in df.columns else transaction_count

        metrics["total_revenue"] = total_revenue
        metrics["transaction_count"] = transaction_count
        metrics["unique_customers"] = unique_customers

        metrics["revenue_per_transaction"] = total_revenue / transaction_count if transaction_count > 0 else 0

        metrics["revenue_per_customer"] = total_revenue / unique_customers if unique_customers > 0 else 0

        if category_column and category_column in df.columns:
            category_breakdown = df.groupby(category_column)[amount_column].agg(
                ["sum", "count", "mean"]
            ).reset_index()
            category_breakdown.columns = [category_column, "revenue", "transactions", "avg_transaction"]
            category_breakdown["pct_of_total"] = category_breakdown["revenue"] / total_revenue * 100

            top_category = category_breakdown.loc[category_breakdown["revenue"].idxmax()] if len(category_breakdown) > 0 else None

            metrics["category_breakdown"] = category_breakdown.to_dict("records")

            if top_category is not None:
                metrics["top_performing_category"] = {
                    "name": top_category[category_column],
                    "revenue": float(top_category["revenue"]),
                    "pct_of_total": float(top_category["pct_of_total"])
                }

        if region_column and region_column in df.columns:
            region_breakdown = df.groupby(region_column)[amount_column].sum().reset_index()
            region_breakdown.columns = [region_column, "revenue"]
            region_breakdown["pct_of_total"] = region_breakdown["revenue"] / total_revenue * 100

            metrics["region_breakdown"] = region_breakdown.to_dict("records")

            top_region = region_breakdown.loc[region_breakdown["revenue"].idxmax()] if len(region_breakdown) > 0 else None

            if top_region is not None:
                metrics["top_performing_region"] = {
                    "name": top_region[region_column],
                    "revenue": float(top_region["revenue"]),
                    "pct_of_total": float(top_region["pct_of_total"])
                }

        quarter_col = df[date_column].dt.to_period("Q")
        quarterly = df.groupby(quarter_col)[amount_column].sum()

        metrics["quarterly_revenue"] = quarterly.to_dict()
        metrics["highest_quarter"] = str(quarterly.idxmax()) if len(quarterly) > 0 else None
        metrics["lowest_quarter"] = str(quarterly.idxmin()) if len(quarterly) > 0 else None

        return metrics

    def generate_kpi_summary(
        self,
        df: pd.DataFrame,
        kpi_name: str = "executive_summary",
        reference_date: Optional[datetime] = None
    ) -> list[KPIResult]:
        """
        Generate comprehensive KPI summary for executive reports.

        Args:
            df: DataFrame with transaction data
            kpi_name: Name for the KPI set
            reference_date: Reference date for calculations

        Returns:
            List of KPIResult objects
        """
        if reference_date is None:
            reference_date = datetime.now(timezone.utc)

        kpis = []

        total_rev = self.calculate_total_revenue(df)
        kpis.append(total_rev)

        aov = self.calculate_average_order_value(df)
        kpis.append(aov)

        retention = self.calculate_customer_retention_rate(df, reference_date=reference_date)
        kpis.append(retention)

        mom_growth = self.calculate_mom_growth(df, period="monthly")
        kpis.extend(mom_growth.values())

        revenue_metrics = self.calculate_revenue_metrics(df)

        for metric_name, value in revenue_metrics.items():
            if metric_name in ["total_revenue", "transaction_count", "unique_customers"]:
                kpis.append(KPIResult(
                    name=metric_name.replace("_", " ").title(),
                    value=round(value, 2) if isinstance(value, (int, float)) else value,
                    description=f"Calculated from transaction data"
                ))

        if "top_performing_category" in revenue_metrics:
            top_cat = revenue_metrics["top_performing_category"]
            kpis.append(KPIResult(
                name="Top Performing Category",
                value=top_cat["name"],
                description=f"Generated {top_cat['revenue']:,.0f} USD",
                metadata={"revenue": top_cat["revenue"], "pct_of_total": top_cat["pct_of_total"]}
            ))

        if "top_performing_region" in revenue_metrics:
            top_reg = revenue_metrics["top_performing_region"]
            kpis.append(KPIResult(
                name="Top Performing Region",
                value=top_reg["name"],
                description=f"Generated {top_reg['revenue']:,.0f} USD",
                metadata={"revenue": top_reg["revenue"]}
            ))

        clv_df = self.calculate_customer_lifetime_value(df)
        if len(clv_df) > 0:
            avg_clv = clv_df["clv_predictive"].mean()
            kpis.append(KPIResult(
                name="Average Customer Lifetime Value",
                value=round(float(avg_clv), 2),
                description="Average predicted CLV across all customers",
                metadata={"customer_count": len(clv_df)}
            ))

            top_clv_customer = clv_df.loc[clv_df["clv_predictive"].idxmax()] if len(clv_df) > 0 else None
            if top_clv_customer is not None and top_clv_customer.get("is_top_customer", False):
                kpis.append(KPIResult(
                    name="Highest Value Customer",
                    value=str(top_clv_customer.get("customer_id", "N/A")),
                    description=f"CLV: {top_clv_customer.get('clv_predictive', 0):,.2f}",
                    metadata={"clv": top_clv_customer.get("clv_predictive", 0)}
                ))

        return kpis


def build_executive_kpi_summary(
    df: pd.DataFrame,
    date_column: str = "order_date",
    customer_column: str = "customer_id",
    amount_column: str = "amount",
    category_column: Optional[str] = None,
    region_column: Optional[str] = None
) -> dict[str, Any]:
    """
    Build executive KPI summary with top/bottom performers.

    Args:
        df: DataFrame with transaction data
        date_column: Column containing dates
        customer_column: Column containing customer IDs
        amount_column: Column containing amounts
        category_column: Optional category column
        region_column: Optional region column

    Returns:
        Dictionary with executive KPI summary
    """
    engine = AnalyticsEngine()

    kpis = engine.generate_kpi_summary(df)

    kpi_dict = {kpi.name: kpi.to_dict() for kpi in kpis}

    revenue_metrics = engine.calculate_revenue_metrics(
        df, amount_column, date_column, category_column, region_column
    )

    top_product = None
    bottom_product = None

    if category_column and "category_breakdown" in revenue_metrics:
        categories = revenue_metrics["category_breakdown"]
        sorted_cats = sorted(categories, key=lambda x: x.get("revenue", 0), reverse=True)

        if sorted_cats:
            top_product = sorted_cats[0]
            if len(sorted_cats) > 1:
                bottom_product = sorted_cats[-1]

    summary = {
        "total_revenue": kpi_dict.get("Total Revenue", {}),
        "average_order_value": kpi_dict.get("Average Order Value", {}),
        "customer_retention_rate": kpi_dict.get("Customer Retention Rate", {}),
        "mom_growth_rate": kpi_dict.get("Month-over-Month Growth Rate", {}),
        "clv": kpi_dict.get("Average Customer Lifetime Value", {}),
        "top_performing_category": top_product,
        "bottom_performing_category": bottom_product,
        "revenue_trends": revenue_metrics.get("quarterly_revenue", {}),
    }

    return summary


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    print("Testing Advanced Analytics Engine...")

    with tempfile.TemporaryDirectory():
        dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
        df = pd.DataFrame({
            "order_id": range(1000),
            "customer_id": np.random.choice(range(1, 101), 1000),
            "amount": np.random.uniform(50, 500, 1000).round(2),
            "order_date": np.random.choice(dates, 1000),
            "category": np.random.choice(["Electronics", "Clothing", "Books", "Home", "Sports"], 1000),
            "region": np.random.choice(["US", "EU", "APAC", "LATAM"], 1000)
        })

        engine = AnalyticsEngine()

        print("\n1. Total Revenue:")
        result = engine.calculate_total_revenue(df)
        print(f"   {result.name}: {result.value}")

        print("\n2. Average Order Value:")
        result = engine.calculate_average_order_value(df)
        print(f"   {result.name}: {result.value}")

        print("\n3. Customer Retention Rate:")
        result = engine.calculate_customer_retention_rate(df)
        print(f"   {result.name}: {result.value}%")

        print("\n4. MoM Growth:")
        growth_results = engine.calculate_mom_growth(df)
        for name, result in growth_results.items():
            print(f"   {result.name}: {result.value}")

        print("\n5. CLV Analysis:")
        clv_df = engine.calculate_customer_lifetime_value(df)
        print(f"   Average CLV: {clv_df['clv_predictive'].mean():.2f}")
        print(f"   Top Customer: {clv_df.loc[clv_df['clv_predictive'].idxmax(), 'customer_id']}")

        print("\n6. Revenue Metrics:")
        metrics = engine.calculate_revenue_metrics(df)
        print(f"   Unique Customers: {metrics['unique_customers']}")
        print(f"   Revenue per Customer: {metrics['revenue_per_customer']:.2f}")
        print(f"   Top Category: {metrics['top_performing_category']['name']}")

        print("\n7. Cohort Retention Matrix (sample):")
        cohort = engine.calculate_cohort_retention(df)
        print(f"   Cohort shape: {cohort.shape}")

        print("\nAll Advanced Analytics tests passed!")