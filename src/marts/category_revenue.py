"""Category Revenue Data Mart for business analytics."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CategoryRevenueMetrics:
    """Metrics for a single category."""
    category: str
    total_revenue: float
    total_quantity: int
    avg_order_value: float
    month: str | None = None
    region: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "total_revenue": self.total_revenue,
            "total_quantity": self.total_quantity,
            "avg_order_value": self.avg_order_value,
            "month": self.month,
            "region": self.region,
        }


class CategoryRevenueMart:
    """
    Builds category revenue analytics data marts.

    Provides:
    - Revenue by category
    - Revenue by month
    - Revenue by region
    - Top categories analysis
    - Trend analysis
    """

    def __init__(self, output_dir: str | Path | None = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build_from_sales(self, sales_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """
        Build category revenue mart from sales transaction data.

        Args:
            sales_df: DataFrame with sales transactions containing:
                - category: Product category
                - amount: Revenue amount
                - quantity: Units sold
                - order_date: Transaction date
                - region: Sales region (optional)

        Returns:
            Dict mapping mart name to DataFrame
        """
        results = {}

        # Ensure date column is datetime
        if "order_date" in sales_df.columns:
            sales_df = sales_df.copy()
            sales_df["order_date"] = pd.to_datetime(sales_df["order_date"], errors="coerce")

        # 1. Revenue by Category
        if "category" in sales_df.columns:
            results["dim_category_revenue"] = self._build_category_summary(sales_df)

        # 2. Monthly Revenue
        if "order_date" in sales_df.columns:
            results["fct_monthly_revenue"] = self._build_monthly_revenue(sales_df)

        # 3. Regional Revenue
        if "region" in sales_df.columns:
            results["fct_regional_revenue"] = self._build_regional_revenue(sales_df)

        return results

    def _build_category_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build category-level revenue summary."""
        category_agg = df.groupby("category").agg({
            "amount": ["sum", "mean", "count"],
            "quantity": "sum",
        }).reset_index()

        category_agg.columns = [
            "category", "total_revenue", "avg_revenue", "transaction_count",
            "total_quantity"
        ]

        category_agg["avg_order_value"] = category_agg["total_revenue"] / category_agg["transaction_count"]
        category_agg = category_agg.sort_values("total_revenue", ascending=False)

        return category_agg

    def _build_monthly_revenue(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build monthly revenue fact table."""
        df = df.copy()
        df["year_month"] = df["order_date"].dt.to_period("M").astype(str)

        monthly = df.groupby(["year_month", "category"]).agg({
            "amount": "sum",
            "quantity": "sum",
        }).reset_index()

        monthly.columns = ["year_month", "category", "revenue", "quantity"]
        monthly["avg_order_value"] = monthly["revenue"] / monthly["quantity"].clip(lower=1)

        return monthly

    def _build_regional_revenue(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build regional revenue fact table."""
        regional = df.groupby(["region", "category"]).agg({
            "amount": "sum",
            "quantity": "sum",
            "order_date": "count",
        }).reset_index()

        regional.columns = ["region", "category", "revenue", "quantity", "orders"]
        regional["avg_order_value"] = regional["revenue"] / regional["orders"]

        return regional

    def get_top_categories(self, df: pd.DataFrame, top_n: int = 10) -> list[CategoryRevenueMetrics]:
        """Get top N categories by revenue."""
        if "category" not in df.columns or "amount" not in df.columns:
            return []

        category_summary = df.groupby("category").agg({
            "amount": "sum",
            "quantity": "sum",
            "order_id": "count",
        }).reset_index()

        category_summary = category_summary.sort_values("amount", ascending=False).head(top_n)

        return [
            CategoryRevenueMetrics(
                category=row["category"],
                total_revenue=row["amount"],
                total_quantity=int(row["quantity"]),
                avg_order_value=row["amount"] / row["order_id"] if row["order_id"] > 0 else 0,
            )
            for _, row in category_summary.iterrows()
        ]

    def export_mart(self, mart_df: pd.DataFrame, mart_name: str) -> Path:
        """Export mart DataFrame to Parquet."""
        output_path = self.output_dir / f"{mart_name}.parquet"

        mart_df.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        logger.info(f"Exported {mart_name} to {output_path}")
        return output_path

    def generate_summary_report(self, sales_df: pd.DataFrame) -> dict[str, Any]:
        """Generate summary statistics for the category revenue mart."""
        top_categories = self.get_top_categories(sales_df)

        total_revenue = sales_df["amount"].sum() if "amount" in sales_df else 0
        unique_categories = sales_df["category"].nunique() if "category" in sales_df else 0
        unique_regions = sales_df["region"].nunique() if "region" in sales_df else 0

        return {
            "total_revenue": float(total_revenue),
            "total_transactions": len(sales_df),
            "unique_categories": int(unique_categories),
            "unique_regions": int(unique_regions),
            "top_categories": [c.to_dict() for c in top_categories],
            "generated_at": datetime.utcnow().isoformat(),
        }