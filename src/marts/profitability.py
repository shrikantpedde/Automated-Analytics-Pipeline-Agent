"""Profitability analysis data mart."""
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
class ProfitMetrics:
    """Profitability metrics for a product or region."""
    name: str
    revenue: float
    cost: float
    gross_profit: float
    gross_profit_margin: float
    transactions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "revenue": self.revenue,
            "cost": self.cost,
            "gross_profit": self.gross_profit,
            "gross_profit_margin": self.gross_profit_margin,
            "transactions": self.transactions,
        }


class ProfitabilityMart:
    """
    Builds profitability analytics data marts.

    Provides:
    - Gross profit by product
    - Margin analysis
    - Contribution analysis
    - Cost-to-revenue ratios
    """

    def __init__(self, output_dir: str | Path | None = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build_from_sales(
        self,
        sales_df: pd.DataFrame,
        cost_column: str = "cost",
        revenue_column: str = "amount",
    ) -> dict[str, pd.DataFrame]:
        """
        Build profitability mart from sales data.

        Args:
            sales_df: DataFrame with sales transactions
            cost_column: Column name for cost values
            revenue_column: Column name for revenue values

        Returns:
            Dict mapping mart name to DataFrame
        """
        results = {}

        df = sales_df.copy()

        # Calculate gross profit
        if cost_column in df.columns and revenue_column in df.columns:
            df["gross_profit"] = df[revenue_column] - df[cost_column]
            df["gross_profit_margin"] = np.where(
                df[revenue_column] != 0,
                df["gross_profit"] / df[revenue_column],
                0,
            )

        # 1. Profitability by product
        if "product" in df.columns or "product_id" in df.columns:
            results["fct_product_profitability"] = self._build_product_profitability(df)

        # 2. Profitability by category
        if "category" in df.columns:
            results["fct_category_profitability"] = self._build_category_profitability(df)

        # 3. Profitability by region
        if "region" in df.columns:
            results["fct_regional_profitability"] = self._build_regional_profitability(df)

        return results

    def _build_product_profitability(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build product-level profitability analysis."""
        product_col = "product" if "product" in df.columns else "product_id"

        agg_cols = ["gross_profit", "gross_profit_margin"]
        if "amount" in df.columns:
            agg_cols.insert(0, "amount")

        profit_cols = agg_cols + ["quantity", "cost"]

        product_profit = df.groupby(product_col).agg({
            "amount": "sum",
            "cost": "sum",
            "quantity": "sum",
            "gross_profit": "sum",
            "gross_profit_margin": "mean",
        }).reset_index()

        product_profit["gross_profit"] = product_profit["amount"] - product_profit["cost"]
        product_profit["gross_profit_margin"] = np.where(
            product_profit["amount"] != 0,
            product_profit["gross_profit"] / product_profit["amount"],
            0,
        )

        product_profit = product_profit.sort_values("gross_profit", ascending=False)

        return product_profit

    def _build_category_profitability(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build category-level profitability analysis."""
        category_profit = df.groupby("category").agg({
            "amount": "sum",
            "cost": "sum",
            "quantity": "sum",
            "gross_profit": "sum",
        }).reset_index()

        category_profit["gross_profit_margin"] = np.where(
            category_profit["amount"] != 0,
            category_profit["gross_profit"] / category_profit["amount"],
            0,
        )

        return category_profit

    def _build_regional_profitability(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build regional profitability analysis."""
        region_profit = df.groupby("region").agg({
            "amount": "sum",
            "cost": "sum",
            "quantity": "sum",
            "gross_profit": "sum",
            "order_id": "count",
        }).reset_index()

        region_profit["gross_profit_margin"] = np.where(
            region_profit["amount"] != 0,
            region_profit["gross_profit"] / region_profit["amount"],
            0,
        )
        region_profit.columns = [
            "region", "revenue", "cost", "quantity", "gross_profit",
            "transaction_count", "gross_profit_margin"
        ]

        return region_profit

    def get_profitability_ranking(self, df: pd.DataFrame) -> list[ProfitMetrics]:
        """Get profitability ranking by region."""
        if "region" not in df.columns:
            return []

        region_profit = df.groupby("region").agg({
            "amount": "sum",
            "cost": "sum",
            "quantity": "sum",
            "order_id": "count",
        }).reset_index()

        region_profit["gross_profit"] = region_profit["amount"] - region_profit["cost"]
        region_profit["gross_profit_margin"] = np.where(
            region_profit["amount"] != 0,
            region_profit["gross_profit"] / region_profit["amount"],
            0,
        )

        region_profit = region_profit.sort_values("gross_profit", ascending=False)

        return [
            ProfitMetrics(
                name=row["region"],
                revenue=row["amount"],
                cost=row["cost"],
                gross_profit=row["gross_profit"],
                gross_profit_margin=row["gross_profit_margin"],
                transactions=int(row["order_id"]),
            )
            for _, row in region_profit.iterrows()
        ]

    def calculate_contribution_margin(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate contribution margin analysis.

        Contribution margin = Revenue - Variable Costs
        This helps identify which products/categories cover fixed costs.
        """
        if "category" not in df.columns:
            return pd.DataFrame()

        contribution = df.groupby("category").agg({
            "amount": "sum",
            "cost": "sum",
            "quantity": "sum",
        }).reset_index()

        contribution["contribution_margin"] = contribution["amount"] - contribution["cost"]
        contribution["contribution_margin_pct"] = np.where(
            contribution["amount"] != 0,
            contribution["contribution_margin"] / contribution["amount"],
            0,
        )

        contribution = contribution.sort_values("contribution_margin", ascending=False)

        return contribution[[
            "category", "amount", "cost", "contribution_margin", "contribution_margin_pct"
        ]]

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

    def generate_summary_report(self, df: pd.DataFrame) -> dict[str, Any]:
        """Generate profitability summary report."""
        ranking = self.get_profitability_ranking(df)

        total_revenue = df["amount"].sum() if "amount" in df else 0
        total_cost = df["cost"].sum() if "cost" in df else 0

        return {
            "total_revenue": float(total_revenue),
            "total_cost": float(total_cost),
            "total_gross_profit": float(total_revenue - total_cost),
            "overall_gpm": float((total_revenue - total_cost) / total_revenue) if total_revenue > 0 else 0,
            "top_performing_regions": [r.to_dict() for r in ranking[:5]],
            "generated_at": datetime.utcnow().isoformat(),
        }