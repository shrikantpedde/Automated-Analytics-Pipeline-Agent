"""Customer RFM (Recency, Frequency, Monetary) Analysis Data Mart."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RFMScore:
    """RFM scores for a single customer."""
    customer_id: Any
    recency: int
    frequency: int
    monetary: float
    r_score: int
    f_score: int
    m_score: int
    rfm_segment: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "customer_id": self.customer_id,
            "recency": self.recency,
            "frequency": self.frequency,
            "monetary": self.monetary,
            "r_score": self.r_score,
            "f_score": self.f_score,
            "m_score": self.m_score,
            "rfm_segment": self.rfm_segment,
        }


class RFMMart:
    """
    Builds Customer RFM Analysis data mart.

    RFM Analysis is a customer segmentation technique based on:
    - Recency: How recently did the customer purchase?
    - Frequency: How often do they purchase?
    - Monetary: How much do they spend?

    Provides:
    - RFM scoring and segmentation
    - Customer lifetime value analysis
    - Cohort analysis
    - Top customer identification
    """

    def __init__(self, output_dir: str | Path | None = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Default scoring quantiles
        self.r_quantiles = 5  # R uses reverse scoring (more recent = higher score)
        self.f_quantiles = 5  # F uses standard scoring (more frequent = higher score)
        self.m_quantiles = 5  # M uses standard scoring (higher = higher score)

    def build_from_orders(
        self,
        orders_df: pd.DataFrame,
        date_column: str = "order_date",
        customer_column: str = "customer_id",
        amount_column: str = "amount",
        reference_date: datetime | None = None,
    ) -> pd.DataFrame:
        """
        Build RFM analysis from order transaction data.

        Args:
            orders_df: DataFrame with order transactions
            date_column: Column name for order date
            customer_column: Column name for customer ID
            amount_column: Column name for order amount
            reference_date: Reference date for recency calculation (default: today)

        Returns:
            DataFrame with RFM scores for each customer
        """
        df = orders_df.copy()
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        if reference_date is None:
            reference_date = datetime.now()

        # Calculate RFM metrics per customer
        rfm = df.groupby(customer_column).agg(
            recency=(date_column, lambda x: (reference_date - x.max()).days),
            frequency=(date_column, "count"),
            monetary=(amount_column, "sum"),
        ).reset_index()

        # Generate R, F, M scores using quintiles (or fewer if data is sparse)
        def quantile_score(series, quantiles, labels):
            """Apply quantile scoring with fallback for sparse data."""
            try:
                return pd.qcut(series, q=min(quantiles, len(series.unique())), labels=labels, duplicates="drop")
            except (ValueError, TypeError):
                # If we can't bin, give everyone a middle score
                return pd.Series([max(labels) if v == series.max() else min(labels) for v in series], index=series.index)

        rfm["r_score"] = quantile_score(rfm["recency"], self.r_quantiles, [5, 4, 3, 2, 1])
        rfm["f_score"] = quantile_score(rfm["frequency"], self.f_quantiles, [1, 2, 3, 4, 5])
        rfm["m_score"] = quantile_score(rfm["monetary"], self.m_quantiles, [1, 2, 3, 4, 5])

        # Convert scores to int
        rfm["r_score"] = rfm["r_score"].astype(int)
        rfm["f_score"] = rfm["f_score"].astype(int)
        rfm["m_score"] = rfm["m_score"].astype(int)

        # Calculate RFM segment
        rfm["rfm_segment"] = rfm.apply(self._assign_segment, axis=1)

        # Calculate RFM score (sum)
        rfm["rfm_total"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

        # Rename columns for consistency
        rfm = rfm.rename(columns={
            customer_column: "customer_id",
        })

        return rfm

    def _assign_segment(self, row: pd.Series) -> str:
        """Assign customer segment based on RFM scores."""
        r, f, m = row["r_score"], row["f_score"], row["m_score"]

        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        elif r >= 4 and f >= 3 and m >= 3:
            return "Loyal Customers"
        elif r >= 3 and f >= 3 and m >= 2:
            return "Potential Loyalists"
        elif r >= 4 and f < 3 and m >= 3:
            return "Recent Customers"
        elif r >= 4 and f >= 3 and m < 3:
            return "Almost There"
        elif r >= 3 and f < 3 and m >= 3:
            return "Progressing"
        elif r >= 3 and f >= 3 and m < 2:
            return "Needs Attention"
        elif r < 3 and f >= 3 and m >= 3:
            return "At Risk"
        elif r < 3 and f < 3 and m >= 3:
            return "Cannot Lose Them"
        elif r < 3 and f >= 3 and m < 3:
            return "Hibernating"
        elif r < 3 and f < 3 and m < 3:
            return "Lost"
        else:
            return "Other"

    def get_top_customers(self, rfm_df: pd.DataFrame, top_n: int = 100) -> list[RFMScore]:
        """Get top N customers by RFM score."""
        top = rfm_df.nlargest(top_n, "rfm_total")

        return [
            RFMScore(
                customer_id=row["customer_id"],
                recency=int(row["recency"]),
                frequency=int(row["frequency"]),
                monetary=float(row["monetary"]),
                r_score=int(row["r_score"]),
                f_score=int(row["f_score"]),
                m_score=int(row["m_score"]),
                rfm_segment=row["rfm_segment"],
            )
            for _, row in top.iterrows()
        ]

    def get_segment_summary(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """Get summary statistics by RFM segment."""
        segment_summary = rfm_df.groupby("rfm_segment").agg({
            "customer_id": "count",
            "recency": "mean",
            "frequency": "mean",
            "monetary": "mean",
            "rfm_total": "mean",
        }).reset_index()

        segment_summary.columns = [
            "segment", "customer_count", "avg_recency_days",
            "avg_frequency", "avg_monetary", "avg_rfm_score"
        ]
        segment_summary = segment_summary.sort_values("avg_rfm_score", ascending=False)

        return segment_summary

    def calculate_cohort_analysis(
        self,
        orders_df: pd.DataFrame,
        date_column: str = "order_date",
        customer_column: str = "customer_id",
    ) -> pd.DataFrame:
        """
        Calculate cohort analysis for customer retention.

        Args:
            orders_df: DataFrame with order data
            date_column: Column name for order date
            customer_column: Column name for customer ID

        Returns:
            Cohort analysis DataFrame
        """
        df = orders_df.copy()
        df[date_column] = pd.to_datetime(df[date_column], errors="coerce")

        # Get first purchase month for each customer
        df["order_month"] = df[date_column].dt.to_period("M")
        first_purchase = df.groupby(customer_column)["order_month"].min().reset_index()
        first_purchase.columns = [customer_column, "cohort"]

        # Merge to get cohort for each order
        df = df.merge(first_purchase, on=customer_column)

        # Calculate cohort index (months since first purchase)
        df["cohort_index"] = (df["order_month"] - df["cohort"]).apply(lambda x: x.n)

        # Count unique customers per cohort and index
        cohort_data = df.groupby(["cohort", "cohort_index"])[customer_column].nunique().reset_index()
        cohort_data.columns = ["cohort", "cohort_index", "customers"]

        # Pivot to create cohort table
        cohort_table = cohort_data.pivot(index="cohort", columns="cohort_index", values="customers")

        return cohort_table

    def export_mart(self, rfm_df: pd.DataFrame, mart_name: str = "customer_rfm") -> Path:
        """Export RFM mart to Parquet."""
        output_path = self.output_dir / f"{mart_name}.parquet"

        rfm_df.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

        logger.info(f"Exported {mart_name} to {output_path}")
        return output_path

    def generate_summary_report(self, rfm_df: pd.DataFrame) -> dict[str, Any]:
        """Generate RFM summary report."""
        segment_summary = self.get_segment_summary(rfm_df)

        total_customers = len(rfm_df)
        total_revenue = rfm_df["monetary"].sum()
        avg_rfm_score = rfm_df["rfm_total"].mean()

        top_customers = self.get_top_customers(rfm_df, top_n=10)

        return {
            "total_customers": total_customers,
            "total_revenue": float(total_revenue),
            "average_rfm_score": float(avg_rfm_score),
            "best_customer_avg_rfm": float(top_customers[0].r_score + top_customers[0].f_score + top_customers[0].m_score) if top_customers else 0,
            "segment_distribution": {
                row["segment"]: int(row["customer_count"])
                for _, row in segment_summary.iterrows()
            },
            "generated_at": datetime.utcnow().isoformat(),
        }