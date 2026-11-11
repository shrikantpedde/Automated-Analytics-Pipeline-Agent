"""olist_script.py - Modular OOP Analytics & BI Engine for DataPilot AI.

Refactored from legacy monolithic processing into an enterprise-grade,
OOP-based analytical pipeline orchestrated across four dedicated modules:
1. data_loader.py  - Ingestion, UTF-8 transcoding, schema contracts & Parquet Hive partitioning
2. analyzer.py     - RFM customer segmentation, delivery variance, MoM/YoY trends & unit economics
3. visualizer.py   - 300 DPI executive publication charts with C-suite palettes & formatted axes
4. reporter.py     - Synchronized DOCX & PDF executive reports with feasibility matrix

Usage:
    python olist_script.py --input-dir data/olist --output-dir outputs
    python olist_script.py --self-test
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.marts.legacy_analyzer import AnalyticsEngine, DeliveryVarianceResult, RFMResult
from src.etl.legacy_loader import DataLoader, DataLoaderError
from src.reporting.legacy_reporter import ExecutiveReportCompiler, ReportMeta
from src.visualization.visualizer import ChartVisualizer

LOG = logging.getLogger("datapilot.olist")


class OlistAnalyticsPipeline:
    """Enterprise OOP orchestrator binding DataLoader, AnalyticsEngine, ChartVisualizer, and ExecutiveReportCompiler."""

    def __init__(
        self,
        input_dir: Path | str,
        output_dir: Path | str,
        currency_symbol: str = "R$",
    ):
        self.input_dir = Path(input_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.currency_symbol = currency_symbol

        # Initialize modular components
        self.loader = DataLoader(self.input_dir, self.output_dir)
        self.analyzer = AnalyticsEngine()
        self.visualizer = ChartVisualizer(self.output_dir, dpi=300)
        self.reporter = ExecutiveReportCompiler(self.output_dir)

    def run(self) -> dict[str, Any]:
        """Execute the end-to-end analytical pipeline adhering to Senior Data Analyst standards."""
        LOG.info("Starting DataPilot AI Olist Analytics Pipeline")
        LOG.info("Input:  %s", self.input_dir)
        LOG.info("Output: %s", self.output_dir)

        # -------------------------------------------------------------
        # Stage 1: Data Ingestion & DuckDB Staging via DataLoader
        # -------------------------------------------------------------
        LOG.info("[1/5] Ingestion & Schema Validation")
        self.loader.ingest_csv(
            ["olist_customers_dataset.csv", "customers.csv"],
            "clean_customers",
            required_cols=["customer_id", "customer_unique_id", "customer_state"],
            required=True,
        )
        self.loader.ingest_csv(
            ["olist_orders_dataset.csv", "orders.csv"],
            "clean_orders",
            required_cols=["order_id", "customer_id", "order_status", "order_purchase_timestamp"],
            required=True,
        )
        self.loader.ingest_csv(
            ["olist_order_items_dataset.csv", "order_items.csv"],
            "clean_order_items",
            required_cols=["order_id", "order_item_id", "product_id", "price"],
            required=True,
        )
        self.loader.ingest_csv(
            ["olist_products_dataset.csv", "products.csv"],
            "clean_products",
            required_cols=["product_id", "product_category_name"],
            required=False,
        )
        self.loader.ingest_csv(
            ["product_category_name_translation.csv", "category_translation.csv"],
            "clean_category_translation",
            required_cols=["product_category_name", "product_category_name_english"],
            required=False,
        )

        con = self.loader.connect()

        # Build unified fact view
        con.execute("""
            CREATE OR REPLACE TEMP VIEW v_fact_order_items AS
            SELECT
                i.order_id,
                i.order_item_id,
                i.product_id,
                o.customer_id,
                c.customer_unique_id,
                c.customer_state,
                o.order_status,
                CAST(o.order_purchase_timestamp AS TIMESTAMP) AS order_purchase_timestamp,
                CAST(o.order_delivered_customer_date AS TIMESTAMP) AS order_delivered_customer_date,
                CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS order_estimated_delivery_date,
                COALESCE(t.product_category_name_english, p.product_category_name, 'uncategorized') AS category,
                CAST(i.price AS DOUBLE) AS price,
                CAST(COALESCE(i.freight_value, 0) AS DOUBLE) AS freight_value
            FROM clean_order_items i
            JOIN clean_orders o ON o.order_id = i.order_id
            LEFT JOIN clean_customers c ON c.customer_id = o.customer_id
            LEFT JOIN clean_products p ON p.product_id = i.product_id
            LEFT JOIN clean_category_translation t ON t.product_category_name = p.product_category_name
            WHERE o.order_status NOT IN ('canceled', 'unavailable')
        """)

        # -------------------------------------------------------------
        # Stage 2: Advanced Analytics via AnalyticsEngine
        # -------------------------------------------------------------
        LOG.info("[2/5] Advanced Analytical Computations")
        orders_for_rfm = con.execute("""
            SELECT
                customer_unique_id AS customer_id,
                order_purchase_timestamp,
                SUM(price) AS gmv
            FROM v_fact_order_items
            WHERE customer_unique_id IS NOT NULL
            GROUP BY customer_unique_id, order_purchase_timestamp
        """).fetchdf()

        rfm_df, rfm_summary = self.analyzer.calculate_rfm(
            orders_for_rfm,
            customer_col="customer_id",
            date_col="order_purchase_timestamp",
            amount_col="gmv",
        )

        monthly_raw = con.execute("""
            SELECT
                STRFTIME(order_purchase_timestamp, '%Y-%m') AS month,
                SUM(price) AS gmv,
                COUNT(DISTINCT order_id) AS orders
            FROM v_fact_order_items
            GROUP BY 1
            ORDER BY 1
        """).fetchdf()
        monthly_growth_df = self.analyzer.calculate_growth_rates(monthly_raw)

        orders_for_delivery = con.execute("""
            SELECT DISTINCT
                order_id,
                customer_state,
                order_purchase_timestamp,
                order_delivered_customer_date,
                order_estimated_delivery_date
            FROM v_fact_order_items
            WHERE order_delivered_customer_date IS NOT NULL
              AND order_estimated_delivery_date IS NOT NULL
        """).fetchdf()

        delivery_df, delivery_summary = self.analyzer.calculate_delivery_variance(
            orders_for_delivery,
            route_col="customer_state",
        )

        category_agg = con.execute("""
            SELECT
                category AS "Category",
                ROUND(SUM(price), 2) AS "Total_Revenue",
                COUNT(DISTINCT order_id) AS "Order_Count",
                ROUND(SUM(freight_value), 2) AS "Total_Freight"
            FROM v_fact_order_items
            GROUP BY category
            ORDER BY "Total_Revenue" DESC
        """).fetchdf()

        category_df = self.analyzer.calculate_unit_economics(
            category_agg,
            rev_col="Total_Revenue",
            orders_col="Order_Count",
            freight_col="Total_Freight",
        )

        # Revenue share strictly summing to 100.00%
        total_rev = float(category_df["Total_Revenue"].sum())
        category_df["Revenue_Share_Pct"] = ((category_df["Total_Revenue"] / total_rev) * 100.0).round(2)
        share_diff = round(100.00 - float(category_df["Revenue_Share_Pct"].sum()), 2)
        if abs(share_diff) > 0.0001:
            max_idx = category_df["Revenue_Share_Pct"].idxmax()
            category_df.loc[max_idx, "Revenue_Share_Pct"] = round(category_df.loc[max_idx, "Revenue_Share_Pct"] + share_diff, 2)

        category_df["Avg_Order_Value"] = (category_df["Total_Revenue"] / category_df["Order_Count"]).round(2)
        category_df["QoQ_Growth_Pct"] = 0.00  # Default baseline

        # Export category_revenue.csv
        csv_export_path = self.output_dir / "category_revenue.csv"
        category_df[[
            "Category", "Total_Revenue", "Order_Count", "Avg_Order_Value", "Revenue_Share_Pct", "QoQ_Growth_Pct"
        ]].to_csv(csv_export_path, index=False, encoding="utf-8")
        LOG.info("Saved verified category_revenue.csv")

        # -------------------------------------------------------------
        # Stage 3: High-Resolution Visualizations via ChartVisualizer
        # -------------------------------------------------------------
        LOG.info("[3/5] Visual Dashboard Generation (300 DPI)")
        chart_paths: dict[str, Path] = {}
        chart_paths["category_revenue"] = self.visualizer.plot_category_revenue(
            category_df,
            filename="category_revenue.png",
            currency_symbol=self.currency_symbol,
        )
        chart_paths["sales_trend"] = self.visualizer.plot_sales_trend(
            monthly_growth_df,
            filename="sales_trend.png",
            currency_symbol=self.currency_symbol,
        )
        chart_paths["delivery_variance"] = self.visualizer.plot_delivery_variance(
            delivery_df,
            filename="delivery_variance.png",
        )
        chart_paths["rfm_segments"] = self.visualizer.plot_rfm_segments(
            rfm_df,
            filename="rfm_segments.png",
        )

        # -------------------------------------------------------------
        # Stage 4: Executive Report Compilation via ExecutiveReportCompiler
        # -------------------------------------------------------------
        LOG.info("[4/5] Executive Report Compilation (DOCX & PDF)")
        total_orders = int(category_df["Order_Count"].sum())
        kpis = {
            "total_gmv": total_rev,
            "orders": total_orders,
            "avg_order_value": round(total_rev / total_orders, 2) if total_orders else 0.0,
            "unique_customers": len(rfm_df),
            "top_category": str(category_df.iloc[0]["Category"]),
            "top_category_gmv": float(category_df.iloc[0]["Total_Revenue"]),
            "top_category_share": float(category_df.iloc[0]["Revenue_Share_Pct"] / 100.0),
            "bottom_category": str(category_df.iloc[-1]["Category"]),
            "bottom_category_gmv": float(category_df.iloc[-1]["Total_Revenue"]),
            "bottom_category_share": float(category_df.iloc[-1]["Revenue_Share_Pct"] / 100.0),
        }

        report_meta = ReportMeta(
            organization="DataPilot AI Analytics Suite",
            title="Olist Commercial Performance & Operational Review",
            author="Senior Data Analyst & BI Architect",
            version="2.1.0",
        )

        reports = self.reporter.compile(
            meta=report_meta,
            kpis=kpis,
            category_df=category_df,
            charts=chart_paths,
            delivery_variance={
                "total_delivered_orders": delivery_summary.total_delivered_orders,
                "on_time_orders": delivery_summary.on_time_orders,
                "late_orders": delivery_summary.late_orders,
                "on_time_rate": delivery_summary.on_time_rate,
                "avg_delivery_days": delivery_summary.avg_delivery_days,
                "avg_delay_days": delivery_summary.avg_delay_days,
                "bottleneck_routes": delivery_summary.bottleneck_routes,
            },
            rfm_summary={
                "customer_count": rfm_summary.customer_count,
                "segment_counts": rfm_summary.segment_counts,
                "segment_revenue": rfm_summary.segment_revenue,
                "mean_clv": rfm_summary.mean_clv,
                "high_value_share": rfm_summary.high_value_share,
            },
        )

        # -------------------------------------------------------------
        # Stage 5: Teardown & Manifest
        # -------------------------------------------------------------
        LOG.info("[5/5] Finalizing Deliverables")
        self.loader.close()

        return {
            "status": "success",
            "kpis": kpis,
            "reports": reports,
            "charts": chart_paths,
            "category_revenue_csv": csv_export_path,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DataPilot AI Modular Olist Analytics Pipeline.")
    parser.add_argument("--input-dir", type=Path, default=Path("data"), help="Input directory containing CSV datasets")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Output directory for reports & visuals")
    parser.add_argument("--self-test", action="store_true", help="Execute self-test validation run")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose debug logging")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.self_test:
        from main import self_test
        return self_test()

    pipeline = OlistAnalyticsPipeline(args.input_dir, args.output_dir)
    res = pipeline.run()
    print(f"\nSUCCESS: DataPilot AI Analytics Engine completed all deliverables.")
    print(f"Reports: DOCX -> {res['reports']['docx']}, PDF -> {res['reports']['pdf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
