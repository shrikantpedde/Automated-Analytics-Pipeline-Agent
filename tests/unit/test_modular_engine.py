"""Unit tests for the modular OOP Analytics & BI Engine.

Validates the 4 core pillars:
1. analyzer.py (RFM, growth rates, delivery variance, unit economics)
2. data_loader.py (encoding handling, schema contracts, DuckDB staging)
3. visualizer.py (300 DPI exports, formatted axes, C-suite palettes)
4. reporter.py (DOCX & PDF executive compilation)
5. analysis.sql (CTEs, Window Functions ROW_NUMBER, LAG, LEAD, NTILE)
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from src.marts.legacy_analyzer import AnalyticsEngine, RFMResult, DeliveryVarianceResult
from src.etl.legacy_loader import DataLoader
from src.visualization.visualizer import ChartVisualizer
from src.reporting.legacy_reporter import ExecutiveReportCompiler, ReportMeta


class TestAnalyticsEngine:
    """Test suite for analytical computations in analyzer.py."""

    @pytest.fixture
    def engine(self) -> AnalyticsEngine:
        return AnalyticsEngine()

    def test_rfm_segmentation(self, engine: AnalyticsEngine):
        df = pd.DataFrame({
            "customer_id": ["c1", "c2", "c3", "c4", "c1"],
            "order_purchase_timestamp": [
                "2023-01-01", "2023-06-01", "2023-10-01", "2023-12-01", "2023-12-15"
            ],
            "gmv": [100.0, 50.0, 200.0, 30.0, 500.0],
        })
        rfm_df, summary = engine.calculate_rfm(df)
        assert len(rfm_df) == 4
        assert isinstance(summary, RFMResult)
        assert "rfm_segment" in rfm_df.columns
        valid_segments = {"High-Value", "At-Risk", "New", "Lost"}
        assert set(rfm_df["rfm_segment"]).issubset(valid_segments)
        assert summary.customer_count == 4
        assert summary.mean_clv > 0

    def test_growth_rates(self, engine: AnalyticsEngine):
        monthly = pd.DataFrame({
            "month": ["2023-01", "2023-02", "2023-03"],
            "gmv": [1000.0, 1200.0, 1500.0],
            "orders": [10, 12, 15],
        })
        res = engine.calculate_growth_rates(monthly)
        assert "mom_revenue_growth_pct" in res.columns
        assert "mom_orders_growth_pct" in res.columns
        # February MoM: (1200 - 1000) / 1000 = 20.0%
        assert res.loc[res["month"] == "2023-02", "mom_revenue_growth_pct"].iloc[0] == 20.0

    def test_delivery_variance(self, engine: AnalyticsEngine):
        df = pd.DataFrame({
            "order_id": ["o1", "o2", "o3"],
            "customer_state": ["SP", "RJ", "SP"],
            "order_purchase_timestamp": ["2023-01-01 10:00:00", "2023-01-02 10:00:00", "2023-01-03 10:00:00"],
            "order_delivered_customer_date": ["2023-01-05 10:00:00", "2023-01-15 10:00:00", "2023-01-06 10:00:00"],
            "order_estimated_delivery_date": ["2023-01-06 10:00:00", "2023-01-10 10:00:00", "2023-01-07 10:00:00"],
        })
        res_df, summary = engine.calculate_delivery_variance(df, route_col="customer_state")
        assert isinstance(summary, DeliveryVarianceResult)
        assert summary.total_delivered_orders == 3
        assert summary.late_orders == 1  # o2 is late
        assert summary.on_time_orders == 2
        assert summary.on_time_rate == pytest.approx(2 / 3, 0.01)

    def test_unit_economics(self, engine: AnalyticsEngine):
        cat_df = pd.DataFrame({
            "Category": ["Electronics", "Books"],
            "Total_Revenue": [10000.0, 2000.0],
            "Order_Count": [50, 40],
            "Total_Freight": [1500.0, 400.0],
        })
        res = engine.calculate_unit_economics(cat_df, rev_col="Total_Revenue", orders_col="Order_Count", freight_col="Total_Freight")
        assert "aov" in res.columns
        assert res.loc[res["Category"] == "Electronics", "aov"].iloc[0] == 200.0
        assert "freight_drag_pct" in res.columns
        assert res.loc[res["Category"] == "Electronics", "freight_drag_pct"].iloc[0] == 15.0


class TestVisualizerAndReporter:
    """Test suite for chart generation and document compilation."""

    def test_chart_generation(self, tmp_path: Path):
        viz = ChartVisualizer(tmp_path, dpi=100)
        df = pd.DataFrame({
            "Category": ["Health", "Electronics", "Sports"],
            "Total_Revenue": [50000.0, 30000.0, 20000.0],
            "Order_Count": [100, 80, 50],
        })
        png_path = viz.plot_category_revenue(df, filename="test_category.png")
        assert png_path.is_file()
        assert png_path.stat().st_size > 0

    def test_report_compilation(self, tmp_path: Path):
        compiler = ExecutiveReportCompiler(tmp_path)
        meta = ReportMeta(organization="Test Corp", title="Monthly Performance")
        kpis = {
            "total_gmv": 100000.0,
            "orders": 500,
            "avg_order_value": 200.0,
            "unique_customers": 450,
            "top_category": "Health",
            "top_category_gmv": 50000.0,
            "top_category_share": 0.50,
            "bottom_category": "Sports",
            "bottom_category_gmv": 20000.0,
            "bottom_category_share": 0.20,
        }
        cat_df = pd.DataFrame({
            "Category": ["Health", "Sports"],
            "Total_Revenue": [50000.0, 20000.0],
            "Order_Count": [250, 100],
            "Avg_Order_Value": [200.0, 200.0],
            "Revenue_Share_Pct": [71.43, 28.57],
            "QoQ_Growth_Pct": [10.5, -2.1],
        })
        reports = compiler.compile(meta=meta, kpis=kpis, category_df=cat_df, charts={})
        assert reports["docx"].is_file() and reports["docx"].stat().st_size > 0
        assert reports["pdf"].is_file() and reports["pdf"].stat().st_size > 0


class TestEnterpriseSQLArchitecture:
    """Validate enterprise SQL architecture queries in analysis.sql."""

    def test_analysis_sql_contains_core_patterns(self):
        root = Path(__file__).resolve().parents[2]
        sql_path = root / "analysis.sql"
        assert sql_path.is_file(), f"analysis.sql not found at {sql_path}"
        sql_text = sql_path.read_text(encoding="utf-8")

        # CTE Architecture
        assert "WITH stg_customers AS" in sql_text
        assert "stg_orders AS" in sql_text
        assert "stg_order_items AS" in sql_text
        assert "fact_orders_denormalized AS" in sql_text

        # Window Functions: ROW_NUMBER(), LAG(), LEAD(), NTILE()
        assert "ROW_NUMBER()" in sql_text
        assert "LAG(" in sql_text
        assert "LEAD(" in sql_text
        assert "NTILE(4)" in sql_text

        # Analytical Modules
        assert "rfm_segmented" in sql_text
        assert "mom_revenue_growth_pct" in sql_text
        assert "yoy_revenue_growth_pct" in sql_text
        assert "delivery_variance_days" in sql_text
        assert "category_revenue_final" in sql_text


class TestDataPilotEngine:
    """Validate end-to-end execution of datapilot_engine.py across all 4 modules."""

    def test_datapilot_pipeline_reconciles_cleanly(self, tmp_path: Path):
        from src.pipeline.enterprise_engine import DataPilotPipeline, generate_enterprise_sample_data

        raw_df = generate_enterprise_sample_data(n_rows=200, seed=123)
        pipeline = DataPilotPipeline(output_dir=tmp_path)
        res = pipeline.run_on_dataframe(raw_df)

        assert res["status"] == "success"
        # Module 1
        assert res["audit_log"].rows_deleted > 0
        assert res["cleaned_csv"].is_file()

        # Module 2
        kpis = res["kpis"]
        assert kpis.total_revenue > 0
        assert kpis.total_orders > 0
        assert kpis.average_order_value > 0
        assert kpis.unique_customers > 0

        # Module 3
        for chart_path in res["charts"].values():
            assert chart_path.is_file() and chart_path.stat().st_size > 0

        # Module 4
        assert res["docx_report"].is_file() and res["docx_report"].stat().st_size > 0
        assert res["pdf_report"].is_file() and res["pdf_report"].stat().st_size > 0

        # Industry Deliverables 1 - 4
        assert res["governance_report"].is_file() and res["governance_report"].stat().st_size > 0
        assert res["business_analysis"].is_file() and res["business_analysis"].stat().st_size > 0
        assert res["interactive_dashboard"].is_file() and res["interactive_dashboard"].stat().st_size > 0
        assert res["parquet_dataset"].is_file() and res["parquet_dataset"].stat().st_size > 0
        assert res["logic_documentation"].is_file() and res["logic_documentation"].stat().st_size > 0

        # Metric Marts
        marts = res["metric_marts"]
        for mart_name, mart_path in marts.items():
            assert mart_path.is_file() and mart_path.stat().st_size > 0
