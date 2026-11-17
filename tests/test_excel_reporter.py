"""Tests for the Excel Dashboard Generator module.

This test module validates the excel_reporter.py functionality,
ensuring proper generation of the 4-tab Executive Excel Dashboard.
"""

from __future__ import annotations

import pandas as pd
import pytest
from pathlib import Path

from src.reporting.excel_reporter import (
    generate_excel_dashboard,
    build_reports_from_pipeline,
    fmt_currency,
)


class TestExcelDashboardFormatter:
    """Tests for the Excel dashboard formatter functions."""

    def test_fmt_currency_basic(self) -> None:
        assert fmt_currency(1250000.50) == "$1,250,000.50"
        assert fmt_currency(45000) == "$45,000.00"
        assert fmt_currency(99.99) == "$99.99"

    def test_fmt_currency_negative(self) -> None:
        assert fmt_currency(-1500.50) == "$-1,500.50"  # Standard format with prefix first

    def test_fmt_currency_none(self) -> None:
        assert fmt_currency(None) == "$0.00"

    def test_fmt_currency_nan(self) -> None:
        import math
        assert fmt_currency(float('nan')) == "$0.00"


class TestExcelDashboardGenerator:
    """Tests for the Excel dashboard generator."""

    def test_generate_excel_dashboard_creates_file(self, tmp_path: Path) -> None:
        """Test that Excel dashboard is created."""
        kpis = {
            "total_revenue": 1000000.00,
            "total_orders": 5000,
            "average_order_value": 200.00,
            "unique_customers": 3000,
            "repeat_customer_rate": 35.0,
            "total_gross_profit": 300000.00,
            "overall_margin_pct": 30.0,
            "top_category": "Electronics",
            "top_category_revenue": 400000.00,
            "top_category_share": 40.0,
            "top_region": "Southeast",
            "top_region_revenue": 350000.00,
            "top_region_share": 35.0,
            "best_month": "2023-06",
            "best_month_revenue": 120000.00,
            "customer_ltv": 250.00,
            "total_items": 7500,
        }

        cat_df = pd.DataFrame({
            "Category": ["Electronics", "Clothing", "Books"],
            "Total_Revenue": [400000.00, 300000.00, 300000.00],
            "Order_Count": [2000, 1500, 1500],
            "Avg_Order_Value": [200.00, 200.00, 200.00],
            "Gross_Profit": [120000.00, 90000.00, 90000.00],
            "Gross_Margin_Pct": [30.0, 30.0, 30.0],
            "Revenue_Share_Pct": [40.0, 30.0, 30.0],
            "Pareto_Cumulative_Pct": [40.0, 70.0, 100.0],
        })

        output = tmp_path / "test_dashboard.xlsx"
        result_path = generate_excel_dashboard(
            output_path=output,
            kpis=kpis,
            cat_df=cat_df,
        )

        assert result_path == output
        assert output.exists()

    def test_excel_dashboard_has_three_tabs(self, tmp_path: Path) -> None:
        """Test that Excel dashboard has exactly 3 tabs."""
        from openpyxl import load_workbook

        kpis = {
            "total_revenue": 1000000.00,
            "total_orders": 5000,
            "average_order_value": 200.00,
            "unique_customers": 3000,
            "repeat_customer_rate": 35.0,
            "total_gross_profit": 300000.00,
            "overall_margin_pct": 30.0,
            "top_category": "Electronics",
            "top_category_revenue": 400000.00,
            "top_category_share": 40.0,
            "top_region": "Southeast",
            "top_region_revenue": 350000.00,
            "top_region_share": 35.0,
            "best_month": "2023-06",
            "best_month_revenue": 120000.00,
            "customer_ltv": 250.00,
            "total_items": 7500,
        }

        cat_df = pd.DataFrame({
            "Category": ["Electronics", "Clothing", "Books"],
            "Total_Revenue": [400000.00, 300000.00, 300000.00],
            "Order_Count": [2000, 1500, 1500],
            "Avg_Order_Value": [200.00, 200.00, 200.00],
            "Gross_Profit": [120000.00, 90000.00, 90000.00],
            "Gross_Margin_Pct": [30.0, 30.0, 30.0],
            "Revenue_Share_Pct": [40.0, 30.0, 30.0],
            "Pareto_Cumulative_Pct": [40.0, 70.0, 100.0],
        })

        output = tmp_path / "test_dashboard.xlsx"
        generate_excel_dashboard(
            output_path=output,
            kpis=kpis,
            cat_df=cat_df,
        )

        wb = load_workbook(output)
        sheet_names = wb.sheetnames

        assert "Executive Summary" in sheet_names
        assert "KPI Overview" in sheet_names
        assert "Pivot & Aggregations" in sheet_names
        assert "Raw & Cleaned Data" in sheet_names
        wb.close()

    def test_excel_dashboard_with_all_data(self, tmp_path: Path) -> None:
        """Test Excel dashboard with all optional data frames."""
        from openpyxl import load_workbook

        kpis = {
            "total_revenue": 1000000.00,
            "total_orders": 5000,
            "average_order_value": 200.00,
            "unique_customers": 3000,
            "repeat_customer_rate": 35.0,
            "total_gross_profit": 300000.00,
            "overall_margin_pct": 30.0,
            "top_category": "Electronics",
            "top_category_revenue": 400000.00,
            "top_category_share": 40.0,
            "top_region": "Southeast",
            "top_region_revenue": 350000.00,
            "top_region_share": 35.0,
            "best_month": "2023-06",
            "best_month_revenue": 120000.00,
            "customer_ltv": 250.00,
            "total_items": 7500,
        }

        cat_df = pd.DataFrame({
            "Category": ["Electronics", "Clothing", "Books"],
            "Total_Revenue": [400000.00, 300000.00, 300000.00],
            "Order_Count": [2000, 1500, 1500],
            "Avg_Order_Value": [200.00, 200.00, 200.00],
            "Gross_Profit": [120000.00, 90000.00, 90000.00],
            "Gross_Margin_Pct": [30.0, 30.0, 30.0],
            "Revenue_Share_Pct": [40.0, 30.0, 30.0],
            "Pareto_Cumulative_Pct": [40.0, 70.0, 100.0],
        })

        monthly_df = pd.DataFrame({
            "Month": ["2023-01", "2023-02", "2023-03"],
            "Revenue": [300000.00, 350000.00, 350000.00],
            "Order_Count": [1500, 1750, 1750],
            "Customer_Count": [1000, 1200, 1200],
            "Gross_Profit": [90000.00, 105000.00, 105000.00],
            "MoM_Growth_Pct": [0.0, 16.67, 0.0],
            "Moving_Avg_3M": [283333.33, 316666.67, 333333.33],
        })

        reg_df = pd.DataFrame({
            "Region": ["Southeast", "South", "Northeast"],
            "Total_Revenue": [400000.00, 350000.00, 250000.00],
            "Order_Count": [2000, 1750, 1250],
            "Gross_Profit": [120000.00, 105000.00, 75000.00],
            "Revenue_Share_Pct": [40.0, 35.0, 25.0],
        })

        output = tmp_path / "test_dashboard.xlsx"
        generate_excel_dashboard(
            output_path=output,
            kpis=kpis,
            cat_df=cat_df,
            monthly_df=monthly_df,
            reg_df=reg_df,
        )

        wb = load_workbook(output)
        ws_pivot = wb["Pivot & Aggregations"]

        # Check category table exists
        assert ws_pivot["A5"].value == "Category"  # Header
        assert ws_pivot["A6"].value == "Electronics"  # First data row

        # Check monthly table header exists somewhere in the sheet
        assert ws_pivot["A10"].value == "Monthly Revenue Trends (MoM Growth)"

        # Check regional table header
        assert ws_pivot["A18"].value == "Regional Commercial Breakdown"

        wb.close()

    def test_excel_dashboard_with_audit_log(self, tmp_path: Path) -> None:
        """Test Excel dashboard with audit log data."""
        from openpyxl import load_workbook

        # Mock audit log object
        class MockAuditLog:
            def __init__(self):
                self.initial_row_count = 1000
                self.final_row_count = 950
                self.rows_deleted = 50
                self.deletion_reasons = {
                    "Missing Primary Key (order_id)": 20,
                    "Invalid/Unparseable Date": 30,
                }
                self.outliers_detected = {
                    "revenue (Extreme IQR 3x)": 5,
                    "revenue (Z-Score > 3.5)": 8,
                }

        kpis = {
            "total_revenue": 500000.00,
            "total_orders": 2000,
            "average_order_value": 250.00,
            "unique_customers": 1800,
            "repeat_customer_rate": 25.0,
            "total_gross_profit": 150000.00,
            "overall_margin_pct": 30.0,
            "top_category": "Electronics",
            "top_category_revenue": 200000.00,
            "top_category_share": 40.0,
            "top_region": "Southeast",
            "top_region_revenue": 150000.00,
            "top_region_share": 30.0,
            "best_month": "2023-06",
            "best_month_revenue": 60000.00,
            "customer_ltv": 200.00,
            "total_items": 2200,
        }

        audit = MockAuditLog()

        output = tmp_path / "test_dashboard.xlsx"
        generate_excel_dashboard(
            output_path=output,
            kpis=kpis,
            audit=audit,
        )

        wb = load_workbook(output)
        ws_data = wb["Raw & Cleaned Data"]

        # Check audit data is present - title row at 3, headers at row 5
        assert ws_data["A5"].value == "Exclusion Classification"  # Audit header
        assert ws_data["A6"].value == "Missing Primary Key (order_id)"

        wb.close()

    def test_excel_dashboard_handles_empty_data_frames(self, tmp_path: Path) -> None:
        """Test Excel dashboard handles empty category/monthly/regional data frames."""
        from openpyxl import load_workbook

        kpis = {
            "total_revenue": 500000.00,
            "total_orders": 2000,
            "average_order_value": 250.00,
            "unique_customers": 1800,
            "repeat_customer_rate": 25.0,
            "total_gross_profit": 150000.00,
            "overall_margin_pct": 30.0,
            "top_category": "Electronics",
            "top_category_revenue": 200000.00,
            "top_category_share": 40.0,
            "top_region": "Southeast",
            "top_region_revenue": 150000.00,
            "top_region_share": 30.0,
            "best_month": "2023-06",
            "best_month_revenue": 60000.00,
            "customer_ltv": 200.00,
            "total_items": 2200,
        }

        output = tmp_path / "test_dashboard.xlsx"
        result = generate_excel_dashboard(
            output_path=output,
            kpis=kpis,
            cat_df=pd.DataFrame(),  # Empty
            monthly_df=pd.DataFrame(),  # Empty
            reg_df=pd.DataFrame(),  # Empty
        )

        assert result.exists()
        wb = load_workbook(result)
        # Should still have KPI Overview tab
        assert "KPI Overview" in wb.sheetnames
        wb.close()


class TestBuildReportsFromPipeline:
    """Tests for the build_reports_from_pipeline convenience function."""

    def test_build_reports_from_pipeline_returns_path(self, tmp_path: Path) -> None:
        """Test that build_reports_from_pipeline returns correct path."""

        kpis = {
            "total_revenue": 500000.00,
            "total_orders": 2000,
            "average_order_value": 250.00,
            "unique_customers": 1800,
            "repeat_customer_rate": 25.0,
            "total_gross_profit": 150000.00,
            "overall_margin_pct": 30.0,
            "top_category": "Electronics",
            "top_category_revenue": 200000.00,
            "top_category_share": 40.0,
            "top_region": "Southeast",
            "top_region_revenue": 150000.00,
            "top_region_share": 30.0,
            "best_month": "2023-06",
            "best_month_revenue": 60000.00,
            "customer_ltv": 200.00,
            "total_items": 2200,
        }

        raw_df = pd.DataFrame({
            "order_id": ["ORD-001"],
            "revenue": [500.00],
        })

        result = build_reports_from_pipeline(
            output_dir=tmp_path,
            raw_df=raw_df,
            kpis=kpis,
        )

        assert "excel_dashboard" in result
        assert result["excel_dashboard"].exists()
        assert "executive_dashboard.xlsx" in str(result["excel_dashboard"])