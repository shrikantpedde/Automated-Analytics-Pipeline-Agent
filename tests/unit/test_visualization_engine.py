"""Tests for the visualization_engine module.

Tests for:
- Seaborn matplotlib styling with corporate colors
- 300 DPI output for PDF/DOCX embedding
- Plotly HTML output generation
- Modern dark/light palette toggle
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.visualization.visualization_engine import (
    SeabornVisualizer,
    PlotlyHTMLGenerator,
    fmt_currency,
    fmt_compact,
    fmt_pct,
    DPI,
    SLATE_BLUE,
    DEEP_TEAL,
)


class TestFormattingUtilities:
    """Tests for formatting utility functions."""

    def test_fmt_currency_basic(self) -> None:
        """Test currency formatting."""
        assert fmt_currency(1250000.50) == "$1,250,000.50"
        assert fmt_currency(45000) == "$45,000.00"
        assert fmt_currency(99.99) == "$99.99"
        assert fmt_currency(0) == "$0.00"

    def test_fmt_currency_negative(self) -> None:
        """Test negative currency formatting."""
        # Format is -$1,500.50 (prefix before sign)
        assert fmt_currency(-1500.50) == "-$1,500.50"

    def test_fmt_currency_none(self) -> None:
        """Test None handling in currency formatting."""
        assert fmt_currency(None) == "$0.00"

    def test_fmt_currency_nan(self) -> None:
        """Test NaN handling in currency formatting."""
        assert fmt_currency(float("nan")) == "$0.00"

    def test_fmt_compact_basic(self) -> None:
        """Test compact number formatting."""
        assert fmt_compact(1250000) == "$1.25M"
        assert fmt_compact(45000) == "$45.0K"
        assert fmt_compact(500) == "$500"

    def test_fmt_pct_basic(self) -> None:
        """Test percentage formatting."""
        assert fmt_pct(12.345) == "12.3%"
        assert fmt_pct(12.345, with_sign=True) == "+12.3%"

    def test_fmt_pct_negative(self) -> None:
        """Test negative percentage formatting."""
        assert fmt_pct(-5.0) == "-5.0%"
        assert fmt_pct(-5.0, with_sign=True) == "-5.0%"


class TestSeabornVisualizer:
    """Tests for SeabornVisualizer class."""

    def test_init_creates_output_dir(self, tmp_path: Path) -> None:
        """Test that initializer creates output directory."""
        viz = SeabornVisualizer(tmp_path / "charts")
        assert viz.output_dir.exists()
        assert viz.dpi == DPI

    def test_init_custom_settings(self, tmp_path: Path) -> None:
        """Test custom DPI and dark mode settings."""
        viz = SeabornVisualizer(tmp_path, dpi=150, dark_mode=True)
        assert viz.dpi == 150
        assert viz.dark_mode is True

    def test_plot_top_categories_returns_path(self, tmp_path: Path) -> None:
        """Test that plot_top_categories returns valid Path."""
        viz = SeabornVisualizer(tmp_path)
        df = pd.DataFrame({
            "Category": ["A", "B", "C"],
            "Total_Revenue": [100000, 200000, 300000],
            "Revenue_Share_Pct": [16.67, 33.33, 50.0],
        })

        result = viz.plot_top_categories(df, title="Test Categories")

        assert isinstance(result, Path)
        assert result.exists()
        assert result.suffix == ".png"

    def test_plot_monthly_trend_returns_path(self, tmp_path: Path) -> None:
        """Test that plot_monthly_trend returns valid Path."""
        viz = SeabornVisualizer(tmp_path)
        df = pd.DataFrame({
            "Month": ["2023-01", "2023-02", "2023-03"],
            "Revenue": [100000, 110000, 121000],
        })

        result = viz.plot_monthly_trend(df, title="Test Trend")

        assert isinstance(result, Path)
        assert result.exists()
        assert result.suffix == ".png"

    def test_plot_regional_distribution_returns_path(self, tmp_path: Path) -> None:
        """Test regional distribution chart generation."""
        viz = SeabornVisualizer(tmp_path)
        df = pd.DataFrame({
            "Region": ["North", "South", "East"],
            "Total_Revenue": [400000, 300000, 300000],
            "Revenue_Share_Pct": [40.0, 30.0, 30.0],
        })

        result = viz.plot_regional_distribution(df, title="Test Regions")

        assert isinstance(result, Path)
        assert result.exists()

    def test_plot_kpi_scorecards_returns_path(self, tmp_path: Path) -> None:
        """Test KPI scorecard generation."""
        viz = SeabornVisualizer(tmp_path)

        kpis = {
            "total_revenue": 1000000.0,
            "total_orders": 5000,
            "average_order_value": 200.0,
            "unique_customers": 1000,
            "repeat_customer_rate": 35.0,
            "total_items": 7500,
            "overall_margin_pct": 30.0,
            "customer_ltv": 250.0,
        }

        result = viz.plot_kpi_scorecards(kpis, title="Test KPIs")

        assert isinstance(result, Path)
        assert result.exists()


class TestPlotlyHTMLGenerator:
    """Tests for Plotly HTML dashboard generation."""

    def test_init_creates_output_dir(self, tmp_path: Path) -> None:
        """Test that initializer creates output directory."""
        gen = PlotlyHTMLGenerator(tmp_path)
        assert gen.output_dir.exists()

    def test_generate_dashboard_creates_file(self, tmp_path: Path) -> None:
        """Test that dashboard generation creates HTML file."""
        gen = PlotlyHTMLGenerator(tmp_path)

        kpis = {
            "total_revenue": 1000000.0,
            "total_orders": 5000,
            "average_order_value": 200.0,
            "unique_customers": 1000,
            "repeat_customer_rate": 35.0,
            "total_gross_profit": 300000.0,
            "overall_margin_pct": 30.0,
            "top_category": "Electronics",
            "top_category_revenue": 400000.0,
            "top_category_share": 40.0,
            "top_region": "Southeast",
            "top_region_revenue": 350000.0,
            "top_region_share": 35.0,
            "best_month": "2023-06",
            "best_month_revenue": 120000.0,
            "customer_ltv": 250.0,
            "min_date": "2023-01-01",
            "max_date": "2023-12-31",
        }

        cat_df = pd.DataFrame({
            "Category": ["Electronics", "Clothing", "Books"],
            "Total_Revenue": [400000.0, 300000.0, 300000.0],
            "Revenue_Share_Pct": [40.0, 30.0, 30.0],
        })

        monthly_df = pd.DataFrame({
            "Month": ["2023-01", "2023-02", "2023-03"],
            "Revenue": [300000.0, 350000.0, 350000.0],
            "Moving_Avg_3M": [300000.0, 325000.0, 333333.0],
        })

        reg_df = pd.DataFrame({
            "Region": ["Southeast", "South", "Northeast"],
            "Total_Revenue": [400000.0, 350000.0, 250000.0],
        })

        corr_df = pd.DataFrame({
            "revenue": [1.0, 0.5, 0.3],
            "cogs": [0.5, 1.0, 0.4],
            "gross_profit": [0.6, 0.5, 1.0],
        }, index=["revenue", "cogs", "gross_profit"])

        result = gen.generate_dashboard(
            kpis=kpis,
            cat_df=cat_df,
            monthly_df=monthly_df,
            reg_df=reg_df,
            corr_df=corr_df,
            title="Test Dashboard",
        )

        assert isinstance(result, Path)
        assert result.exists()
        assert result.suffix == ".html"
        assert "plotly" in result.read_text().lower()


class TestDPIVerification:
    """Tests for DPI verification functionality."""

    def test_visualizer_dpi_setting(self, tmp_path: Path) -> None:
        """Test that visualizer respects DPI setting."""
        viz = SeabornVisualizer(tmp_path, dpi=300)
        assert viz.dpi == 300

    def test_visualizer_custom_dpi(self, tmp_path: Path) -> None:
        """Test custom DPI for special requirements."""
        viz = SeabornVisualizer(tmp_path, dpi=150)
        assert viz.dpi == 150


class TestCorporateColors:
    """Tests for corporate color constants."""

    def test_slate_blue_definition(self) -> None:
        """Verify primary blue color."""
        assert SLATE_BLUE == "#1E3A8A"

    def test_deep_teal_definition(self) -> None:
        """Verify deep teal accent color."""
        assert DEEP_TEAL == "#0D5C75"


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_dataframe_handling(self, tmp_path: Path) -> None:
        """Test handling of empty DataFrames."""
        viz = SeabornVisualizer(tmp_path)
        df = pd.DataFrame(columns=["Category", "Total_Revenue", "Revenue_Share_Pct"])

        # Empty dataframe should still create file (just with minimal content)
        result = viz.plot_top_categories(df)
        assert result.exists()

    def test_single_category(self, tmp_path: Path) -> None:
        """Test handling of single category."""
        viz = SeabornVisualizer(tmp_path)
        df = pd.DataFrame({
            "Category": ["Only"],
            "Total_Revenue": [100000.0],
            "Revenue_Share_Pct": [100.0],
        })

        result = viz.plot_top_categories(df)
        assert result.exists()

    def test_large_dataset_handling(self, tmp_path: Path) -> None:
        """Test handling of large category datasets."""
        viz = SeabornVisualizer(tmp_path)
        n = 50
        df = pd.DataFrame({
            "Category": [f"Cat_{i}" for i in range(n)],
            "Total_Revenue": [100000.0 + i * 1000 for i in range(n)],
            "Revenue_Share_Pct": [100.0 / n] * n,
        })

        result = viz.plot_top_categories(df, top_n=20)
        assert result.exists()

    def test_missing_columns_handling(self, tmp_path: Path) -> None:
        """Test handling when expected columns are missing - returns empty chart."""
        viz = SeabornVisualizer(tmp_path)
        df = pd.DataFrame({
            "Category": ["A", "B"],
            "Revenue": [100000.0, 200000.0],  # Wrong column name (should be Total_Revenue)
        })

        # Should handle gracefully and produce a chart with no data message
        result = viz.plot_top_categories(df)
        assert result.exists()