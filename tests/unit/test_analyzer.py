"""Tests for the analyzer module - Advanced analytical metrics engine.

Tests for:
- MoM/YoY Growth Rate calculations
- Margin Analysis (gross, contribution, net)
- Freight Cost Ratio & Location Dispersion Analysis
- ROI Metrics for Strategic Initiatives
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.marts.legacy_analyzer import (
    AnalyticsEngine,
    RFMResult,
    DeliveryVarianceResult,
    MarginAnalysis,
    CategoryProfitability,
    ROIAnalysisResult,
)


class TestMoMYearOverYearGrowth:
    """Tests for growth rate calculations."""

    def test_mom_yoy_basic_calculation(self) -> None:
        """Test basic MoM and YoY growth calculations."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "month": ["2023-01", "2023-02", "2023-03"] + [f"2023-{i:02d}" for i in range(4, 14)] + ["2024-01"],
            "gmv": [100000.0] + [110000.0] * 12 + [130000.0],
            "orders": [1000] * 14,
        })

        result = engine.calculate_growth_rates(df)

        # MoM growth from 100k to 110k = 10%
        assert result["mom_revenue_growth_pct"].iloc[1] == pytest.approx(10.0, rel=0.01)

    def test_mom_growth_zero_base(self) -> None:
        """Test MoM growth when previous month is zero."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "month": ["2023-01", "2023-02"],
            "gmv": [0, 100000],
            "orders": [0, 1000],
        })

        result = engine.calculate_growth_rates(df)

        # Should return 0 when previous is 0
        assert result["mom_revenue_growth_pct"].iloc[1] == 0.0

    def test_growth_rates_insufficient_data(self) -> None:
        """Test YoY returns 0 with insufficient data."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "month": ["2023-01", "2023-02"],
            "gmv": [100000.0, 110000.0],
            "orders": [1000, 1100],
        })

        result = engine.calculate_growth_rates(df)

        # YoY cannot be calculated with < 13 months
        assert result["yoy_revenue_growth_pct"].iloc[-1] == 0.0


class TestMarginAnalysis:
    """Tests for margin and profitability analysis."""

    def test_margin_analysis_basic(self) -> None:
        """Test basic margin analysis calculation."""
        engine = AnalyticsEngine()
        cat_df = pd.DataFrame({
            "Category": ["Electronics", "Clothing"],
            "Total_Revenue": [400000.0, 300000.0],
            "Gross_Profit": [120000.0, 90000.0],
            "Order_Count": [2000, 1500],
            "Freight_Cost": [40000.0, 30000.0],
        })

        df, analyses = engine.calculate_margin_analysis(cat_df)

        # Check gross margin
        assert df["gross_margin_pct"].iloc[0] == 30.0
        assert df["gross_margin_pct"].iloc[1] == 30.0

        # Check freight drag
        assert df["freight_drag_pct"].iloc[0] == 10.0

        # Verify MarginAnalysis objects
        assert len(analyses) == 2
        assert analyses[0].category == "Electronics"
        assert analyses[0].gross_margin_pct == 30.0

    def test_margin_analysis_with_defaults(self) -> None:
        """Test margin analysis uses default freight when not provided."""
        engine = AnalyticsEngine()
        cat_df = pd.DataFrame({
            "Category": ["Electronics"],
            "Total_Revenue": [100000.0],
            "Gross_Profit": [30000.0],
            "Order_Count": [100],
        })

        df, analyses = engine.calculate_margin_analysis(cat_df)

        # Freight defaults to 10% of revenue
        assert df["freight_drag_pct"].iloc[0] == 10.0

    def test_category_profitability_ranking(self) -> None:
        """Test that categories are ranked by net margin after freight."""
        engine = AnalyticsEngine()
        # LowCost: (90000 - 30000) / 300000 = 20% net after freight
        # HighCost: (40000 - 10000) / 100000 = 30% net after freight
        # MediumCost: (60000 - 20000) / 200000 = 20% net after freight
        cat_df = pd.DataFrame({
            "Category": ["HighCost", "LowCost", "MediumCost"],
            "Total_Revenue": [100000.0, 300000.0, 200000.0],
            "Gross_Profit": [40000.0, 90000.0, 60000.0],
            "Order_Count": [1000, 1500, 1200],
        })

        df, _ = engine.analyze_category_profitability(cat_df)

        # Check that margin_rank column exists and is numeric
        assert "margin_rank" in df.columns
        # HighCost (30% margin after freight) should have rank 1
        high_cost_row = df[df["Category"] == "HighCost"].iloc[0]
        assert high_cost_row["margin_rank"] == 1


class TestFreightCostAnalysis:
    """Tests for freight cost ratio and location dispersion analysis."""

    def test_freight_drag_ratio_calculation(self) -> None:
        """Test freight drag ratio is calculated correctly."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "region": ["North", "South", "East"],
            "revenue": [100000.0, 200000.0, 300000.0],
            "freight_value": [5000.0, 10000.0, 15000.0],
            "cogs": [60000.0, 120000.0, 180000.0],
            "order_id": [1, 2, 3],
        })

        result = engine.analyze_freight_costs(df)

        # Total freight = 30000, Total revenue = 600000
        # Freight drag = 30000/600000 = 5%
        assert result["freight_drag_pct"] == pytest.approx(5.0, rel=0.01)

    def test_freight_analysis_with_regions(self) -> None:
        """Test regional freight cost analysis."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "region": ["North", "South", "South"],
            "revenue": [100000.0, 200000.0, 300000.0],
            "freight_value": [5000.0, 10000.0, 15000.0],
            "order_id": [1, 2, 3],
        })

        result = engine.analyze_freight_costs(df, region_col="region")

        assert "regional_freight_analysis" in result
        regional = result["regional_freight_analysis"]
        assert len(regional) == 2  # North and South


class TestROIMetrics:
    """Tests for ROI and financial metrics calculations."""

    def test_ltv_cac_ratio(self) -> None:
        """Test LTV:CAC ratio calculation."""
        engine = AnalyticsEngine()

        metrics = engine.calculate_roi_metrics(
            ltv=150.0,
            cac=50.0,
            gross_profit=30000.0,
            total_revenue=100000.0,
            total_orders=5000,
            marketing_spend=None,
        )

        # LTV:CAC = 150/50 = 3.0
        assert metrics["ltv_cac_ratio"] == pytest.approx(3.0, rel=0.01)

    def test_roas_calculation(self) -> None:
        """Test Return on Ad Spend calculation."""
        engine = AnalyticsEngine()

        metrics = engine.calculate_roi_metrics(
            ltv=150.0,
            cac=50.0,
            gross_profit=30000.0,
            total_revenue=100000.0,
            total_orders=5000,
            marketing_spend=5000.0,
        )

        # ROAS = (GP - Spend) / Spend = (30000 - 5000) / 5000 = 5.0
        assert metrics["roas"] == pytest.approx(5.0, rel=0.01)

    def test_initiative_roi_analysis(self) -> None:
        """Test ROI calculation for strategic initiatives."""
        engine = AnalyticsEngine()

        initiatives = [
            {
                "name": "Supply Chain Optimization",
                "description": "Regional fulfillment hubs",
                "investment": 100000.0,
                "benefit": 150000.0,
                "risk": "High",
                "feasibility": "High",
                "timeline": 3,
            },
            {
                "name": "Category Bundling",
                "description": "Pair high-margin SKUs",
                "investment": 50000.0,
                "benefit": 75000.0,
                "risk": "Medium",
                "feasibility": "Medium",
                "timeline": 1,
            },
        ]

        results = engine.calculate_initiative_roi(initiatives, baseline_revenue=500000.0)

        assert len(results) == 2
        assert results[0].initiative_name == "Supply Chain Optimization"
        assert results[0].roi_pct == pytest.approx(50.0, rel=0.01)  # (150k-100k)/100k

    def test_profitability_metrics(self) -> None:
        """Test gross profit margin calculation."""
        engine = AnalyticsEngine()

        metrics = engine.calculate_roi_metrics(
            ltv=150.0,
            cac=50.0,
            gross_profit=30000.0,
            total_revenue=100000.0,
            total_orders=5000,
        )

        # Gross margin = 30000/100000 = 30%
        assert metrics["gross_profit_margin"] == pytest.approx(30.0, rel=0.01)


class TestGrowthDiagnostics:
    """Tests for growth performance diagnostics."""

    def test_growth_diagnostics_above_target(self) -> None:
        """Test diagnostics when growth meets targets."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "month": [f"2023-{i:02d}" for i in range(1, 14)],
            "gmv": [100000.0] + [110000.0] * 12,
            "orders": [1000] * 13,
            "mom_revenue_growth_pct": [0.0] + [10.0] * 12,
            "yoy_revenue_growth_pct": [0.0] * 12 + [10.0],
        })

        result = engine.diagnose_growth_performance(df)

        assert result["current_mom_growth"] == pytest.approx(10.0, rel=0.01)
        assert result["trend_direction"] == "Positive"

    def test_growth_diagnostics_below_target(self) -> None:
        """Test diagnostics when growth is below targets."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "month": [f"2023-{i:02d}" for i in range(1, 14)],
            "gmv": [100000.0] * 13,
            "orders": [1000] * 13,
            "mom_revenue_growth_pct": [0.0] * 13,
            "yoy_revenue_growth_pct": [0.0] * 13,
        })

        result = engine.diagnose_growth_performance(df, mo_target=5.0, yoy_target=10.0)

        assert result["mom_vs_target"] == "Below Target"
        assert result["yoy_vs_target"] == "Below Target"


class TestRFMCalculation:
    """Tests for RFM segmentation."""

    def test_rfm_basic_calculation(self) -> None:
        """Test RFM score calculation."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "customer_id": ["C1", "C1", "C2", "C3", "C3", "C4"],
            "order_purchase_timestamp": pd.to_datetime([
                "2023-01-01", "2023-01-15", "2023-01-10", "2023-01-05", "2023-01-20", "2023-01-12"
            ]),
            "gmv": [100.0, 200.0, 500.0, 300.0, 400.0, 150.0],
        })

        rfm_df, summary = engine.calculate_rfm(df)

        assert len(rfm_df) == 4  # 4 unique customers
        assert summary.customer_count == 4
        assert "High-Value" in summary.segment_counts

    def test_rfm_empty_dataframe(self) -> None:
        """Test RFM handles empty DataFrame."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "customer_id": [],
            "order_purchase_timestamp": [],
            "gmv": [],
        })

        rfm_df, summary = engine.calculate_rfm(df)

        assert len(rfm_df) == 0
        assert summary.customer_count == 0


class TestDeliveryVariance:
    """Tests for delivery performance variance analysis."""

    def test_delivery_variance_basic(self) -> None:
        """Test delivery variance calculation."""
        engine = AnalyticsEngine()
        df = pd.DataFrame({
            "order_id": ["O1", "O2", "O3"],
            "order_delivered_customer_date": pd.to_datetime([
                "2023-01-10 12:00:00", "2023-01-12 12:00:00", "2023-01-08 12:00:00"
            ]),
            "order_estimated_delivery_date": pd.to_datetime([
                "2023-01-11 12:00:00", "2023-01-10 12:00:00", "2023-01-15 12:00:00"
            ]),
            "order_purchase_timestamp": pd.to_datetime([
                "2023-01-01 00:00:00", "2023-01-02 00:00:00", "2023-01-03 00:00:00"
            ]),
        })

        result_df, summary = engine.calculate_delivery_variance(df)

        # All 3 orders delivered
        assert summary.total_delivered_orders == 3
        assert summary.late_orders == 1  # O1 is 1 day late
        assert summary.early_orders == 2  # O2 and O3 are early

    def test_delivery_variance_bottlenecks(self) -> None:
        """Test identification of delivery bottlenecks by route."""
        engine = AnalyticsEngine()
        # Create 25 orders across multiple days to meet minimum threshold
        dates = pd.date_range("2023-01-01 00:00:00", periods=25, freq="D")
        df = pd.DataFrame({
            "order_id": [f"O{i}" for i in range(25)],
            "order_delivered_customer_date": dates,
            "order_estimated_delivery_date": dates + pd.Timedelta(days=1),  # All 1 day late
            "order_purchase_timestamp": pd.date_range("2023-01-01 00:00:00", periods=25, freq="D"),
            "seller_state": ["CA"] * 15 + ["TX"] * 10,
        })

        result_df, summary = engine.calculate_delivery_variance(
            df, route_col="seller_state"
        )

        assert len(summary.bottleneck_routes) > 0
        # Both CA and TX should be in bottlenecks with late_rate > 0
        routes = [b["route"] for b in summary.bottleneck_routes]
        assert "CA" in routes or "TX" in routes


class TestMarginAnalysisDataclass:
    """Tests for MarginAnalysis dataclass structure."""

    def test_margin_analysis_creation(self) -> None:
        """Test MarginAnalysis instantiation."""
        analysis = MarginAnalysis(
            category="Test",
            total_revenue=100000.0,
            total_gross_profit=30000.0,
            gross_margin_pct=30.0,
            contribution_margin=25000.0,
            contribution_margin_pct=25.0,
            freight_cost=10000.0,
            freight_drag_ratio=0.1,
            freight_drag_pct=10.0,
            net_profit=20000.0,
            net_margin_pct=20.0,
        )

        assert analysis.category == "Test"
        assert analysis.gross_margin_pct == 30.0
        assert analysis.freight_drag_pct == 10.0


class TestROIAnalysisDataclass:
    """Tests for ROIAnalysisResult dataclass structure."""

    def test_roi_analysis_creation(self) -> None:
        """Test ROIAnalysisResult instantiation."""
        result = ROIAnalysisResult(
            initiative_name="Test Initiative",
            description="Test Description",
            expected_investment=10000.0,
            projected_benefit=15000.0,
            roi_pct=50.0,
            payback_period_months=6.0,
            risk_level="Medium",
            feasibility="High",
        )

        assert result.initiative_name == "Test Initiative"
        assert result.roi_pct == 50.0
        assert result.risk_level == "Medium"


class TestAnalyticsEngineInitialization:
    """Tests for AnalyticsEngine initialization and configuration."""

    def test_default_z_score_threshold(self) -> None:
        """Test default Z-score threshold is 3.5."""
        engine = AnalyticsEngine()
        assert engine.z_score_threshold == 3.5

    def test_custom_z_score_threshold(self) -> None:
        """Test custom Z-score threshold."""
        engine = AnalyticsEngine(z_score_threshold=4.0)
        assert engine.z_score_threshold == 4.0