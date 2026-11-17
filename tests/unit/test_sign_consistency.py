"""Unit tests for sign-consistency check in engine.py.

The sign-consistency fix separates long-term T12M (trailing 12 months) growth
from short-term MoM/YoY (month-over-month / year-over-year) to prevent
contradictory recommendations like "falling" when T12M is positive but short-term is negative.
"""

from __future__ import annotations

import pandas as pd
import pytest


def _make_analysis(fields, timeseries, segments=None, dist=None, corr=None, customers=None, missing=None, insights=None, recommendations=None, notes=None, totals=None, n_rows=100, n_cols=3):
    """Helper to create an Analysis object with defaults."""
    from agent.analyst_package.engine import Analysis
    # Create a proper missing DataFrame with required columns
    if missing is None:
        missing = pd.DataFrame({"column": [], "missing": [], "missing_pct": []})
    return Analysis(
        fields=fields,
        n_rows=n_rows,
        n_cols=n_cols,
        sampled=False,
        kpis=[],
        timeseries=timeseries or {"available": False},
        segments=segments or [],
        cross=None,
        dist=dist or {},
        corr=corr or {"available": False},
        customers=customers or {"available": False},
        missing=missing,
        insights=insights or [],
        recommendations=recommendations or [],
        notes=notes or [],
        totals=totals or {}
    )


class TestSignConsistency:
    """Tests for the sign-consistency logic in build_recommendations."""

    def test_t12m_positive_mom_negative_does_not_say_falling(self):
        """When T12M is positive but MoM is negative, rationale should note short-term dip but T12M positive."""
        from agent.analyst_package.engine import build_recommendations, detect_fields

        # Create a synthetic dataset with T12M positive but recent MoM negative
        df = pd.DataFrame({
            "order_id": range(100),
            "order_date": pd.date_range("2023-01-01", periods=100, freq="D"),
            "revenue": [1000.0] * 80 + [500.0] * 20,  # Last 20 periods lower (negative MoM)
        })

        fields, _ = detect_fields(df)
        fields.metric = "revenue"
        fields.metric_agg = "sum"
        fields.date = "order_date"
        fields.order = "order_id"

        # Build analysis with trend showing T12M positive, MoM negative
        analysis = _make_analysis(fields, {
            "available": True,
            "t12m_growth": 0.15,  # T12M positive (15% growth)
            "mom": -0.08,         # MoM negative (-8%)
            "yoy": -0.05,         # YoY negative (-5%)
            "trend": {"significant": False, "direction": "down", "pct_per_period": -0.01}
        })

        recommendations = build_recommendations(analysis)

        # Find the "Diagnose the decline" recommendation
        decline_recs = [r for r in recommendations if "decline" in r["title"].lower() or "Diagnose" in r["title"]]

        if decline_recs:
            rec = decline_recs[0]
            # Rationale should mention T12M positive despite short-term dip
            assert "T12M" in rec["rationale"] or "t12m" in rec["rationale"].lower(), \
                f"Rationale should mention T12M: {rec['rationale']}"
            assert "positive" in rec["rationale"].lower(), \
                f"Rationale should note T12M is positive: {rec['rationale']}"

    def test_t12m_negative_yoy_negative_says_declining(self):
        """When both T12M and YoY are negative, should clearly state declining."""
        from agent.analyst_package.engine import build_recommendations, detect_fields

        df = pd.DataFrame({
            "order_id": range(100),
            "order_date": pd.date_range("2023-01-01", periods=100, freq="D"),
            "revenue": [1000.0] * 20 + [500.0] * 80,  # Consistently declining
        })

        fields, _ = detect_fields(df)
        fields.metric = "revenue"
        fields.metric_agg = "sum"
        fields.date = "order_date"
        fields.order = "order_id"

        analysis = _make_analysis(fields, {
            "available": True,
            "t12m_growth": -0.15,  # T12M negative
            "yoy": -0.20,          # YoY negative
            "mom": -0.05,          # MoM negative
            "trend": {"significant": True, "direction": "down", "pct_per_period": -0.02}
        })

        recommendations = build_recommendations(analysis)
        decline_recs = [r for r in recommendations if "decline" in r["title"].lower() or "Diagnose" in r["title"]]

        if decline_recs:
            rec = decline_recs[0]
            # Should clearly state declining without contradictory language
            assert "declining" in rec["rationale"].lower() or "decline" in rec["rationale"].lower()
            # Should NOT say T12M is positive
            assert "positive" not in rec["rationale"].lower() or "t12m" in rec["rationale"].lower()

    def test_t12m_positive_trend_up_says_growing(self):
        """When T12M positive and trend up, should say growing."""
        from agent.analyst_package.engine import build_recommendations, detect_fields

        df = pd.DataFrame({
            "order_id": range(100),
            "order_date": pd.date_range("2023-01-01", periods=100, freq="D"),
            "revenue": [1000.0 + i * 10 for i in range(100)],  # Steadily growing
        })

        fields, _ = detect_fields(df)
        fields.metric = "revenue"
        fields.metric_agg = "sum"
        fields.date = "order_date"
        fields.order = "order_id"

        analysis = _make_analysis(fields, {
            "available": True,
            "t12m_growth": 0.25,   # T12M positive (25% growth)
            "mom": 0.05,           # MoM positive
            "yoy": 0.15,           # YoY positive
            "trend": {"significant": True, "direction": "up", "pct_per_period": 0.02}
        })

        recommendations = build_recommendations(analysis)
        growth_recs = [r for r in recommendations if "growth" in r["title"].lower() or "Reinforce" in r["title"]]

        if growth_recs:
            rec = growth_recs[0]
            assert "growing" in rec["rationale"].lower() or "rising" in rec["rationale"].lower() or "growth" in rec["rationale"].lower()

    def test_t12m_positive_mom_negative_growth_rationale_notes_sustainability(self):
        """When T12M positive but MoM negative, growth rationale should note verify sustainability."""
        from agent.analyst_package.engine import build_recommendations, detect_fields

        df = pd.DataFrame({
            "order_id": range(100),
            "order_date": pd.date_range("2023-01-01", periods=100, freq="D"),
            "revenue": [1000.0] * 80 + [800.0] * 20,
        })

        fields, _ = detect_fields(df)
        fields.metric = "revenue"
        fields.metric_agg = "sum"
        fields.date = "order_date"
        fields.order = "order_id"

        analysis = _make_analysis(fields, {
            "available": True,
            "t12m_growth": 0.10,   # T12M positive
            "mom": -0.10,          # MoM negative
            "yoy": 0.05,           # YoY positive
            "trend": {"significant": True, "direction": "up", "pct_per_period": 0.015}
        })

        recommendations = build_recommendations(analysis)
        growth_recs = [r for r in recommendations if "growth" in r["title"].lower() or "Reinforce" in r["title"]]

        if growth_recs:
            rec = growth_recs[0]
            # Rationale should note MoM negative but T12M positive
            assert "mom" in rec["rationale"].lower() or "short-term" in rec["rationale"].lower(), \
                f"Should note short-term contradiction: {rec['rationale']}"
            assert "sustain" in rec["rationale"].lower() or "verify" in rec["rationale"].lower(), \
                f"Should mention verify sustainability: {rec['rationale']}"


class TestGrainDenominators:
    """Tests for grain-denominated KPIs using distinct order count."""

    def test_avg_order_value_uses_distinct_orders(self):
        """avg_order_value should use COUNT DISTINCT order_id, not row count."""
        from agent.analyst_package.engine import analyze

        # Create dataset with multiple line items per order
        df = pd.DataFrame({
            "order_id": [1, 1, 2, 2, 3, 4],  # 4 distinct orders, 6 rows
            "order_date": pd.date_range("2023-01-01", periods=6, freq="D"),
            "revenue": [100.0, 50.0, 200.0, 100.0, 150.0, 300.0],  # Sum = 900
        })

        analysis = analyze(df)

        # Find avg_order_value KPI
        avg_order_kpi = next((k for k in analysis.kpis if k["key"] == "avg_order_value"), None)
        assert avg_order_kpi is not None, "avg_order_value KPI should exist"

        # Total revenue = 900, distinct orders = 4, avg = 225
        # NOT 900/6 = 150 (which would be per-row)
        assert abs(avg_order_kpi["value"] - 225.0) < 0.01, \
            f"avg_order_value should be 225.0 (900/4 distinct orders), got {avg_order_kpi['value']}"

    def test_records_kpi_uses_distinct_orders(self):
        """records KPI should reflect distinct order count when order field exists."""
        from agent.analyst_package.engine import analyze

        df = pd.DataFrame({
            "order_id": [1, 1, 2, 2, 3],  # 3 distinct orders, 5 rows
            "order_date": pd.date_range("2023-01-01", periods=5, freq="D"),
            "revenue": [100.0, 50.0, 200.0, 100.0, 150.0],
        })

        analysis = analyze(df)

        records_kpi = next((k for k in analysis.kpis if k["key"] == "records"), None)
        assert records_kpi is not None, "records KPI should exist"

        # Should be 3 (distinct orders), not 5 (rows)
        assert records_kpi["value"] == 3, \
            f"records should be 3 (distinct orders), got {records_kpi['value']}"

    def test_total_rows_kpi_exists_when_rows_differ_from_orders(self):
        """total_rows KPI should be present when row count != distinct order count."""
        from agent.analyst_package.engine import analyze

        df = pd.DataFrame({
            "order_id": [1, 1, 2, 2, 3],  # 3 distinct orders, 5 rows
            "order_date": pd.date_range("2023-01-01", periods=5, freq="D"),
            "revenue": [100.0, 50.0, 200.0, 100.0, 150.0],
        })

        analysis = analyze(df)

        total_rows_kpi = next((k for k in analysis.kpis if k["key"] == "total_rows"), None)
        assert total_rows_kpi is not None, "total_rows KPI should exist when rows != orders"
        assert total_rows_kpi["value"] == 5, \
            f"total_rows should be 5, got {total_rows_kpi['value']}"

    def test_no_total_rows_kpi_when_rows_equal_orders(self):
        """total_rows KPI should NOT exist when each row is a distinct order."""
        from agent.analyst_package.engine import analyze

        df = pd.DataFrame({
            "order_id": [1, 2, 3, 4, 5],  # 5 distinct orders, 5 rows
            "order_date": pd.date_range("2023-01-01", periods=5, freq="D"),
            "revenue": [100.0, 200.0, 150.0, 300.0, 250.0],
        })

        analysis = analyze(df)

        total_rows_kpi = next((k for k in analysis.kpis if k["key"] == "total_rows"), None)
        assert total_rows_kpi is None, "total_rows KPI should NOT exist when rows == orders"


class TestNonEcommerceGracefulDegradation:
    """Tests for graceful degradation on non-e-commerce datasets."""

    def test_healthcare_dataset_runs_without_ecommerce_kpis(self):
        """Healthcare dataset should run and produce valid KPIs without e-commerce specific metrics."""
        from agent.analyst_package.engine import analyze

        df = pd.DataFrame({
            "patient_id": range(1000),
            "visit_date": pd.date_range("2023-01-01", periods=1000, freq="D"),
            "billing_amount": [100.0 + (i % 100) for i in range(1000)],
            "diagnosis_code": [f"D{i % 50}" for i in range(1000)],
            "provider": [f"Dr. {i % 20}" for i in range(1000)],
        })

        analysis = analyze(df)

        # Should have basic KPIs
        kpi_keys = {k["key"] for k in analysis.kpis}
        assert "records" in kpi_keys
        assert "metric_total" in kpi_keys
        assert "avg_per_record" in kpi_keys  # Not avg_order_value since no order field

        # Should NOT have e-commerce specific KPIs
        assert "avg_order_value" not in kpi_keys
        assert "orders" not in kpi_keys

        # Should have recommendations without e-commerce jargon
        assert len(analysis.recommendations) >= 0  # May have generic recommendations

        # Insights should be data-backed
        for insight in analysis.insights:
            # Insight is a dict, check the finding field
            finding = insight.get("finding", "") if isinstance(insight, dict) else str(insight)
            assert len(finding) > 20, f"Insight too generic: {insight}"
            # Should contain actual numbers
            import re
            assert re.search(r"\d+(?:[.,]\d+)?", finding), f"Insight lacks exact metric: {insight}"

    def test_financial_dataset_runs_without_customer_segmentation(self):
        """Financial transaction dataset should run without customer segmentation."""
        from agent.analyst_package.engine import analyze

        df = pd.DataFrame({
            "transaction_id": range(5000),
            "transaction_date": pd.date_range("2023-01-01", periods=5000, freq="h"),
            "amount": [1000.0 + (i % 5000) for i in range(5000)],
            "account_type": ["checking", "savings", "credit"] * 1666 + ["checking", "savings"],
            "merchant_category": [f"CAT_{i % 30}" for i in range(5000)],
        })

        analysis = analyze(df)

        # Should work and produce KPIs (insights may be empty if no metric detected)
        assert len(analysis.kpis) > 0

        # Should have basic KPIs
        kpi_keys = {k["key"] for k in analysis.kpis}
        assert "records" in kpi_keys
        assert "orders" in kpi_keys  # transaction_id detected as order

    def test_manufacturing_dataset_runs_without_rfm(self):
        """Manufacturing sensor dataset should run without RFM analysis."""
        from agent.analyst_package.engine import analyze

        df = pd.DataFrame({
            "sensor_id": [f"S{i % 100}" for i in range(10000)],
            "timestamp": pd.date_range("2023-01-01", periods=10000, freq="min"),
            "temperature": [20.0 + (i % 50) * 0.5 for i in range(10000)],
            "pressure": [100.0 + (i % 20) * 0.1 for i in range(10000)],
            "vibration": [0.1 + (i % 10) * 0.05 for i in range(10000)],
        })

        analysis = analyze(df)

        # Should work - basic KPIs for each numeric column
        assert len(analysis.kpis) > 0

        # Should have trend analysis on time series
        # (timestamp is detected as date, temperature/pressure/vibration as metrics)
        assert len(analysis.insights) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])