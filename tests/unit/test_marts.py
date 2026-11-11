"""Unit tests for data mart modules."""
import pytest
import pandas as pd
from pathlib import Path
import tempfile


def test_marts_module_imports():
    from src.marts import CategoryRevenueMart, ProfitabilityMart, RFMMart
    assert callable(CategoryRevenueMart)
    assert callable(ProfitabilityMart)
    assert callable(RFMMart)


def test_category_revenue_mart():
    from src.marts import CategoryRevenueMart

    df = pd.DataFrame({
        "category": ["A", "B", "A", "B", "C"],
        "amount": [100, 200, 150, 250, 300],
        "quantity": [1, 2, 3, 4, 5],
        "order_id": [1, 2, 3, 4, 5],
        "order_date": pd.date_range("2024-01-01", periods=5),
        "region": ["North", "South", "East", "West", "North"],
    })

    mart = CategoryRevenueMart()
    results = mart.build_from_sales(df)

    assert "dim_category_revenue" in results
    assert "fct_monthly_revenue" in results
    assert "fct_regional_revenue" in results


def test_profitability_mart():
    from src.marts import ProfitabilityMart

    df = pd.DataFrame({
        "product": ["P1", "P2", "P1", "P2"],
        "amount": [100, 200, 150, 250],
        "cost": [60, 120, 90, 150],
        "quantity": [1, 2, 3, 4],
        "region": ["North", "South", "East", "West"],
        "order_id": [1, 2, 3, 4],
        "category": "Electronics",
    })

    mart = ProfitabilityMart()
    results = mart.build_from_sales(df)

    assert "fct_product_profitability" in results or len(results) > 0


def test_rfm_mart():
    from src.marts import RFMMart

    df = pd.DataFrame({
        "customer_id": [1, 1, 2, 2, 3, 1, 4],
        "order_date": pd.to_datetime([
            "2024-01-01", "2024-01-15", "2024-01-05", "2024-01-20",
            "2024-01-10", "2024-02-01", "2024-01-25"
        ]),
        "amount": [100, 150, 200, 250, 300, 180, 400],
    })

    mart = RFMMart()
    rfm_df = mart.build_from_orders(df)

    assert len(rfm_df) == 4  # 4 unique customers
    assert "r_score" in rfm_df.columns
    assert "f_score" in rfm_df.columns
    assert "m_score" in rfm_df.columns
    assert "rfm_segment" in rfm_df.columns


def test_rfm_get_top_customers():
    from src.marts import RFMMart

    df = pd.DataFrame({
        "customer_id": [1] * 10 + [2] * 5 + [3] * 3,
        "amount": [100] * 10 + [200] * 5 + [500] * 3,
        "order_date": pd.to_datetime(pd.date_range("2024-01-01", periods=18)),
    })

    mart = RFMMart()
    rfm_df = mart.build_from_orders(df)
    top = mart.get_top_customers(rfm_df, top_n=2)

    assert len(top) == 2