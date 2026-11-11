"""Unit tests for Power BI connector module."""
import pandas as pd
import pytest
from pathlib import Path


def test_powerbi_connector_imports():
    """Test that PowerBIConnector can be imported."""
    from src.powerbi.powerbi_connector import PowerBIConnector
    assert callable(PowerBIConnector)


def test_generate_dax_snippets():
    """Test DAX snippet generation."""
    from src.powerbi.powerbi_connector import generate_dax_snippets

    dax_snippets = generate_dax_snippets()

    assert "Total Revenue" in dax_snippets
    assert "YoY Growth %" in dax_snippets
    assert "Churn Rate" in dax_snippets
    assert "Order Count" in dax_snippets
    assert "Average Order Value" in dax_snippets


def test_powerbi_connector_initialization(tmp_path):
    """Test PowerBIConnector initialization."""
    from src.powerbi.powerbi_connector import PowerBIConnector

    connector = PowerBIConnector(
        gold_path=str(tmp_path / "gold"),
        output_dir=str(tmp_path / "output")
    )

    assert connector.gold_path.exists()
    assert connector.output_dir.exists()


def test_identify_star_tables():
    """Test identification of fact and dimension tables."""
    from src.powerbi.powerbi_connector import PowerBIConnector

    connector = PowerBIConnector()

    tables = {
        "sales": pd.DataFrame({"id": [1, 2], "amount": [100, 200]}),
        "orders": pd.DataFrame({"id": [1, 2], "customer_id": [1, 2]}),
        "customers": pd.DataFrame({"id": [1, 2], "name": ["A", "B"]}),
        "products": pd.DataFrame({"id": [1, 2], "price": [10, 20]}),
    }

    roles = connector.identify_star_tables(tables)

    assert "sales" in roles["facts"] or "orders" in roles["facts"]
    assert "customers" in roles["dimensions"] or "products" in roles["dimensions"]


def test_generate_power_query_m_code():
    """Test Power Query M-code generation."""
    from src.powerbi.powerbi_connector import PowerBIConnector

    connector = PowerBIConnector()

    m_code = connector.generate_power_query_m_code(
        table_name="fact_sales",
        file_path="data/gold/fact_sales.parquet",
        columns=["order_id", "customer_id", "amount"]
    )

    assert "Power Query M-Code" in m_code
    assert "fact_sales" in m_code


def test_export_model_schema(tmp_path):
    """Test model schema export."""
    from src.powerbi.powerbi_connector import PowerBIConnector

    connector = PowerBIConnector(output_dir=str(tmp_path / "output"))

    tables = {
        "sales": pd.DataFrame({"id": [1, 2], "amount": [100, 200]}),
        "customers": pd.DataFrame({"id": [1, 2], "name": ["A", "B"]}),
    }

    schema = connector.export_model_schema(tables)

    assert schema["dataset_name"] == "DataPilot_Analytics"
    assert "tables" in schema
    assert "sales" in schema["tables"]


def test_dax_measure_content():
    """Test that DAX measures have correct content."""
    from src.powerbi.powerbi_connector import generate_dax_snippets

    snippets = generate_dax_snippets()

    # Verify Total Revenue has SUM function
    assert "SUM" in snippets["Total Revenue"]

    # Verify Order Count uses COUNTROWS
    assert "COUNTROWS" in snippets["Order Count"]

    # Verify Average Order Value uses DIVIDE
    assert "DIVIDE" in snippets["Average Order Value"]


def test_powerbi_module_init():
    """Test powerbi module can be imported via src.powerbi."""
    from src.powerbi import PowerBIConnector, generate_power_query
    assert callable(PowerBIConnector)
    assert callable(generate_power_query)