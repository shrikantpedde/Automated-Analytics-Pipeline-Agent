"""Unit tests for transformation module."""
import pytest
import pandas as pd
import numpy as np


def test_transformation_module_imports():
    from src.etl.transformation import transform_dataframe
    assert callable(transform_dataframe)


def test_transform_trim_and_normalize():
    from src.etl.transformation import transform_dataframe
    df = pd.DataFrame({"name": ["  Alice  ", "Bob", "  "], "value": [1, 2, 3]})
    cleaned, audit = transform_dataframe(df, "test", {})
    # Check values - last one should be NA
    assert cleaned["name"].iloc[0] == "Alice"
    assert cleaned["name"].iloc[1] == "Bob"
    assert pd.isna(cleaned["name"].iloc[2])
    assert any(a["operation"] == "normalize_text" for a in audit["actions"])


def test_transform_currency_parsing():
    from src.etl.transformation import transform_dataframe
    df = pd.DataFrame({"price": ["$1,234.56", "€ 1.234,56", "£1,234.56"]})
    cleaned, audit = transform_dataframe(df, "test", {})
    # Nullable float dtype
    assert str(cleaned["price"].dtype).startswith("Float") or cleaned["price"].dtype in ("float64", "float32")
    assert abs(cleaned["price"].iloc[0] - 1234.56) < 0.01


def test_transform_date_parsing():
    from src.etl.transformation import transform_dataframe
    df = pd.DataFrame({"date": ["2024-01-15", "01/15/2024", "15.01.2024"]})
    cleaned, audit = transform_dataframe(df, "test", {})
    assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])
    assert all(cleaned["date"].dt.date == pd.Timestamp("2024-01-15").date())


def test_transform_deduplication():
    from src.etl.transformation import transform_dataframe
    df = pd.DataFrame({"id": [1, 2, 2], "value": [10, 20, 20]})
    cleaned, audit = transform_dataframe(df, "test", {})
    assert len(cleaned) == 2
    assert any(a["operation"] == "remove_exact_duplicates" for a in audit["actions"])


def test_transform_empty_rows_removed():
    from src.etl.transformation import transform_dataframe
    df = pd.DataFrame({"a": [1, np.nan, 3], "b": [np.nan, np.nan, np.nan]})
    cleaned, audit = transform_dataframe(df, "test", {})
    assert len(cleaned) == 2  # middle row all NaN removed
    assert any(a["operation"] == "drop_empty_rows" for a in audit["actions"])