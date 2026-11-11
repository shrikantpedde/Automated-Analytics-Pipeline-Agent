"""Unit tests for Data Quality validation module."""
import pandas as pd
import pytest
from datetime import datetime, timedelta
from pathlib import Path


def test_dq_validator_imports():
    """Test that DQValidator can be imported."""
    from src.quality.dq_validator import DQValidator
    assert callable(DQValidator)


def test_dq_result_model():
    """Test DQResult Pydantic model."""
    from src.quality.dq_validator import DQResult
    result = DQResult(table_name="test", passed=True, row_count=100)
    assert result.table_name == "test"
    assert result.passed is True
    assert result.row_count == 100


def test_hash_key_validation():
    """Test hash key validation for vault tables."""
    from src.quality.dq_validator import DQValidator

    validator = DQValidator()

    # MD5 hashes are 32 characters - pad to correct length
    df = pd.DataFrame({
        "HK_CUSTOMER": ["HK_CUSTOMER_" + "A" * 32, "HK_CUSTOMER_" + "B" * 32],
        "customer_id": [1, 2],
        "name": ["Alice", "Bob"]
    })

    result = validator.validate_hash_keys(df, "customer", ["HK_CUSTOMER"])

    assert result.passed is True
    assert result.row_count == 2


def test_hash_key_null_detection():
    """Test detection of NULL hash keys."""
    from src.quality.dq_validator import DQValidator

    validator = DQValidator()

    df = pd.DataFrame({
        "HK_CUSTOMER": ["HK_CUSTOMER_" + "A" * 32, None, "HK_CUSTOMER_" + "C" * 32],
        "customer_id": [1, 2, 3]
    })

    result = validator.validate_hash_keys(df, "customer", ["HK_CUSTOMER"])

    assert result.passed is False
    assert result.null_count == 1
    assert len(result.errors) > 0


def test_schema_drift_detection():
    """Test schema drift detection."""
    from src.quality.dq_validator import DQValidator

    validator = DQValidator()

    df = pd.DataFrame({
        "customer_id": [1, 2],
        "name": ["Alice", "Bob"],
        "new_column": ["X", "Y"]
    })

    expected_schema = {"customer_id": "int64", "name": "str"}

    result = validator.validate_schema_drift(df, expected_schema, "customers")

    assert result.passed is False
    assert len(result.details["new_columns"]) > 0


def test_numeric_range_validation():
    """Test numeric range constraint validation."""
    from src.quality.dq_validator import DQValidator, NumericRangeConstraint

    validator = DQValidator()

    df = pd.DataFrame({
        "amount": [100, 200, -50, 300],
        "quantity": [1, 2, 3, 4]
    })

    constraints = [NumericRangeConstraint(column="amount", min_value=0, allow_negative=False)]

    results = validator.validate_numeric_ranges(df, constraints, "orders")

    assert len(results) == 1
    assert results[0].passed is False
    assert any("negative" in e.lower() for e in results[0].errors)


def test_date_validation():
    """Test date constraint validation."""
    from src.quality.dq_validator import DQValidator, DateConstraint

    validator = DQValidator()

    # Use dates - 2020-01-01 in past, and we'll use a date far in future (>=2030)
    df = pd.DataFrame({
        "order_date": pd.to_datetime(["2020-01-01", "2035-06-15"]),
    })

    constraints = [DateConstraint(column="order_date", allow_future=False)]

    results = validator.validate_dates(df, constraints, "orders")

    assert len(results) == 1
    assert results[0].passed is False  # Future date should fail


def test_duckdb_check():
    """Test DuckDB SQL validation checks."""
    from src.quality.dq_validator import DQValidator

    validator = DQValidator()

    df = pd.DataFrame({
        "amount": [100, 200, 300],
        "quantity": [1, 2, 3]
    })

    sql_checks = ["amount < 0", "quantity IS NULL"]

    results = validator.run_duckdb_checks(df, sql_checks, "test_table")

    assert len(results) == 2
    assert results[0].passed is True  # No negative amounts
    assert results[1].passed is True  # No NULL quantities


def test_full_validation_run():
    """Test full validation suite."""
    from src.quality.dq_validator import DQValidator

    validator = DQValidator()

    df = pd.DataFrame({
        "HK_CUSTOMER": ["HK_CUSTOMER_" + "A" * 32, "HK_CUSTOMER_" + "B" * 32],
        "customer_id": [1, 2],
        "amount": [100, 200]
    })

    results = validator.run_full_validation(
        df,
        "customers",
        expected_schema={"HK_CUSTOMER": "str", "customer_id": "int"},
        numeric_constraints=[]
    )

    assert "hash_keys" in results["checks"]
    assert "schema_drift" in results["checks"]


def test_quarantine_directory_created():
    """Test quarantine directory is created."""
    from src.quality.dq_validator import DQValidator
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        validator = DQValidator(quarantine_path=tmpdir)
        assert validator.quarantine_path.exists()


def test_null_hash_quarantines_rows(tmp_path):
    """Test that rows with null hash keys are quarantined."""
    from src.quality.dq_validator import DQValidator

    quarantine_path = tmp_path / "quarantine"
    validator = DQValidator(quarantine_path=str(quarantine_path))

    df = pd.DataFrame({
        "HK_ORDER": ["HK_ORDER_" + "A" * 32, None, "HK_ORDER_" + "C" * 32],
        "order_id": [1, 2, 3]
    })

    result = validator.validate_hash_keys(df, "orders", ["HK_ORDER"])

    assert result.null_count == 1
    # Quarantine files should be created
    quarantine_files = list(quarantine_path.glob("*.parquet"))
    assert len(quarantine_files) > 0