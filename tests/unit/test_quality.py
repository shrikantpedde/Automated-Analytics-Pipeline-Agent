"""Unit tests for quality module."""
import pytest
import pandas as pd
import numpy as np


def test_quality_module_imports():
    from src.quality.assertions import run_quality_checks
    from src.quality.validation import validate_schema
    from src.quality.quarantine import quarantine_records
    assert callable(run_quality_checks)
    assert callable(validate_schema)
    assert callable(quarantine_records)


def test_quality_null_rate_check():
    from src.quality.assertions import run_quality_checks
    df = pd.DataFrame({"id": [1, 2, 3], "value": [10, np.nan, 30]})
    result = run_quality_checks(df, "test", {"null_rate_threshold": 0.5})
    assert result["null_rate_check"]["passed"] == True
    assert result["null_rate_check"]["actual_rate"] == 1/6  # 2 null cells out of 6 total cells (3 rows x 2 cols)


def test_quality_pk_uniqueness():
    from src.quality.assertions import run_quality_checks
    df = pd.DataFrame({"id": [1, 2, 2], "value": [10, 20, 30]})
    result = run_quality_checks(df, "test", {"primary_key": "id"})
    assert result["pk_check"]["passed"] == False
    assert result["pk_check"]["duplicate_count"] == 1


def test_quality_fk_referential_integrity():
    from src.quality.assertions import run_quality_checks
    fact = pd.DataFrame({"id": [1, 2, 3], "dim_id": [1, 2, 99]})
    dim = pd.DataFrame({"dim_id": [1, 2], "name": ["a", "b"]})
    result = run_quality_checks(fact, "fact", {"foreign_keys": [{"column": "dim_id", "reference_table": dim, "reference_column": "dim_id"}]})
    assert result["fk_check"]["passed"] == False
    assert result["fk_check"]["orphan_count"] == 1


def test_quality_drift_detection():
    from src.quality.validation import validate_schema
    df = pd.DataFrame({"id": [1, 2], "value": [10, 20], "new_col": ["a", "b"]})
    expected = {"id": "int64", "value": "float64"}
    result = validate_schema(df, expected)
    assert result["drift_detected"] == True
    assert "new_col" in result["new_columns"]


def test_quarantine_failed_records():
    from src.quality.quarantine import quarantine_records
    df = pd.DataFrame({"id": [1, 2, 3], "value": [10, -5, 30]})  # -5 fails non-negative check
    clean, quarantined = quarantine_records(df, [{"column": "value", "rule": "non_negative", "failed_indices": [1]}])
    assert len(clean) == 2
    assert len(quarantined) == 1
    assert quarantined.iloc[0]["value"] == -5