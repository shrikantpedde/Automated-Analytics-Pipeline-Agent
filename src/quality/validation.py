"""Quality validation module for schema drift detection."""
from __future__ import annotations

from typing import Any

import pandas as pd


def validate_schema(
    df: pd.DataFrame,
    expected_schema: dict[str, str]
) -> dict[str, Any]:
    """
    Validate DataFrame schema against expected schema and detect drift.

    Args:
        df: DataFrame to validate
        expected_schema: Dict mapping column name to expected dtype string

    Returns:
        Dict with drift detection results
    """
    actual_columns = set(df.columns)
    expected_columns = set(expected_schema.keys())

    new_columns = actual_columns - expected_columns
    missing_columns = expected_columns - actual_columns

    # Type mismatches
    type_mismatches = {}
    for col in expected_columns & actual_columns:
        expected_type = expected_schema.get(col, "").lower()
        actual_type = str(df[col].dtype).lower()

        # Simple type matching
        type_matches = (
            ("int" in expected_type and "int" in actual_type) or
            ("float" in expected_type and "float" in actual_type) or
            ("str" in expected_type or "object" in expected_type or "string" in expected_type) or
            ("datetime" in expected_type and ("datetime" in actual_type or "date" in actual_type)) or
            ("bool" in expected_type and "bool" in actual_type)
        )

        if not type_matches:
            type_mismatches[col] = {"expected": expected_type, "actual": actual_type}

    drift_detected = bool(new_columns or missing_columns or type_mismatches)

    return {
        "drift_detected": drift_detected,
        "new_columns": list(new_columns),
        "missing_columns": list(missing_columns),
        "type_mismatches": type_mismatches,
        "column_count_change": len(new_columns) - len(missing_columns)
    }


def run_schema_contracts(
    df: pd.DataFrame,
    contracts: list[dict[str, Any]]
) -> dict[str, Any]:
    """
    Run schema contract validations.

    Args:
        df: DataFrame to validate
        contracts: List of contract dicts with keys:
            - column: Column name
            - min_null_rate: Minimum null rate allowed
            - max_null_rate: Maximum null rate allowed
            - min_value: Minimum value for numeric
            - max_value: Maximum value for numeric
            - allowed_values: Set of allowed values for categorical

    Returns:
        Dict with contract validation results
    """
    results = {}

    for contract in contracts:
        col = contract.get("column")
        if col not in df.columns:
            results[col] = {"passed": False, "reason": "Column missing"}
            continue

        issues = []

        # Null rate checks
        null_rate = df[col].isna().mean()
        if "min_null_rate" in contract and null_rate < contract["min_null_rate"]:
            issues.append(f"Null rate {null_rate:.2%} below minimum {contract['min_null_rate']:.2%}")
        if "max_null_rate" in contract and null_rate > contract["max_null_rate"]:
            issues.append(f"Null rate {null_rate:.2%} above maximum {contract['max_null_rate']:.2%}")

        # Value constraints for numeric
        if pd.api.types.is_numeric_dtype(df[col]):
            col_data = df[col].dropna()
            if "min_value" in contract:
                actual_min = col_data.min()
                if actual_min < contract["min_value"]:
                    issues.append(f"Min value {actual_min} below minimum {contract['min_value']}")
            if "max_value" in contract:
                actual_max = col_data.max()
                if actual_max > contract["max_value"]:
                    issues.append(f"Max value {actual_max} above maximum {contract['max_value']}")

        # Allowed values for categorical
        if "allowed_values" in contract:
            allowed = set(contract["allowed_values"])
            actual_values = set(df[col].dropna().unique())
            unexpected = actual_values - allowed
            if unexpected:
                issues.append(f"Unexpected values: {unexpected}")

        results[col] = {
            "passed": len(issues) == 0,
            "issues": issues,
            "null_rate": null_rate
        }

    return results