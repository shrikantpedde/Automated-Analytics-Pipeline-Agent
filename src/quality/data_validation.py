"""
Data Quality Validation using Pandera and Great Expectations.

Provides explicit validation schemas for raw data ingestion
and quality quarantine checks.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import pandera as pa
import pandas as pd
from pandas import DataFrame, Series
from pandera import Column, DataFrameSchema, Check

logger = logging.getLogger(__name__)


# ============================================================================
# PANDERA VALIDATION SCHEMAS
# ============================================================================


# Base schema for sales/order data
sales_schema = DataFrameSchema(
    {
        "order_id": Column(str, nullable=False, coerce=True),
        "customer_id": Column(str, nullable=False),
        "product_id": Column(str, nullable=False),
        "amount": Column(float, nullable=False, checks=Check.greater_than_or_equal_to(0)),
        "quantity": Column(int, nullable=False, checks=Check.greater_than_or_equal_to(0)),
        "discount": Column(float, nullable=True, checks=Check.greater_than_or_equal_to(0)),
        "order_date": Column(pd.Timestamp, nullable=False, coerce=True),
    },
    strict=False,
    name="sales_schema",
    ordered=False,
)


# Schema for customer data
customer_schema = DataFrameSchema(
    {
        "customer_id": Column(str, nullable=False),
        "customer_name": Column(str, nullable=False),
        "email": Column(str, nullable=True),
        "phone": Column(str, nullable=True),
        "city": Column(str, nullable=True),
        "state": Column(str, nullable=True),
        "country": Column(str, nullable=True),
        "segment": Column(str, nullable=True),
    },
    name="customer_schema",
)


# Schema for product data
product_schema = DataFrameSchema(
    {
        "product_id": Column(str, nullable=False),
        "product_name": Column(str, nullable=False),
        "product_category": Column(str, nullable=True),
        "product_subcategory": Column(str, nullable=True),
        "product_brand": Column(str, nullable=True),
        "product_cost": Column(float, nullable=True, checks=Check.greater_than_or_equal_to(0)),
        "product_price": Column(float, nullable=True, checks=Check.greater_than_or_equal_to(0)),
    },
    name="product_schema",
)


# ============================================================================
# GREAT EXPECTATIONS INTEGRATION
# ============================================================================


def validate_with_pandera(
    df: DataFrame,
    schema: DataFrameSchema,
    table_name: str = "unknown",
) -> dict[str, Any]:
    """
    Validate a DataFrame against a Pandera schema.

    Args:
        df: DataFrame to validate
        schema: Pandera DataFrameSchema to validate against
        table_name: Name of the table for reporting

    Returns:
        Dictionary with validation results:
        - success: bool
        - errors: list of error messages
        - warnings: list of warning messages
    """
    result = {"success": True, "errors": [], "warnings": []}

    try:
        schema.validate(df, lazy=True)
        logger.info(f"Pandera validation passed for {table_name}")
    except pa.errors.SchemaErrors as e:
        result["success"] = False
        result["errors"] = [str(err) for err in e.schema_errors]
        logger.error(f"Schema validation errors in {table_name}: {result['errors']}")
    except pa.errors.SchemaError as e:
        result["success"] = False
        result["errors"] = [str(e)]
        logger.error(f"Schema validation error in {table_name}: {e}")
    except Exception as e:
        result["success"] = False
        result["errors"] = [f"Unexpected validation error: {str(e)}"]
        logger.exception(f"Unexpected error validating {table_name}")

    return result


def check_null_values(
    df: DataFrame,
    columns: list[str] | None = None,
    threshold: float = 0.05,
) -> dict[str, Any]:
    """
    Check for excessive null values in DataFrames.

    Args:
        df: DataFrame to check
        columns: Specific columns to check (None = all)
        threshold: Maximum allowed null percentage (default 5%)

    Returns:
        Dictionary with null check results
    """
    if columns is None:
        columns = df.columns.tolist()

    results = {"success": True, "null_counts": {}, "violations": []}

    for col in columns:
        if col in df.columns:
            null_pct = df[col].isna().sum() / len(df) * 100
            results["null_counts"][col] = null_pct

            if null_pct > threshold * 100:
                results["success"] = False
                results["violations"].append(
                    f"Column {col} has {null_pct:.2f}% nulls (threshold: {threshold * 100}%)"
                )

    return results


def check_duplicate_keys(
    df: DataFrame,
    key_columns: list[str],
) -> dict[str, Any]:
    """
    Check for duplicate primary keys.

    Args:
        df: DataFrame to check
        key_columns: List of columns forming the primary key

    Returns:
        Dictionary with duplicate check results
    """
    results = {"success": True, "duplicate_count": 0, "duplicate_rows": []}

    if not all(col in df.columns for col in key_columns):
        results["success"] = False
        results["violations"] = [f"Key columns not found: {key_columns}"]
        return results

    duplicates = df[df.duplicated(subset=key_columns, keep=False)]
    result_count = len(duplicates)

    results["duplicate_count"] = result_count

    if result_count > 0:
        results["success"] = False
        results["warnings"] = [f"Found {result_count} rows with duplicate keys"]

        # Store sample duplicate rows
        sample_duplicates = duplicates.head(10).to_dict("records")
        results["duplicate_rows"] = sample_duplicates

    return results


def check_data_types(
    df: DataFrame,
    expected_types: dict[str, str | type],
) -> dict[str, Any]:
    """
    Validate column data types.

    Args:
        df: DataFrame to check
        expected_types: Dict mapping column names to expected types

    Returns:
        Dictionary with type check results
    """
    results = {"success": True, "type_mismatches": []}

    for col, expected_type in expected_types.items():
        if col in df.columns:
            actual_type = df[col].dtype

            # Convert string type hints to types
            if isinstance(expected_type, str):
                if expected_type == "int":
                    expected_type = int
                elif expected_type == "float":
                    expected_type = float
                elif expected_type == "str":
                    expected_type = str
                elif expected_type == "datetime":
                    expected_type = "datetime64[ns]"

            if not pd.api.types.is_dtype_equal(actual_type, expected_type):
                results["success"] = False
                results["type_mismatches"].append({
                    "column": col,
                    "expected": str(expected_type),
                    "actual": str(actual_type),
                })

    return results


def check_range_constraints(
    df: DataFrame,
    column_ranges: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """
    Validate that numeric columns fall within expected ranges.

    Args:
        df: DataFrame to check
        column_ranges: Dict mapping columns to (min, max) tuples

    Returns:
        Dictionary with range check results
    """
    results = {"success": True, "range_violations": []}

    for col, (min_val, max_val) in column_ranges.items():
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            col_min = df[col].min()
            col_max = df[col].max()

            if col_min < min_val or col_max > max_val:
                results["success"] = False
                results["range_violations"].append({
                    "column": col,
                    "expected_range": (min_val, max_val),
                    "actual_range": (col_min, col_max),
                })

    return results


# ============================================================================
# QUARANTINE VALIDATION
# ============================================================================


class QuarantineValidator:
    """
    Validates data for quarantine - identifies records that fail quality checks.
    """

    def __init__(self):
        self.quarantine_records: list[dict[str, Any]] = []

    def validate_row(
        self,
        row: Series,
        row_number: int,
        source_table: str,
    ) -> dict[str, Any] | None:
        """
        Validate a single row and return error details if invalid.

        Args:
            row: Series representing a single row
            row_number: Row number in source
            source_table: Name of source table

        Returns:
            Error dict if invalid, None if valid
        """
        errors = []

        # Check for null primary keys
        for col in ["order_id", "customer_id", "product_id"]:
            if col in row.index:
                if pd.isna(row[col]) or str(row[col]).strip() == "":
                    errors.append(f"Null/empty {col}")

        # Check amount constraints
        if "amount" in row.index:
            if pd.notna(row["amount"]) and float(row["amount"]) < 0:
                errors.append("Negative amount")

        # Check quantity constraints
        if "quantity" in row.index:
            if pd.notna(row["quantity"]) and int(row["quantity"]) < 0:
                errors.append("Negative quantity")

        if errors:
            return {
                "row_number": row_number,
                "source_table": source_table,
                "row_data": row.to_dict(),
                "errors": errors,
                "quarantine_date": datetime.utcnow().isoformat(),
            }

        return None

    def validate_dataframe(
        self,
        df: DataFrame,
        source_table: str,
    ) -> DataFrame:
        """
        Validate entire DataFrame and return only valid records.

        Args:
            df: DataFrame to validate
            source_table: Name of source table

        Returns:
            DataFrame containing only valid records
        """
        valid_indices = []
        invalid_count = 0

        for idx, row in df.iterrows():
            error = self.validate_row(row, idx, source_table)
            if error:
                self.quarantine_records.append(error)
                invalid_count += 1
            else:
                valid_indices.append(idx)

        if invalid_count > 0:
            logger.warning(
                f"Quarantined {invalid_count} invalid records from {source_table}"
            )

        return df.loc[valid_indices].copy()

    def get_quarantine_records(self) -> pd.DataFrame:
        """
        Get all quarantined records.

        Returns:
            DataFrame of quarantined records
        """
        if not self.quarantine_records:
            return pd.DataFrame()

        quarantine_df = pd.DataFrame(self.quarantine_records)
        return quarantine_df

    def save_quarantine_report(self, output_path: str | Path) -> None:
        """
        Save quarantine report to file.

        Args:
            output_path: Path to save the report
        """
        if self.quarantine_records:
            report_df = pd.DataFrame(self.quarantine_records)
            report_df.to_json(output_path, orient="records", indent=2)
            logger.info(f"Saved quarantine report to {output_path}")


# ============================================================================
# GREAT EXPECTATIONS VALIDATION (Optional Dependency)
# ============================================================================


def validate_with_great_expectations(
    df: DataFrame,
    suite_name: str,
    expectations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Validate DataFrame using Great Expectations (optional).

    Args:
        df: DataFrame to validate
        suite_name: Name of the validation suite
        expectations: List of expectation configurations

    Returns:
        Dictionary with validation results
    """
    try:
        import great_expectations as ge
    except ImportError:
        logger.warning(
            "Great Expectations not installed. Skipping GE validation. "
            "Install with: pip install great_expectations"
        )
        return {
            "success": True,
            "warnings": ["GE not installed - validation skipped"],
            "suite": suite_name,
        }

    results = {
        "success": True,
        "suite": suite_name,
        "expectations_passed": 0,
        "expectations_failed": 0,
        "validation_errors": [],
    }

    try:
        # Convert to GE dataframe
        ge_df = ge.from_pandas(df)

        if expectations:
            for exp in expectations:
                expectation_type = exp.get("type")
                column = exp.get("column")
                kwargs = exp.get("kwargs", {})

                try:
                    getattr(ge_df.expect, expectation_type)(column=column, **kwargs)
                except Exception as e:
                    results["validation_errors"].append(str(e))
                    results["success"] = False

        # Get validation result
        validation_result = ge_df.validate()

        results["expectations_passed"] = sum(
            1 for r in validation_result.results if r.success
        ) if hasattr(validation_result, "results") else 0
        results["expectations_failed"] = sum(
            1 for r in validation_result.results if not r.success
        ) if hasattr(validation_result, "results") else 0

        if validation_result.success:
            logger.info(f"GE validation passed for {suite_name}")
        else:
            results["success"] = False
            logger.warning(f"GE validation failed for {suite_name}")

    except Exception as e:
        results["success"] = False
        results["validation_errors"].append(str(e))
        logger.exception(f"GE validation error in {suite_name}")

    return results


# ============================================================================
# COMPOSITE VALIDATION FUNCTION
# ============================================================================


def validate_table(
    df: DataFrame,
    table_name: str,
    schema_type: str = "sales",
) -> dict[str, Any]:
    """
    Run all applicable validations on a table.

    Args:
        df: DataFrame to validate
        table_name: Name of the table
        schema_type: Type of schema (sales, customer, product)

    Returns:
        Dictionary with all validation results
    """
    results = {
        "table_name": table_name,
        "schema_type": schema_type,
        "validations": {},
        "overall_success": True,
    }

    # Select appropriate schema
    schema_map = {
        "sales": sales_schema,
        "customer": customer_schema,
        "product": product_schema,
    }

    schema = schema_map.get(schema_type, sales_schema)

    # Pandera schema validation
    pandera_result = validate_with_pandera(df, schema, table_name)
    results["validations"]["pandera_schema"] = pandera_result

    # Null value checks
    null_result = check_null_values(df, threshold=0.1)
    results["validations"]["null_check"] = null_result

    # Duplicate key checks (if ID column exists)
    if "order_id" in df.columns:
        dup_result = check_duplicate_keys(df, ["order_id"])
        results["validations"]["duplicate_check"] = dup_result

    # Range checks for numeric columns
    range_checks = {}
    if "amount" in df.columns:
        range_checks["amount"] = (-10000000, 10000000)
    if "quantity" in df.columns:
        range_checks["quantity"] = (0, 10000)
    if "discount" in df.columns:
        range_checks["discount"] = (0, 1)

    if range_checks:
        range_result = check_range_constraints(df, range_checks)
        results["validations"]["range_check"] = range_result

    # Determine overall success
    for val_name, val_result in results["validations"].items():
        if val_result.get("success") is False:
            results["overall_success"] = False
            break

    if results["overall_success"]:
        logger.info(f"All validations passed for {table_name}")
    else:
        logger.warning(f"Validation failures detected in {table_name}")

    return results


# ============================================================================
# MAIN EXECUTION
# ============================================================================


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Example usage
    sample_df = pd.DataFrame({
        "order_id": ["O001", "O002", "O003"],
        "customer_id": ["C001", "C002", "C003"],
        "product_id": ["P001", "P002", "P003"],
        "amount": [100.0, 200.0, 150.0],
        "quantity": [1, 2, 3],
        "discount": [0.0, 0.1, 0.05],
        "order_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
    })

    result = validate_table(sample_df, "sales_sample", "sales")
    print(f"Validation result: {result}")