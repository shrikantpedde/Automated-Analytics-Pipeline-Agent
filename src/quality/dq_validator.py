"""Data Quality Validation Engine using Pydantic and DuckDB SQL rules."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from src.quality.logger import get_logger, reset_logger

logger = logging.getLogger(__name__)


# ============================================================================
# PYDANTIC MODELS
# ============================================================================


class DQResult(BaseModel):
    """Result of a data quality check."""

    table_name: str
    passed: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    row_count: int = 0
    null_count: int = 0
    invalid_count: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class HashKeyConstraint(BaseModel):
    """Constraint for hash key validation."""

    column: str
    required: bool = True
    pattern: Optional[str] = None
    min_length: int = 32
    max_length: int = 64


class NumericRangeConstraint(BaseModel):
    """Constraint for numeric range validation."""

    column: str
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allow_negative: bool = True

    @field_validator("column")
    @classmethod
    def validate_column(cls, v: str) -> str:
        if not v:
            raise ValueError("Column name cannot be empty")
        return v


class DateConstraint(BaseModel):
    """Constraint for date/timestamp validation."""

    column: str
    allow_future: bool = False
    allow_past: bool = True
    min_date: Optional[str] = None
    max_date: Optional[str] = None


# ============================================================================
# DQ VALIDATOR CLASS
# ============================================================================


class DQValidator:
    """
    Data Quality Validator with Pydantic models and DuckDB SQL rules.

    Validates:
    - Schema drift detection
    - Null hash key detection
    - Anomaly/range validation
    - Future date detection
    """

    HASH_KEY_PATTERN = re.compile(r"^(HK_|HK_LINK_|HASHDIFF_)[A-Z0-9_]{20,50}$")

    def __init__(
        self,
        duckdb_connection: Optional[duckdb.DuckDBPyConnection] = None,
        quarantine_path: str | Path = "data/quarantine"
    ):
        self.conn = duckdb_connection or duckdb.connect()
        self.quarantine_path = Path(quarantine_path)
        self.quarantine_path.mkdir(parents=True, exist_ok=True)
        self.audit_logger = get_logger()

    def validate_hash_keys(
        self,
        df: pd.DataFrame,
        table_name: str,
        hash_columns: list[str] | None = None
    ) -> DQResult:
        """
        Validate hash keys are present and properly formatted.

        Checks:
        - No NULL values in hash columns
        - No empty strings in hash columns
        - Hash format validation (HK_, HK_LINK_, HASHDIFF_ prefixes)
        """
        if hash_columns is None:
            hash_columns = [c for c in df.columns if c.upper().startswith(("HK_", "HASHDIFF_"))]

        errors = []
        warnings = []
        missing_count = 0
        empty_count = 0
        invalid_format_count = 0

        for col in hash_columns:
            if col not in df.columns:
                warnings.append(f"Hash column '{col}' not found in table")
                continue

            # Check for NULL/empty values
            null_mask = df[col].isna()
            empty_mask = df[col].astype(str).str.strip() == ""
            missing_mask = null_mask | empty_mask

            missing_count += int(missing_mask.sum())

            if missing_mask.any():
                errors.append(f"Column '{col}' has {missing_mask.sum()} NULL/empty values in hash keys")

                # Quarantine these rows
                bad_rows = df[missing_mask].copy()
                if len(bad_rows) > 0:
                    bad_rows["_quarantine_reason"] = f"null_hash_key_{col}"
                    quarantine_file = self.quarantine_path / f"{table_name}_quarantine_{col}.parquet"
                    bad_rows.to_parquet(quarantine_file, index=False)
                    logger.warning(f"Quarantined {len(bad_rows)} rows with null hash in {col}")

            # Check hash format for non-null values
            valid_mask = ~missing_mask
            if valid_mask.any():
                sample_values = df.loc[valid_mask, col].astype(str).head(100)
                invalid_mask = ~sample_values.str.match(self.HASH_KEY_PATTERN)

                if invalid_mask.any():
                    invalid_format_count += int(invalid_mask.sum())
                    if invalid_format_count <= 10:
                        sample_invalid = sample_values[invalid_mask].tolist()
                        errors.append(f"Column '{col}' has invalid hash format: {sample_invalid[:5]}")

        return DQResult(
            table_name=table_name,
            passed=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            row_count=len(df),
            null_count=missing_count,
            invalid_count=invalid_format_count + empty_count,
            details={
                "hash_columns_checked": hash_columns,
                "quarantined_file": str(self.quarantine_path) if missing_count > 0 else None,
            }
        )

    def validate_schema_drift(
        self,
        df: pd.DataFrame,
        expected_schema: dict[str, str],
        table_name: str
    ) -> DQResult:
        """
        Validate DataFrame schema against expected schema.

        Detects:
        - Missing columns
        - New unexpected columns
        - Type mismatches
        """
        actual_columns = set(df.columns)
        expected_columns = set(expected_schema.keys())

        missing_columns = expected_columns - actual_columns
        new_columns = actual_columns - expected_columns

        type_mismatches = {}
        for col in expected_columns & actual_columns:
            expected_type = expected_schema[col].lower()
            actual_type = str(df[col].dtype).lower()

            type_matches = (
                ("int" in expected_type and "int" in actual_type) or
                ("float" in expected_type and ("float" in actual_type or "double" in actual_type)) or
                ("str" in expected_type or "object" in expected_type or "string" in expected_type) or
                ("datetime" in expected_type and ("datetime" in actual_type or "date" in actual_type)) or
                ("bool" in expected_type and "bool" in actual_type)
            )

            if not type_matches:
                type_mismatches[col] = {"expected": expected_type, "actual": actual_type}

        drift_detected = bool(missing_columns or new_columns or type_mismatches)

        return DQResult(
            table_name=table_name,
            passed=not drift_detected,
            warnings=[f"Missing columns: {missing_columns}", f"New columns: {new_columns}"] if drift_detected else [],
            row_count=len(df),
            details={
                "drift_detected": drift_detected,
                "missing_columns": list(missing_columns),
                "new_columns": list(new_columns),
                "type_mismatches": type_mismatches,
            }
        )

    def validate_numeric_ranges(
        self,
        df: pd.DataFrame,
        constraints: list[NumericRangeConstraint],
        table_name: str
    ) -> list[DQResult]:
        """
        Validate numeric columns against range constraints.

        Flags:
        - Negative values where not allowed
        - Values outside defined min/max
        """
        results = []

        for constraint in constraints:
            col = constraint.column

            if col not in df.columns:
                results.append(DQResult(
                    table_name=table_name,
                    passed=True,
                    warnings=[f"Column '{col}' not found"],
                    row_count=0,
                    details={"constraint": constraint.model_dump()}
                ))
                continue

            if not pd.api.types.is_numeric_dtype(df[col]):
                results.append(DQResult(
                    table_name=table_name,
                    passed=False,
                    errors=[f"Column '{col}' is not numeric"],
                    row_count=len(df),
                    details={"constraint": constraint.model_dump()}
                ))
                continue

            violations = []
            col_data = df[col].dropna()

            # Check for negative values
            if not constraint.allow_negative:
                negative_mask = col_data < 0
                negative_count = int(negative_mask.sum())
                if negative_count > 0:
                    violations.append(f"{negative_count} negative values in '{col}'")
                    bad_rows = df[negative_mask].copy()
                    quarantine_file = self.quarantine_path / f"{table_name}_quarantine_{col}_neg.parquet"
                    bad_rows.to_parquet(quarantine_file, index=False)

            # Check min value
            if constraint.min_value is not None:
                below_min = col_data < constraint.min_value
                below_count = int(below_min.sum())
                if below_count > 0:
                    violations.append(f"{below_count} values below min {constraint.min_value} in '{col}'")

            # Check max value
            if constraint.max_value is not None:
                above_max = col_data > constraint.max_value
                above_count = int(above_max.sum())
                if above_count > 0:
                    violations.append(f"{above_count} values above max {constraint.max_value} in '{col}'")

            results.append(DQResult(
                table_name=table_name,
                passed=len(violations) == 0,
                errors=violations,
                row_count=len(df),
                null_count=int(df[col].isna().sum()),
                details={"constraint": constraint.model_dump()}
            ))

        return results

    def validate_dates(
        self,
        df: pd.DataFrame,
        constraints: list[DateConstraint],
        table_name: str
    ) -> list[DQResult]:
        """
        Validate date/timestamp columns against constraints.

        Flags:
        - Future dates when not allowed
        - Dates outside defined ranges
        """
        from datetime import date

        results = []
        now = datetime.now()

        for constraint in constraints:
            col = constraint.column

            if col not in df.columns:
                results.append(DQResult(
                    table_name=table_name,
                    passed=True,
                    warnings=[f"Date column '{col}' not found"],
                    row_count=0,
                    details={"constraint": constraint.model_dump()}
                ))
                continue

            if not pd.api.types.is_datetime64_any_dtype(df[col]):
                results.append(DQResult(
                    table_name=table_name,
                    passed=False,
                    errors=[f"Column '{col}' is not datetime type"],
                    row_count=len(df),
                    details={"constraint": constraint.model_dump()}
                ))
                continue

            violations = []
            col_data = df[col].dropna()

            # Check for future dates
            if not constraint.allow_future:
                # Use date for comparison to avoid timezone issues
                today = date.today()
                future_mask = col_data.dt.date > today
                future_count = int(future_mask.sum())
                if future_count > 0:
                    violations.append(f"{future_count} future dates in '{col}'")

            # Check date range
            if constraint.min_date is not None:
                min_dt = datetime.fromisoformat(constraint.min_date)
                before_min = col_data < min_dt
                before_count = int(before_min.sum())
                if before_count > 0:
                    violations.append(f"{before_count} dates before {constraint.min_date} in '{col}'")

            if constraint.max_date is not None:
                max_dt = datetime.fromisoformat(constraint.max_date)
                after_max = col_data > max_dt
                after_count = int(after_max.sum())
                if after_count > 0:
                    violations.append(f"{after_count} dates after {constraint.max_date} in '{col}'")

            results.append(DQResult(
                table_name=table_name,
                passed=len(violations) == 0,
                errors=violations,
                row_count=len(df),
                null_count=int(df[col].isna().sum()),
                details={"constraint": constraint.model_dump()}
            ))

        return results

    def run_duckdb_checks(
        self,
        df: pd.DataFrame,
        sql_checks: list[str],
        table_name: str
    ) -> list[DQResult]:
        """
        Run validation checks using DuckDB SQL.

        Args:
            df: DataFrame to validate
            sql_checks: List of SQL check expressions (e.g., "amount < 0", "customer_id IS NULL")
            table_name: Name of the table for reference

        Returns:
            List of DQResult objects for each check
        """
        results = []

        # Register DataFrame for DuckDB querying
        self.conn.register(f"dq_check_{table_name}", df)

        for sql_check in sql_checks:
            try:
                # Build the query to count violations (rows where condition is TRUE)
                check_type = "null" if "IS NULL" in sql_check.upper() else "range"
                if ">" in sql_check or "<" in sql_check:
                    check_type = "range"
                if sql_check.upper().startswith("NOT "):
                    check_type = "boolean"

                query = f"""
                    SELECT SUM(CASE WHEN {sql_check} THEN 1 ELSE 0 END) as violation_count
                    FROM dq_check_{table_name}
                """

                row = self.conn.execute(query).fetchone()
                violation_count = int(row[0]) if row else 0

                passed = violation_count == 0

                result_obj = DQResult(
                    table_name=table_name,
                    passed=passed,
                    row_count=len(df),
                    details={
                        "sql_check": sql_check,
                        "violation_count": violation_count,
                        "pct_violated": violation_count / len(df) if len(df) > 0 else 0.0,
                        "check_type": check_type,
                    }
                )

                if not passed:
                    result_obj.errors = [f"SQL check '{sql_check}' failed: {violation_count} violations"]

                results.append(result_obj)

            except Exception as e:
                results.append(DQResult(
                    table_name=table_name,
                    passed=False,
                    errors=[f"SQL check failed: {str(e)}"],
                    row_count=len(df),
                    details={"sql_check": sql_check}
                ))

        # Unregister
        try:
            self.conn.unregister(f"dq_check_{table_name}")
        except Exception:
            pass

        return results

    def run_full_validation(
        self,
        df: pd.DataFrame,
        table_name: str,
        expected_schema: dict[str, str] | None = None,
        hash_columns: list[str] | None = None,
        numeric_constraints: list[NumericRangeConstraint] | None = None,
        date_constraints: list[DateConstraint] | None = None,
        sql_checks: list[str] | None = None
    ) -> dict[str, Any]:
        """
        Run comprehensive data quality validation.

        Returns summary dict with all check results.
        """
        all_results = {
            "table_name": table_name,
            "checks": {},
            "overall_passed": True,
            "total_rows": len(df),
        }

        # 1. Hash key validation
        hash_result = self.validate_hash_keys(df, table_name, hash_columns)
        all_results["checks"]["hash_keys"] = hash_result.model_dump()
        if not hash_result.passed:
            all_results["overall_passed"] = False
            self.audit_logger.record_dq_check(
                table_name, len(df), hash_result.null_count,
                schema_drift=False, details=hash_result.model_dump()
            )

        # 2. Schema drift detection
        if expected_schema:
            schema_result = self.validate_schema_drift(df, expected_schema, table_name)
            all_results["checks"]["schema_drift"] = schema_result.model_dump()
            if not schema_result.passed:
                all_results["overall_passed"] = False

        # 3. Numeric range validation
        if numeric_constraints:
            range_results = self.validate_numeric_ranges(df, numeric_constraints, table_name)
            all_results["checks"]["numeric_ranges"] = [r.model_dump() for r in range_results]
            for r in range_results:
                if not r.passed:
                    all_results["overall_passed"] = False

        # 4. Date validation
        if date_constraints:
            date_results = self.validate_dates(df, date_constraints, table_name)
            all_results["checks"]["dates"] = [r.model_dump() for r in date_results]
            for r in date_results:
                if not r.passed:
                    all_results["overall_passed"] = False

        # 5. SQL checks
        if sql_checks:
            sql_results = self.run_duckdb_checks(df, sql_checks, table_name)
            all_results["checks"]["sql_checks"] = [r.model_dump() for r in sql_results]
            for r in sql_results:
                if not r.passed:
                    all_results["overall_passed"] = False

        return all_results


def create_default_hash_constraints() -> list[HashKeyConstraint]:
    """Create default constraints for common hash key patterns."""
    return [
        HashKeyConstraint(column="hk_customer_id"),
        HashKeyConstraint(column="hk_order_id"),
        HashKeyConstraint(column="hk_product_id"),
        HashKeyConstraint(column="hk_store_id"),
        HashKeyConstraint(column="HK_CUSTOMER"),
        HashKeyConstraint(column="HK_ORDER"),
        HashKeyConstraint(column="HK_PRODUCT"),
        HashKeyConstraint(column="HK_LINK_CUSTOMER_ORDER"),
    ]


def create_common_numeric_constraints() -> list[NumericRangeConstraint]:
    """Create constraints for common numeric columns."""
    return [
        NumericRangeConstraint(column="amount", min_value=0),
        NumericRangeConstraint(column="price", min_value=0),
        NumericRangeConstraint(column="cost", min_value=0),
        NumericRangeConstraint(column="quantity", min_value=0),
        NumericRangeConstraint(column="revenue", min_value=0),
        NumericRangeConstraint(column="profit", allow_negative=True),
    ]


def create_default_date_constraints() -> list[DateConstraint]:
    """Create default date constraints."""
    return [
        DateConstraint(column="order_date", allow_future=False),
        DateConstraint(column="ship_date", allow_future=True),
        DateConstraint(column="delivery_date", allow_future=True),
        DateConstraint(column="created_at", allow_future=True),
        DateConstraint(column="updated_at", allow_future=True),
    ]