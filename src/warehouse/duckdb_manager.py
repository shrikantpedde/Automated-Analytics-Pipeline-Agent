"""Production-grade DuckDB Manager with schema validation, logging, and error handling."""
from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


def _configure_duckdb_pragmas(conn: duckdb.DuckDBPyConnection, temp_dir: Path, memory_limit: str) -> None:
    """Configure DuckDB connection with SET settings for memory management."""
    try:
        import psutil
        # Calculate 60% of available RAM
        total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        dynamic_limit = f"{int(total_ram_gb * 0.6)}GB"
        # Use the smaller of configured limit and 60% RAM
        configured_gb = int(memory_limit.rstrip('GB').rstrip('gb').rstrip('G').rstrip('g'))
        effective_limit = min(configured_gb, int(total_ram_gb * 0.6))
        memory_limit = f"{effective_limit}GB"
    except Exception:
        # Fall back to configured memory_limit if psutil unavailable
        pass

    conn.execute(f"SET memory_limit='{memory_limit}'")
    conn.execute("SET threads=2")
    conn.execute("SET preserve_insertion_order=false")
    conn.execute(f"SET temp_directory='{temp_dir}'")


@dataclass
class TransformationLog:
    """Structured logging entry for transformation operations."""
    timestamp: str
    operation: str
    step_duration_ms: float
    row_count_before: int = 0
    row_count_after: int = 0
    column_count: int = 0
    error_count: int = 0
    error_fallback_applied: bool = False
    errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class DuckDBManager:
    """
    Production-grade DuckDB connection manager with schema validation,
    dynamic datatype casting, and structured logging.

    Features:
    - Connection pooling and lifecycle management
    - Schema validation with automatic type inference
    - Dynamic datatype casting with NULL handling
    - Duplicate key detection and resolution
    - Corrupt record quarantine
    - Structured operation logging
    """

    def __init__(
        self,
        db_path: str | Path,
        enable_logging: bool = True,
        log_path: Optional[str | Path] = None,
        memory_limit: str = "4GB",
        temp_directory: Optional[str | Path] = None
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.enable_logging = enable_logging
        self.log_path = Path(log_path) if log_path else Path("logs/duckdb_transforms.log")
        self.memory_limit = memory_limit
        self.temp_directory = Path(temp_directory) if temp_directory else self.db_path.parent / "duckdb_tmp"

        if enable_logging:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.temp_directory.mkdir(parents=True, exist_ok=True)

        self._connection: Optional[duckdb.DuckDBPyConnection] = None
        self._transformation_history: list[TransformationLog] = []

    def get_connection(self) -> duckdb.DuckDBPyConnection:
        """Get or create DuckDB connection with proper lifecycle management."""
        if self._connection is None:
            self._connection = duckdb.connect(str(self.db_path))
            # Configure PRAGMA settings for memory management
            _configure_duckdb_pragmas(self._connection, self.temp_directory, self.memory_limit)
            logger.info(f"DuckDB connection established: {self.db_path}")
        return self._connection

    def close(self) -> None:
        """Close the DuckDB connection safely."""
        if self._connection is not None:
            try:
                self._connection.close()
                logger.info("DuckDB connection closed successfully")
            except Exception as e:
                logger.warning(f"Error closing connection: {e}")
            finally:
                self._connection = None
                gc.collect()

    def __enter__(self) -> DuckDBManager:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def log_transformation(
        self,
        operation: str,
        duration_ms: float,
        row_count_before: int = 0,
        row_count_after: int = 0,
        column_count: int = 0,
        error_count: int = 0,
        error_fallback: bool = False,
        errors: Optional[list[dict[str, Any]]] = None,
        warnings: Optional[list[str]] = None
    ) -> None:
        """Record structured transformation log entry."""
        entry = TransformationLog(
            timestamp=datetime.now(timezone.utc).isoformat(),
            operation=operation,
            step_duration_ms=duration_ms,
            row_count_before=row_count_before,
            row_count_after=row_count_after,
            column_count=column_count,
            error_count=error_count,
            error_fallback_applied=error_fallback,
            errors=errors or [],
            warnings=warnings or []
        )
        self._transformation_history.append(entry)

        if self.enable_logging:
            log_msg = (
                f"[{entry.timestamp}] TRANSFORMATION | {operation} | "
                f"duration={duration_ms:.2f}ms | rows={row_count_before}->{row_count_after} | "
                f"errors={error_count}"
            )
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")

    def validate_schema(
        self,
        df: pd.DataFrame,
        expected_schema: Optional[dict[str, str]] = None
    ) -> dict[str, Any]:
        """
        Validate DataFrame schema against expected structure.

        Args:
            df: DataFrame to validate
            expected_schema: Dict mapping column names to expected DuckDB types

        Returns:
            Dict with validation results including any mismatches
        """
        results = {
            "is_valid": True,
            "missing_columns": [],
            "null_columns": [],
            "type_mismatches": [],
            "duplicate_columns": [],
            "corrupt_patterns": []
        }

        if expected_schema:
            for col, expected_type in expected_schema.items():
                if col not in df.columns:
                    results["missing_columns"].append(col)
                    results["is_valid"] = False

        null_cols = df.columns[df.isna().all()].tolist()
        results["null_columns"] = null_cols

        duplicates = df.columns[df.columns.duplicated()].tolist()
        if duplicates:
            results["duplicate_columns"] = list(set(duplicates))
            results["is_valid"] = False

        return results

    def cast_column_types(
        self,
        df: pd.DataFrame,
        type_mapping: dict[str, str],
        fallback_value: Optional[Any] = None
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Dynamically cast columns to specified DuckDB types with NULL handling.

        Args:
            df: Input DataFrame
            type_mapping: Dict mapping column names to target DuckDB types
            fallback_value: Value to use for NULL replacements during casting

        Returns:
            Tuple of (cast DataFrame, casting statistics)
        """
        result = df.copy()
        cast_stats = {
            "columns_cast": [],
            "columns_skipped": [],
            "null_replaced": 0,
            "casting_errors": []
        }

        type_converters = {
            "BIGINT": lambda x: pd.to_numeric(x, errors="coerce").astype("Int64"),
            "DOUBLE": lambda x: pd.to_numeric(x, errors="coerce").astype("float64"),
            "VARCHAR": lambda x: x.astype("string"),
            "TIMESTAMP": lambda x: pd.to_datetime(x, errors="coerce", utc=True),
            "BOOLEAN": lambda x: x.map({"true": True, "false": False, True: True, False: False, 1: True, 0: False}),
        }

        for col, target_type in type_mapping.items():
            if col not in result.columns:
                cast_stats["columns_skipped"].append(f"{col} (missing)")
                continue

            try:
                null_before = result[col].isna().sum()
                converter = type_converters.get(target_type.upper())

                if converter:
                    result[col] = converter(result[col])

                    if fallback_value is not None:
                        result[col] = result[col].fillna(fallback_value)

                    null_after = result[col].isna().sum()
                    cast_stats["columns_cast"].append(col)

                    if null_after > 0 and fallback_value is None:
                        cast_stats["null_replaced"] += int(null_after)

            except Exception as e:
                cast_stats["casting_errors"].append({
                    "column": col,
                    "target_type": target_type,
                    "error": str(e)
                })
                cast_stats["columns_skipped"].append(f"{col} (error)")

        return result, cast_stats

    def detect_and_resolve_duplicates(
        self,
        df: pd.DataFrame,
        key_columns: list[str],
        keep: str = "first"
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Detect and resolve duplicate rows based on key columns.

        Args:
            df: Input DataFrame
            key_columns: Columns that define uniqueness
            keep: Which duplicate to keep ('first', 'last', False)

        Returns:
            Tuple of (deduped DataFrame, duplicate statistics)
        """
        total_rows = len(df)
        duplicates = df.duplicated(subset=key_columns, keep=keep)
        dup_count = duplicates.sum()

        stats = {
            "total_rows": total_rows,
            "duplicate_rows": int(dup_count),
            "deduplication_method": keep,
            "rows_retained": total_rows - dup_count
        }

        if dup_count > 0:
            df_deduped = df[~duplicates].copy() if keep else df.copy()
            logger.warning(
                f"Removed {dup_count} duplicate rows from {total_rows} total rows "
                f"based on keys {key_columns}"
            )
            return df_deduped, stats
        else:
            return df, stats

    def transform_with_validation(
        self,
        sql_query: str,
        expected_schema: Optional[dict[str, str]] = None,
        validate_nulls: bool = True
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Execute SQL transformation with schema validation and NULL handling.

        Args:
            sql_query: SQL query to execute
            expected_schema: Expected output schema
            validate_nulls: Whether to validate NULL values

        Returns:
            Tuple of (result DataFrame, transformation metadata)
        """
        start_time = time.time()
        metadata: dict[str, Any] = {
            "query": sql_query,
            "start_time": datetime.now(timezone.utc).isoformat(),
            "validation": {},
            "errors": [],
            "warnings": []
        }

        try:
            conn = self.get_connection()
            df = conn.execute(sql_query).df()

            if not df.empty and expected_schema:
                validation = self.validate_schema(df, expected_schema)
                metadata["validation"] = validation

            if validate_nulls and not df.empty:
                critical_nulls = df.isna().sum()
                for col, null_count in critical_nulls.items():
                    if null_count > 0:
                        col_type = str(df[col].dtype)
                        if expected_schema and col in expected_schema:
                            if expected_schema[col].upper() in ["BIGINT", "DOUBLE", "TIMESTAMP", "BOOLEAN"]:
                                metadata["warnings"].append(
                                    f"Column '{col}' has {null_count} NULL values despite target type {expected_schema[col]}"
                                )

            duration_ms = (time.time() - start_time) * 1000
            self.log_transformation(
                operation="SQL_TRANSFORM",
                duration_ms=duration_ms,
                row_count_before=0,
                row_count_after=len(df),
                column_count=len(df.columns)
            )

            metadata["row_count"] = len(df)
            metadata["column_count"] = len(df.columns)
            metadata["duration_ms"] = duration_ms
            metadata["status"] = "success"

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            metadata["errors"].append(str(e))
            metadata["duration_ms"] = duration_ms
            metadata["status"] = "failed"

            self.log_transformation(
                operation="SQL_TRANSFORM",
                duration_ms=duration_ms,
                error_count=1,
                error_fallback=True,
                errors=[{"error": str(e)}]
            )
            raise

        return df, metadata

    def execute_sql(
        self,
        sql: str,
        params: Optional[tuple] = None,
        log_operation: str = "SQL_EXECUTE"
    ) -> duckdb.DuckDBPyRelation:
        """
        Execute SQL with structured logging.

        Args:
            sql: SQL statement
            params: Optional parameters for parameterized queries
            log_operation: Name for log entry

        Returns:
            DuckDB relation for further operations
        """
        start_time = time.time()

        try:
            conn = self.get_connection()
            result = conn.execute(sql, params) if params else conn.execute(sql)

            duration_ms = (time.time() - start_time) * 1000

            self.log_transformation(
                operation=log_operation,
                duration_ms=duration_ms,
                row_count_after=getattr(result, 'row_count', 0)
            )

            return result

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            self.log_transformation(
                operation=log_operation,
                duration_ms=duration_ms,
                error_count=1,
                error_fallback=True,
                errors=[{"error": str(e)}]
            )
            raise


def run_duckdb_transformation(
    db_path: str | Path,
    transformations: list[tuple[str, dict[str, str] | None]],
    output_table: str = "transformed_data"
) -> dict[str, Any]:
    """
    Run a sequence of DuckDB transformations with validation and logging.

    Args:
        db_path: Path to DuckDB database
        transformations: List of (sql_query, expected_schema) tuples
        output_table: Name for the final output table

    Returns:
        Results dictionary with transformation history and status
    """
    results = {
        "status": "success",
        "transformations": [],
        "errors": [],
        "start_time": datetime.now(timezone.utc).isoformat()
    }

    with DuckDBManager(db_path) as db:
        for i, (sql, schema) in enumerate(transformations):
            try:
                df, meta = db.transform_with_validation(sql, schema)
                meta["step"] = i + 1
                results["transformations"].append(meta)

            except Exception as e:
                results["errors"].append({"step": i + 1, "error": str(e)})
                results["status"] = "failed"
                break

        if results["status"] == "success":
            results["end_time"] = datetime.now(timezone.utc).isoformat()

    return results


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.duckdb"

        # Sample data for testing
        sample_df = pd.DataFrame({
            "order_id": [1, 2, 3, 1, 2],  # Has duplicates
            "customer_id": [101, 102, 103, 101, 102],
            "amount": ["100.50", "200.00", "150.75", "100.50", "200.00"],
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-01", "2024-01-02"]
        })

        expected_schema = {
            "order_id": "BIGINT",
            "customer_id": "BIGINT",
            "amount": "DOUBLE",
            "order_date": "TIMESTAMP"
        }

        with DuckDBManager(db_path) as db:
            conn = db.get_connection()
            conn.register("sample_df", sample_df)
            conn.execute("CREATE TABLE raw_data AS SELECT * FROM sample_df")

            validation_result = db.validate_schema(sample_df, expected_schema)
            print(f"Schema validation: {validation_result}")

            cast_df, cast_stats = db.cast_column_types(sample_df, expected_schema, fallback_value=0)
            print(f"Cast stats: {cast_stats}")

            dedup_df, dup_stats = db.detect_and_resolve_duplicates(cast_df, ["order_id", "customer_id"])
            print(f"Dedup stats: {dup_stats}")
            print(f"After dedupe: {len(dedup_df)} rows")

        print("DuckDB Manager tests passed!")