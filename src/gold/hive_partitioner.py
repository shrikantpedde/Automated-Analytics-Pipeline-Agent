"""Hive-style Partitioning for Gold Layer Parquet Export."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def detect_partition_columns(df: pd.DataFrame, config: Optional[dict] = None) -> list[str]:
    """
    Auto-detect columns suitable for Hive partitioning.

    Priority:
    1. Date/time columns (extracts year, month, day for partitioning)
    2. High-cardinality categorical columns (but not too high)
    3. Configured partition columns

    Args:
        df: DataFrame to analyze
        config: Optional configuration with 'partition_by' list

    Returns:
        List of column names to partition by (max 3)
        For datetime columns, returns derived year/month/day columns.
    """
    config = config or {}

    # Use explicit config if provided
    if config.get("partition_by"):
        configured = [c for c in config["partition_by"] if c in df.columns]
        if configured:
            logger.info(f"Using configured partition columns: {configured}")
            return configured[:3]

    # Auto-detect
    candidates = []

    for col in df.columns:
        col_lower = col.lower()

        # Skip metadata columns
        if any(skip in col_lower for skip in [
            'hash', 'hashdiff', 'load_', 'record_source', '_silver', '_bronze',
            'hk_', 'hd_', 'id'  # IDs are usually not good partition columns
        ]):
            continue

        # Check if datetime - for partitioning, use year/month/day components
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            # Add the datetime column - the partition writer will extract year/month/day
            candidates.append(("datetime", col))
            continue

        # Check if date-like string column
        if df[col].dtype == object:
            sample = df[col].dropna().head(100)
            if len(sample) > 0:
                # Try to parse as date
                try:
                    parsed = pd.to_datetime(sample, errors='coerce')
                    if parsed.notna().mean() > 0.8:
                        candidates.append(("datetime", col))
                        continue
                except Exception:
                    pass

        # Check categorical - good cardinality for partitioning (2-100 unique values)
        unique_count = df[col].nunique()
        if 2 <= unique_count <= 100:
            # Prefer columns with meaningful names
            if any(kw in col_lower for kw in ['category', 'type', 'status', 'region', 'country', 'state', 'segment', 'channel']):
                candidates.append(("categorical_priority", col))
            else:
                candidates.append(("categorical", col))

    # Sort by priority
    priority_order = {"datetime": 0, "categorical_priority": 1, "categorical": 2}
    candidates.sort(key=lambda x: priority_order.get(x[0], 3))

    selected = [c[1] for c in candidates[:3]]

    if selected:
        logger.info(f"Auto-detected partition columns: {selected}")
    else:
        logger.info("No suitable partition columns detected")

    return selected


def add_partition_columns(df: pd.DataFrame, partition_cols: list[str]) -> pd.DataFrame:
    """
    Add derived partition columns for date/time fields.

    For datetime columns, creates year, month, day columns for Hive partitioning.
    Removes the original datetime column to avoid double partitioning.

    Args:
        df: Input DataFrame
        partition_cols: Columns to partition by

    Returns:
        DataFrame with partition columns ready for Hive-style partitioning
    """
    result = df.copy()
    cols_to_drop = []

    for col in partition_cols:
        if col not in result.columns:
            continue

        col_lower = col.lower()

        # If datetime, extract year/month/day and mark original for removal
        if pd.api.types.is_datetime64_any_dtype(result[col]):
            result[f"{col}_year"] = result[col].dt.year
            result[f"{col}_month"] = result[col].dt.month
            result[f"{col}_day"] = result[col].dt.day

            cols_to_drop.append(col)  # Remove original datetime to avoid URL-encoded partition names

            logger.info(f"Added partition columns for {col}: {col}_year, {col}_month, {col}_day")

        # If string date, try to parse and extract
        elif result[col].dtype == object:
            try:
                parsed = pd.to_datetime(result[col], errors='coerce')
                if parsed.notna().mean() > 0.5:
                    result[f"{col}_year"] = parsed.dt.year
                    result[f"{col}_month"] = parsed.dt.month
                    result[f"{col}_day"] = parsed.dt.day
                    cols_to_drop.append(col)
                    logger.info(f"Parsed and added partition columns for {col}")
            except Exception:
                pass

    # Remove datetime/string date columns that were converted to year/month/day
    if cols_to_drop:
        result = result.drop(columns=cols_to_drop)

    return result


def build_hive_path(
    base_path: Path,
    partition_cols: list[str],
    row: pd.Series | dict,
    partition_values: Optional[dict[str, Any]] = None
) -> Path:
    """
    Build Hive-style partition path for a row.

    Example: base_path/year=2024/month=01/day=15/category=Electronics/

    Args:
        base_path: Base output directory
        partition_cols: Partition column names
        row: Data row (Series or dict) containing partition values
        partition_values: Optional pre-computed partition values

    Returns:
        Full partition directory path
    """
    if partition_values is None:
        partition_values = {}
        for col in partition_cols:
            if col in row:
                partition_values[col] = row[col]

    path_parts = [base_path]

    for col in partition_cols:
        if col in partition_values:
            val = partition_values[col]
            # Format value for path
            if isinstance(val, (int, float)):
                if isinstance(val, float) and val.is_integer():
                    val = int(val)
                formatted = str(val)
            elif isinstance(val, datetime):
                formatted = val.strftime("%Y-%m-%d")
            else:
                formatted = str(val).replace("/", "_").replace("\\", "_")

            path_parts.append(f"{col}={formatted}")

    return Path(*path_parts)


def write_hive_partitioned_parquet(
    df: pd.DataFrame,
    output_path: Path,
    partition_cols: list[str],
    compression: str = "snappy",
    max_partitions: int = 10000
) -> dict[str, Any]:
    """
    Write DataFrame as Hive-partitioned Parquet files.

    Uses pyarrow for efficient partitioned writing.
    For datetime columns, partitions by year/month/day for proper Hive format.

    Args:
        df: DataFrame to write
        output_path: Base output directory
        partition_cols: Columns to partition by
        compression: Parquet compression codec
        max_partitions: Maximum number of partitions (safety limit)

    Returns:
        Dict with write statistics
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Add derived partition columns for datetime
    df_with_partitions = add_partition_columns(df, partition_cols)

    # For datetime columns, use derived year/month/day for partitioning
    # instead of the raw datetime value
    actual_partition_cols = []
    date_partition_sources: list[str] = []
    for col in partition_cols:
        # Check for derived columns first (for datetime -> year/month/day)
        derived_cols = [f"{col}_year", f"{col}_month", f"{col}_day"]
        if all(dc in df_with_partitions.columns for dc in derived_cols):
            actual_partition_cols.extend(derived_cols)
            date_partition_sources.append(col)
        elif col in df_with_partitions.columns:
            actual_partition_cols.append(col)

    # Use the conventional, readable Hive path for one date partition. Prefix derived
    # names only when multiple date columns are requested, where generic names collide.
    if len(date_partition_sources) == 1:
        source = date_partition_sources[0]
        rename = {
            f"{source}_year": "year",
            f"{source}_month": "month",
            f"{source}_day": "day",
        }
        df_with_partitions = df_with_partitions.rename(columns=rename)
        df_with_partitions["month"] = df_with_partitions["month"].map(
            lambda value: f"{int(value):02d}" if pd.notna(value) else None
        ).astype("string")
        df_with_partitions["day"] = df_with_partitions["day"].map(
            lambda value: f"{int(value):02d}" if pd.notna(value) else None
        ).astype("string")
        actual_partition_cols = [
            rename.get(column, column) for column in actual_partition_cols
        ]

    # Remove duplicates while preserving order
    seen = set()
    actual_partition_cols = [c for c in actual_partition_cols if not (c in seen or seen.add(c))]

    if not actual_partition_cols:
        # No partitioning, write single file
        file_path = output_path / "data.parquet"
        table = pa.Table.from_pandas(df_with_partitions)
        pq.write_table(table, file_path, compression=compression)

        return {
            "status": "success",
            "partitioned": False,
            "files": [str(file_path)],
            "rows": len(df),
            "partitions": 1
        }

    # Check partition count
    partition_combinations = df_with_partitions[actual_partition_cols].drop_duplicates()
    num_partitions = len(partition_combinations)

    if num_partitions > max_partitions:
        logger.warning(f"Too many partitions ({num_partitions} > {max_partitions}), writing unpartitioned")
        file_path = output_path / "data.parquet"
        table = pa.Table.from_pandas(df_with_partitions)
        pq.write_table(table, file_path, compression=compression)

        return {
            "status": "success",
            "partitioned": False,
            "files": [str(file_path)],
            "rows": len(df),
            "partitions": 1,
            "warning": f"Partition count {num_partitions} exceeded limit {max_partitions}"
        }

    # Write partitioned dataset
    table = pa.Table.from_pandas(df_with_partitions)

    pq.write_to_dataset(
        table,
        root_path=str(output_path),
        partition_cols=actual_partition_cols,
        compression=compression,
        existing_data_behavior="overwrite_or_ignore"
    )

    # Collect written files
    parquet_files = list(output_path.rglob("*.parquet"))

    logger.info(f"Wrote Hive-partitioned Parquet: {len(parquet_files)} files, {num_partitions} partitions")

    return {
        "status": "success",
        "partitioned": True,
        "files": [str(f) for f in parquet_files],
        "rows": len(df),
        "partitions": num_partitions,
        "partition_columns": actual_partition_cols,
        "output_path": str(output_path)
    }


def write_hive_partitioned_parquet_duckdb(
    df: pd.DataFrame,
    output_path: Path,
    partition_cols: list[str],
    compression: str = "snappy"
) -> dict[str, Any]:
    """
    Alternative: Write Hive-partitioned Parquet using DuckDB.

    Can be more efficient for very large datasets.

    Args:
        df: DataFrame to write
        output_path: Base output directory
        partition_cols: Columns to partition by
        compression: Parquet compression codec

    Returns:
        Dict with write statistics
    """
    import duckdb

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Add derived partition columns
    df_with_partitions = add_partition_columns(df, partition_cols)

    # Determine actual partition columns. For a single date field, keep the
    # conventional year=YYYY/month=MM/day=DD layout in both writer backends.
    actual_partition_cols = []
    date_partition_sources: list[str] = []
    for col in partition_cols:
        derived_cols = [f"{col}_year", f"{col}_month", f"{col}_day"]
        if all(derived in df_with_partitions.columns for derived in derived_cols):
            actual_partition_cols.extend(derived_cols)
            date_partition_sources.append(col)
        elif col in df_with_partitions.columns:
            actual_partition_cols.append(col)

    if len(date_partition_sources) == 1:
        source = date_partition_sources[0]
        rename = {
            f"{source}_year": "year",
            f"{source}_month": "month",
            f"{source}_day": "day",
        }
        df_with_partitions = df_with_partitions.rename(columns=rename)
        for part in ("month", "day"):
            df_with_partitions[part] = df_with_partitions[part].map(
                lambda value: f"{int(value):02d}" if pd.notna(value) else None
            ).astype("string")
        actual_partition_cols = [rename.get(column, column) for column in actual_partition_cols]

    # Remove duplicates
    seen = set()
    actual_partition_cols = [c for c in actual_partition_cols if not (c in seen or seen.add(c))]

    if not actual_partition_cols:
        # Write single file
        file_path = output_path / "data.parquet"
        conn = duckdb.connect()
        conn.execute(f"COPY df_with_partitions TO '{file_path}' (FORMAT PARQUET, COMPRESSION '{compression.upper()}')")
        conn.close()

        return {
            "status": "success",
            "partitioned": False,
            "files": [str(file_path)],
            "rows": len(df)
        }

    # Write partitioned using DuckDB
    # DuckDB supports HIVE partitioning via PARTITION_BY
    partition_clause = ", ".join(actual_partition_cols)

    conn = duckdb.connect()
    try:
        conn.execute(f"""
            COPY df_with_partitions
            TO '{output_path}'
            (FORMAT PARQUET, COMPRESSION '{compression.upper()}', PARTITION_BY ({partition_clause}))
        """)

        parquet_files = list(output_path.rglob("*.parquet"))

        return {
            "status": "success",
            "partitioned": True,
            "files": [str(f) for f in parquet_files],
            "rows": len(df),
            "partitions": len(parquet_files),
            "partition_columns": actual_partition_cols
        }
    finally:
        conn.close()


class HivePartitioner:
    """Manages Hive-style partitioning for Gold layer exports."""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.compression = self.config.get("compression", "snappy")
        self.max_partitions = self.config.get("max_partitions", 10000)
        self.use_duckdb = self.config.get("use_duckdb", False)

    def partition_and_write(
        self,
        df: pd.DataFrame,
        output_path: Path,
        table_name: str,
        partition_cols: Optional[list[str]] = None
    ) -> dict[str, Any]:
        """
        Partition DataFrame and write to Parquet.

        Args:
            df: DataFrame to write
            output_path: Base output directory
            table_name: Name of the table (used for subdirectory)
            partition_cols: Explicit partition columns (None = auto-detect)

        Returns:
            Write statistics
        """
        table_path = Path(output_path) / table_name

        # Detect partition columns if not provided
        if partition_cols is None:
            partition_cols = detect_partition_columns(df, self.config)

        if not partition_cols:
            logger.info(f"No partition columns for {table_name}, writing single file")
            partition_cols = []

        # Write using selected engine
        if self.use_duckdb:
            return write_hive_partitioned_parquet_duckdb(
                df, table_path, partition_cols, self.compression
            )
        else:
            return write_hive_partitioned_parquet(
                df, table_path, partition_cols, self.compression, self.max_partitions
            )

    def write_multiple_tables(
        self,
        tables: dict[str, pd.DataFrame],
        output_path: Path,
        partition_config: Optional[dict[str, list[str]]] = None
    ) -> dict[str, Any]:
        """
        Write multiple tables with partitioning.

        Args:
            tables: Dict of table_name -> DataFrame
            output_path: Base output directory
            partition_config: Optional dict of table_name -> partition columns

        Returns:
            Combined write statistics
        """
        partition_config = partition_config or {}
        results = {
            "tables": {},
            "total_files": 0,
            "total_rows": 0,
            "partitioned_tables": 0
        }

        for table_name, df in tables.items():
            table_partition_cols = partition_config.get(table_name)

            result = self.partition_and_write(df, output_path, table_name, table_partition_cols)
            results["tables"][table_name] = result
            results["total_files"] += len(result.get("files", []))
            results["total_rows"] += result.get("rows", 0)

            if result.get("partitioned"):
                results["partitioned_tables"] += 1

        return results


def discover_partition_structure(parquet_path: Path) -> dict[str, Any]:
    """
    Discover Hive partition structure from existing Parquet directory.

    Args:
        parquet_path: Path to partitioned Parquet dataset

    Returns:
        Dict with partition columns and values
    """
    import pyarrow.parquet as pq

    dataset = pq.ParquetDataset(str(parquet_path))

    partition_info = {
        "partition_columns": dataset.partitioning.schema.names if dataset.partitioning else [],
        "num_partitions": len(dataset.partitions),
        "files": [str(f) for f in dataset.files]
    }

    # Get sample partition values
    if dataset.partitions:
        sample_partition = dataset.partitions[0]
        partition_info["sample_partition_values"] = dict(zip(
            dataset.partitioning.schema.names,
            sample_partition.keys
        ))

    return partition_info


if __name__ == "__main__":
    # Quick test
    import tempfile
    import pandas as pd
    from datetime import datetime, timedelta

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create test data with dates and categories
        dates = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(100)]
        df = pd.DataFrame({
            "order_id": range(100),
            "order_date": dates,
            "category": ["Electronics", "Clothing", "Books"] * 33 + ["Electronics"],
            "region": ["US", "EU", "APAC"] * 33 + ["US"],
            "amount": [100 + i for i in range(100)]
        })

        print("Testing Hive Partitioner...")

        # Test auto-detection
        partition_cols = detect_partition_columns(df)
        print(f"Detected partition columns: {partition_cols}")

        # Test writing
        partitioner = HivePartitioner({"compression": "snappy"})
        result = partitioner.partition_and_write(df, tmpdir, "orders")

        print(f"Write result: {result}")

        # Verify structure
        if result.get("partitioned"):
            print(f"Partition columns: {result.get('partition_columns')}")
            print(f"Number of files: {len(result.get('files', []))}")

            # List directory structure
            for f in sorted(tmpdir.rglob("*")):
                rel = f.relative_to(tmpdir)
                print(f"  {rel}")

        print("Test passed!")
