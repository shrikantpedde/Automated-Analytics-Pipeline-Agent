"""Storage layer module for Parquet and SQL output."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def write_parquet(
    df: pd.DataFrame,
    path: str | Path,
    partition_by: list[str] | None = None,
    compression: str = "snappy"
) -> str:
    """
    Write DataFrame to partitioned Parquet format.

    Args:
        df: DataFrame to write
        path: Output path (directory or file path)
        partition_by: List of column names to partition by (auto-detected date columns if None)
        compression: Parquet compression (snappy, gzip, brotli, zstd)

    Returns:
        Path to written Parquet file/directory
    """
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure date columns are properly typed for Parquet
    df_copy = df.copy()
    for col in df_copy.columns:
        if pd.api.types.is_datetime64_any_dtype(df_copy[col]):
            # Remove timezone info if present (not supported by all readers)
            df_copy[col] = df_copy[col].dt.tz_localize(None) if df_copy[col].dt.tz else df_copy[col]

    if partition_by:
        # Write to directory with Hive partitioning
        import pyarrow.parquet as pq
        import pyarrow as pa

        # Validate partition columns exist
        for col in partition_by:
            if col not in df_copy.columns:
                raise ValueError(f"Partition column '{col}' not found in DataFrame")

        # Create the output directory
        path.parent.mkdir(parents=True, exist_ok=True)
        # Remove .parquet extension to create directory name
        output_dir = str(path).rsplit('.parquet', 1)[0]
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        table = pa.Table.from_pandas(df_copy, preserve_index=False)
        pq.write_to_dataset(
            table,
            root_path=output_dir,
            partition_cols=partition_by,
            compression=compression
        )
        return output_dir
    else:
        # Simple single-file write
        df_copy.to_parquet(
            path,
            index=False,
            engine="pyarrow",
            compression=compression
        )
        return str(path)


def build_star_schema(
    fact: pd.DataFrame,
    table_name: str,
    output_dir: Path,
    dimension_tables: dict[str, pd.DataFrame] | None = None
) -> dict[str, str]:
    """
    Build star schema from fact table and dimension tables.

    Args:
        fact: Fact table DataFrame
        table_name: Name for the fact table
        output_dir: Directory to write outputs
        dimension_tables: Optional dict of dimension_name -> DataFrame

    Returns:
        Dict with paths to generated outputs
    """
    from sql.ddl import generate_ddl

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dimension_tables is None:
        dimension_tables = {}

    # Identify potential dimension candidates from fact table
    fact_cols = fact.columns.tolist()

    # Find date columns to create date dimension
    date_cols = [c for c in fact_cols if "date" in c.lower()]

    # Build tables dict
    tables = {f"fact_{table_name}": fact}

    # Add provided dimensions
    for dim_name, dim_df in dimension_tables.items():
        tables[dim_name] = dim_df

    # Generate DDL
    relationships = []

    # Find FK relationships
    dimension_names = set(tables.keys()) - {f"fact_{table_name}"}

    for dim_name in dimension_names:
        dim_cols = tables[dim_name].columns.tolist()
        # Guess dimension key based on naming conventions
        dim_key_candidates = [c for c in dim_cols if c.endswith("_id") or c == "id"]
        fact_key_candidates = [
            c for c in fact_cols
            if "_id" in c and any(term in c.lower() for term in [dim_name.replace("dim_", ""), "store", "date"])
        ]

        for fkey in fact_key_candidates:
            for pk in dim_key_candidates:
                if pk.replace("_id", "") in fkey.replace("_id", "") or pk == fkey:
                    relationships.append({
                        "from_table": f"fact_{table_name}",
                        "from_column": fkey,
                        "to_table": dim_name,
                        "to_column": pk
                    })

    ddl = generate_ddl(tables, relationships)

    # Write outputs
    ddl_path = output_dir / "schema_ddl.sql"
    ddl_path.write_text(ddl, encoding="utf-8")

    # Write Parquet files
    parquet_paths = {}
    for table_name_key, table_df in tables.items():
        parquet_path = output_dir / f"{table_name_key}.parquet"
        write_parquet(table_df, parquet_path)
        parquet_paths[table_name_key] = str(parquet_path)

    return {
        "ddl": str(ddl_path),
        "parquet_paths": parquet_paths,
        "tables": list(tables.keys()),
        "relationships": relationships
    }