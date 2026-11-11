"""SQL DDL generation for data pipeline outputs."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_ddl(
    tables: dict[str, Any],
    relationships: list[dict[str, str]],
    schema_name: str = "datapilot"
) -> str:
    """
    Generate SQL DDL statements for tables and relationships.

    Args:
        tables: Dict mapping table_name -> DataFrame or dict with 'columns' key
        relationships: List of dicts with 'from_table', 'from_column', 'to_table', 'to_column'
        schema_name: Schema name to use

    Returns:
        SQL DDL statement string
    """
    lines = [
        f"-- Generated: {datetime.now(timezone.utc).isoformat()}",
        f"-- Schema: {schema_name}",
        "",
    ]

    # Generate table DDLs
    for table_name, table_data in tables.items():
        if isinstance(table_data, dict):
            columns = table_data.get("columns", {})
            rows = table_data.get("rows", 0)
        else:
            columns = {c: str(table_data[c].dtype) for c in table_data.columns} if hasattr(table_data, 'columns') else {}
            rows = len(table_data) if hasattr(table_data, '__len__') else 0

        lines.append(f"-- Table: {table_name} ({rows} rows)")
        lines.append(f"CREATE TABLE IF NOT EXISTS {schema_name}.{table_name} (")

        col_defs = []
        for col, dtype in columns.items():
            sql_type = _map_dtype_to_sql(dtype)
            col_defs.append(f"    {col} {sql_type}")

        if col_defs:
            lines.append(",\n".join(col_defs))

        lines.append(");")
        lines.append("")

    # Generate foreign key constraints
    if relationships:
        lines.append("-- Foreign Key Relationships")
        for fk in relationships:
            from_table = fk.get("from_table")
            from_col = fk.get("from_column")
            to_table = fk.get("to_table")
            to_col = fk.get("to_column")

            if all([from_table, from_col, to_table, to_col]):
                lines.append(f"ALTER TABLE {schema_name}.{from_table}")
                lines.append(f"ADD CONSTRAINT fk_{from_table}_{from_col}_to_{to_table}_{to_col}");
                lines.append(f"FOREIGN KEY ({from_col}) REFERENCES {schema_name}.{to_table}({to_col});")
                lines.append("")

    return "\n".join(lines)


def _map_dtype_to_sql(dtype_str: str) -> str:
    """Map pandas dtype string to SQL type."""
    dtype_lower = dtype_str.lower()

    if "int" in dtype_lower:
        return "BIGINT"
    elif "float" in dtype_lower or "double" in dtype_lower:
        return "DOUBLE"
    elif "bool" in dtype_lower:
        return "BOOLEAN"
    elif "datetime" in dtype_lower or "date" in dtype_lower:
        return "TIMESTAMP"
    else:
        return "VARCHAR"


def generate_star_schema_ddl(
    fact_table: str,
    fact_columns: dict[str, str],
    dimension_tables: dict[str, dict[str, str]],
    relationships: list[dict[str, str]]
) -> str:
    """
    Generate DDL for star schema (fact + dimension tables).

    Args:
        fact_table: Name of fact table
        fact_columns: Dict of column_name -> dtype for fact table
        dimension_tables: Dict of dim_name -> {col: dtype}
        relationships: List of FK relationships

    Returns:
        SQL DDL string
    """
    tables = {fact_table: fact_columns}
    tables.update(dimension_tables)
    return generate_ddl(tables, relationships)


def generate_parquet_metadata(
    tables: dict[str, Any],
    output_path: str | Path
) -> dict[str, Any]:
    """
    Generate metadata file for Parquet outputs.

    Args:
        tables: Dict of table_name -> DataFrame info
        output_path: Path to write metadata JSON

    Returns:
        Metadata dict
    """
    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tables": {},
    }

    for table_name, table_data in tables.items():
        if hasattr(table_data, 'columns'):
            columns = list(table_data.columns)
            dtypes = {c: str(table_data[c].dtype) for c in columns}
        else:
            columns = list(table_data.get("columns", {}).keys())
            dtypes = table_data.get("dtypes", {})

        row_count = len(table_data) if hasattr(table_data, '__len__') else table_data.get('rows', 0)

        metadata["tables"][table_name] = {
            "columns": columns,
            "dtypes": dtypes,
            "row_count": row_count,
            "size_bytes": 0,
        }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    import json
    output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata