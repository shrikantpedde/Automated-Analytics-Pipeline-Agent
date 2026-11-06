"""DML (Data Manipulation Language) generation module."""
from __future__ import annotations

from typing import Any


def build_transformation_sql(
    source_table: str,
    target_table: str,
    columns: list[dict[str, Any]],
    transformations: list[dict[str, Any]] | None = None,
    surrogate_keys: list[str] | None = None
) -> str:
    """
    Build transformation SQL for cleaning and populating target table.

    Args:
        source_table: Source table name
        target_table: Target table name
        columns: List of column dicts with name and type
        transformations: List of transformation objects
        surrogate_keys: Columns for which to generate surrogate keys

    Returns:
        SQL statement
    """
    transformations = transformations or []
    surrogate_keys = surrogate_keys or []

    # Build column list with transformations
    select_exprs = []

    for col in columns:
        col_name = col["name"]
        expr = None

        # Find transformation for this column
        for t in transformations:
            if t.get("column") == col_name:
                expr = t.get("expression")
                break

        # Generate surrogate key if needed
        is_surrogate = col_name in surrogate_keys

        if expr:
            select_exprs.append(f"{expr} AS {col_name}")
        elif is_surrogate:
            select_exprs.append(f"ROW_NUMBER() OVER () AS {col_name}")
        else:
            select_exprs.append(f"{col_name}")

    select_clause = ", ".join(select_exprs)

    sql = f"CREATE TABLE {target_table} AS SELECT {select_clause} FROM {source_table};"

    return sql


def build_type_cast_sql(
    table: str,
    columns: list[dict[str, Any]],
    cast_rules: dict[str, str] | None = None
) -> str:
    """
    Build SQL with type casting and null handling.

    Args:
        table: Table name
        columns: Column definitions
        cast_rules: Dict mapping column -> target SQL type

    Returns:
        SQL CREATE TABLE AS statement
    """
    cast_rules = cast_rules or {}

    select_exprs = []
    for col in columns:
        col_name = col["name"]
        if col_name in cast_rules:
            target_type = cast_rules[col_name]
            select_exprs.append(f"CAST({col_name} AS {target_type}) AS {col_name}")
        else:
            select_exprs.append(col_name)

    select_clause = ", ".join(select_exprs)
    return f"CREATE TABLE {table}_clean AS SELECT {select_clause} FROM {table};"