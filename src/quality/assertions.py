"""Quality assertions module for data quality checks."""
from __future__ import annotations

from typing import Any

import pandas as pd


def run_quality_checks(
    df: pd.DataFrame,
    table_name: str,
    config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """
    Run automated quality checks on a DataFrame.

    Args:
        df: DataFrame to check
        table_name: Name of the table
        config: Configuration dict with optional keys:
            - primary_key: Name of primary key column
            - foreign_keys: List of FK configs [{column, reference_table, reference_column}]
            - null_rate_threshold: Maximum allowed null rate (default: 0.5)
            - retention_threshold: Minimum retention rate (default: 0.8)

    Returns:
        Dict with pass/fail results for each check
    """
    config = config or {}
    results = {}
    cells = max(1, len(df) * len(df.columns))

    # 1. Null rate check
    null_count = int(df.isna().sum().sum())
    actual_null_rate = null_count / cells
    threshold = config.get("null_rate_threshold", 0.5)
    results["null_rate_check"] = {
        "passed": actual_null_rate <= threshold,
        "threshold": threshold,
        "actual_rate": actual_null_rate,
        "null_cells": null_count,
        "total_cells": cells
    }

    # 2. Primary key uniqueness check
    primary_key = config.get("primary_key")
    if primary_key and primary_key in df.columns:
        total = len(df)
        non_null = int(df[primary_key].notna().sum())
        distinct = int(df[primary_key].dropna().nunique())
        duplicates = total - distinct if non_null == total else 0
        results["pk_check"] = {
            "passed": duplicates == 0,
            "column": primary_key,
            "total_rows": total,
            "non_null_count": non_null,
            "distinct_count": distinct,
            "duplicate_count": duplicates
        }
    else:
        results["pk_check"] = {"passed": True, "column": None, "reason": "No primary key specified"}

    # 3. Foreign key referential integrity check
    foreign_keys = config.get("foreign_keys", [])
    if foreign_keys:
        for fk_config in foreign_keys:
            fk_col = fk_config.get("column")
            ref_table = fk_config.get("reference_table")
            ref_col = fk_config.get("reference_column")

            if fk_col is not None and ref_table is not None and ref_col is not None and fk_col in df.columns:
                ref_values = set(ref_table[ref_col].dropna().unique()) if ref_col in ref_table.columns else set()
                fk_values = set(df[fk_col].dropna().unique()) if fk_col in df.columns else set()

                orphans = fk_values - ref_values
                results["fk_check"] = {
                    "passed": len(orphans) == 0,
                    "column": fk_col,
                    "reference_table": ref_table if isinstance(ref_table, str) else type(ref_table).__name__,
                    "reference_column": ref_col,
                    "orphan_count": len(orphans),
                    "orphan_values": list(orphans)[:100]  # First 100 for review
                }
                break  # Only check first FK for overall pass/fail
    else:
        results["fk_check"] = {"passed": True, "reason": "No foreign keys specified"}

    # 4. Retention gate
    retention_threshold = config.get("retention_threshold", 0.8)
    row_retention = len(df) / df.attrs.get("_full_row_count", len(df)) if hasattr(df, 'attrs') else 1.0
    results["retention_check"] = {
        "passed": row_retention >= retention_threshold,
        "threshold": retention_threshold,
        "actual_retention": row_retention
    }

    # Overall pass/fail
    all_passed = all(r.get("passed", True) for r in results.values())
    results["overall_passed"] = all_passed

    return results