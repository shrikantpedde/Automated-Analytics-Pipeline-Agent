"""Silver layer data cleaning and normalization."""
from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

NULL_TOKENS = {
    "", "null", "NULL", "Null", "n/a", "N/A", "na", "NA", "none", "None",
    "-", "—", "--", "n/a", "n/a", "nan", "NaN", "-999", "-1", " "
}


class SilverCleaner:
    """Clean and normalize data for Silver layer."""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.null_tokens = set(self.config.get("null_tokens", NULL_TOKENS))
        self.date_formats = self.config.get("date_formats", [
            "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d %H:%M:%S",
            "%d.%m.%Y", "%B %d, %Y", "%b %d, %Y"
        ])

    def clean_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Clean and normalize DataFrame for Silver layer.

        Returns:
            Cleaned DataFrame and audit dict with cleaning actions applied
        """
        original_rows = len(df)
        cleaned_df = df.copy()
        actions = []

        # 1. Normalize null values
        cleaned_df = self._normalize_nulls(cleaned_df, actions)

        # 2. Trim whitespace from string columns
        cleaned_df = self._trim_whitespace(cleaned_df, actions)

        # 3. Standardize column names
        cleaned_df = self._standardize_columns(cleaned_df, actions)

        # 4. Parse date columns
        cleaned_df = self._parse_dates(cleaned_df, actions)

        # 5. Parse numeric columns with currency/percentage
        cleaned_df = self._parse_numerics(cleaned_df, actions)

        # 6. Remove duplicates
        cleaned_df = self._remove_duplicates(cleaned_df, actions)

        # 7. Remove empty rows
        cleaned_df = self._remove_empty_rows(cleaned_df, actions)

        # 8. Add metadata columns
        cleaned_df = self._add_silver_metadata(cleaned_df, table_name, original_rows, len(cleaned_df))

        audit = {
            "table_name": table_name,
            "actions": actions,
            "rows_before": original_rows,
            "rows_after": len(cleaned_df),
            "rows_removed": original_rows - len(cleaned_df),
            "retention_rate": len(cleaned_df) / original_rows if original_rows > 0 else 0,
            "columns_before": len(df.columns),
            "columns_after": len(cleaned_df.columns),
        }

        return cleaned_df, audit

    def _normalize_nulls(self, df: pd.DataFrame, actions: list) -> pd.DataFrame:
        """Replace null tokens with proper NaN."""
        cleaned = df.copy()
        total_replaced = 0

        for col in cleaned.columns:
            if cleaned[col].dtype == object:
                before_na = cleaned[col].isna().sum()
                mask = cleaned[col].astype(str).str.lower().isin(self.null_tokens)
                replaced = mask.sum()
                if replaced > 0:
                    cleaned.loc[mask, col] = np.nan
                    total_replaced += replaced
                    actions.append({
                        "operation": "normalize_nulls",
                        "column": col,
                        "affected_cells": int(replaced),
                        "reason": "Replaced null tokens with NaN"
                    })

        return cleaned

    def _trim_whitespace(self, df: pd.DataFrame, actions: list) -> pd.DataFrame:
        """Trim whitespace from string columns."""
        cleaned = df.copy()
        total_trimmed = 0

        for col in cleaned.columns:
            if cleaned[col].dtype == object:
                before = cleaned[col].astype(str)
                after = before.str.strip().str.replace(r'\s+', ' ', regex=True)
                changed = (before != after).sum()

                if changed > 0:
                    cleaned[col] = after.replace('nan', np.nan)
                    total_trimmed += changed
                    actions.append({
                        "operation": "trim_whitespace",
                        "column": col,
                        "affected_cells": int(changed),
                        "reason": "Removed extra whitespace"
                    })

        return cleaned

    def _standardize_columns(self, df: pd.DataFrame, actions: list) -> pd.DataFrame:
        """Standardize column names."""
        cleaned = df.copy()
        original_cols = list(cleaned.columns)

        standardized = []
        for col in cleaned.columns:
            new_col = re.sub(r'[^a-zA-Z0-9_]', '_', str(col))
            new_col = re.sub(r'_+', '_', new_col)
            new_col = new_col.strip('_').lower()
            standardized.append(new_col)

        if standardized != original_cols:
            cleaned.columns = standardized
            actions.append({
                "operation": "standardize_columns",
                "column": None,
                "affected_columns": len(original_cols),
                "reason": "Normalized column names to snake_case"
            })

        return cleaned

    def _parse_dates(self, df: pd.DataFrame, actions: list) -> pd.DataFrame:
        """Parse date columns."""
        cleaned = df.copy()

        date_patterns = [
            'date', 'time', 'timestamp', 'created', 'updated',
            'modified', 'born', 'start', 'end'
        ]

        for col in cleaned.columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in date_patterns):
                try:
                    parsed = pd.to_datetime(
                        cleaned[col],
                        errors='coerce',
                        format='mixed',
                        utc=True
                    )
                    if parsed.notna().sum() > 0:
                        # Only convert if at least 50% parse successfully
                        success_rate = parsed.notna().sum() / len(cleaned[col].dropna())
                        if success_rate >= 0.5:
                            cleaned[col] = parsed.dt.tz_localize(None)
                            actions.append({
                                "operation": "parse_dates",
                                "column": col,
                                "affected_cells": int(parsed.notna().sum()),
                                "success_rate": float(success_rate),
                                "reason": f"Parsed dates with {success_rate:.1%} success"
                            })
                except Exception as e:
                    logger.debug(f"Could not parse {col} as dates: {e}")

        return cleaned

    def _parse_numerics(self, df: pd.DataFrame, actions: list) -> pd.DataFrame:
        """Parse numeric columns with currency/percentage."""
        cleaned = df.copy()

        for col in cleaned.columns:
            if cleaned[col].dtype == object:
                # Skip if column looks like ID
                if 'id' in col.lower() or len(col) <= 3:
                    continue

                sample = cleaned[col].dropna().head(100)
                if len(sample) == 0:
                    continue

                # Try to parse as numeric
                try:
                    numeric = pd.to_numeric(
                        sample.astype(str).str.replace(r'[$,€£%\s]', '', regex=True),
                        errors='coerce'
                    )
                    success_rate = numeric.notna().sum() / len(sample)

                    if success_rate >= 0.95:
                        # Parse entire column
                        cleaned[col] = pd.to_numeric(
                            cleaned[col].astype(str).str.replace(r'[$,€£%\s]', '', regex=True),
                            errors='coerce'
                        )
                        actions.append({
                            "operation": "parse_numerics",
                            "column": col,
                            "affected_cells": int(cleaned[col].notna().sum()),
                            "success_rate": float(success_rate),
                            "reason": f"Converted to numeric with {success_rate:.1%} success"
                        })
                except Exception:
                    pass

        return cleaned

    def _remove_duplicates(self, df: pd.DataFrame, actions: list) -> pd.DataFrame:
        """Remove duplicate rows."""
        before = len(df)
        cleaned = df.drop_duplicates()
        after = len(cleaned)

        if before > after:
            actions.append({
                "operation": "remove_duplicates",
                "column": None,
                "removed_rows": int(before - after),
                "reason": "Removed duplicate rows"
            })

        return cleaned.reset_index(drop=True)

    def _remove_empty_rows(self, df: pd.DataFrame, actions: list) -> pd.DataFrame:
        """Remove completely empty rows."""
        before = len(df)
        cleaned = df.dropna(how='all')
        after = len(cleaned)

        if before > after:
            actions.append({
                "operation": "remove_empty_rows",
                "column": None,
                "removed_rows": int(before - after),
                "reason": "Removed completely empty rows"
            })

        return cleaned.reset_index(drop=True)

    def _add_silver_metadata(
        self,
        df: pd.DataFrame,
        table_name: str,
        original_rows: int,
        final_rows: int
    ) -> pd.DataFrame:
        """Add Silver layer metadata columns."""
        cleaned = df.copy()

        # Add metadata columns
        cleaned['_silver_processed_at'] = datetime.utcnow()
        cleaned['_silver_source_table'] = table_name
        cleaned['_silver_row_number'] = range(1, len(cleaned) + 1)
        cleaned['_silver_retention_rate'] = final_rows / original_rows if original_rows > 0 else 0

        return cleaned


class BatchSilverProcessor:
    """Process multiple Bronze tables to Silver layer."""

    def __init__(self, bronze_db: Path | str, silver_db: Path | str, config: Optional[dict] = None):
        self.bronze_db = Path(bronze_db)
        self.silver_db = Path(silver_db)
        self.cleaner = SilverCleaner(config)
        self.silver_db.parent.mkdir(parents=True, exist_ok=True)

    def process_all_tables(self) -> dict[str, Any]:
        """Process all Bronze tables to Silver."""
        import duckdb

        # Get Bronze tables - use explicit catalog
        bronze_db_name = self.bronze_db.stem
        bronze_conn = duckdb.connect(str(self.bronze_db))
        bronze_tables = bronze_conn.execute(f"""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'bronze' AND table_catalog = '{bronze_db_name}'
        """).fetchall()
        bronze_conn.close()

        results = {
            'processed': [],
            'failed': [],
            'audits': {}
        }

        silver_conn = duckdb.connect(str(self.silver_db))
        # Create schema - will use default catalog
        conn = duckdb.connect(str(self.silver_db))
        conn.execute("CREATE SCHEMA IF NOT EXISTS silver")
        conn.close()

        for (table_name,) in bronze_tables:
            try:
                # Read from Bronze - tables are in bronze schema with explicit catalog
                bronze_conn = duckdb.connect(str(self.bronze_db))
                db_name = self.bronze_db.stem
                df = bronze_conn.execute(
                    f'SELECT * FROM {db_name}.bronze."{table_name}"'
                ).df()
                bronze_conn.close()

                # Clean for Silver
                cleaned_df, audit = self.cleaner.clean_dataframe(df, table_name)

                # Save to Silver - use explicit catalog.schema notation
                silver_conn = duckdb.connect(str(self.silver_db))
                silver_db_name = self.silver_db.stem

                # Build column definitions
                col_defs = ", ".join([f'"{col}" {self._get_duckdb_type(dtype)}' for col, dtype in cleaned_df.dtypes.items()])

                # Drop and create table with explicit catalog.schema notation
                silver_conn.execute(f'DROP TABLE IF EXISTS {silver_db_name}.silver.{table_name}')
                silver_conn.execute(f'CREATE TABLE {silver_db_name}.silver.{table_name} ({col_defs})')

                # Insert data
                silver_conn.register('df_data', cleaned_df)
                silver_conn.execute(f'INSERT INTO {silver_db_name}.silver.{table_name} SELECT * FROM df_data')

                silver_conn.commit()
                silver_conn.close()

                results['processed'].append(table_name)
                results['audits'][table_name] = audit

                logger.info(f"Silver processed: {table_name} ({len(df)} -> {len(cleaned_df)} rows)")

            except Exception as e:
                logger.error(f"Failed to process {table_name}: {e}")
                results['failed'].append({'table': table_name, 'error': str(e)})

        silver_conn.close()
        return results

    def _get_duckdb_type(self, pandas_dtype) -> str:
        """Convert pandas dtype to DuckDB type."""
        dtype_str = str(pandas_dtype).lower()
        if 'int' in dtype_str:
            return 'BIGINT'
        elif 'float' in dtype_str or 'double' in dtype_str:
            return 'DOUBLE'
        elif 'bool' in dtype_str:
            return 'BOOLEAN'
        elif 'datetime' in dtype_str or 'date' in dtype_str:
            return 'TIMESTAMP'
        else:
            return 'VARCHAR'

    def process_table(self, table_name: str) -> dict[str, Any]:
        """Process single Bronze table to Silver."""
        import duckdb

        bronze_conn = duckdb.connect(str(self.bronze_db))
        bronze_db_name = self.bronze_db.stem
        df = bronze_conn.execute(
            f'SELECT * FROM {bronze_db_name}.bronze."{table_name}"'
        ).df()
        bronze_conn.close()

        cleaned_df, audit = self.cleaner.clean_dataframe(df, table_name)

        silver_conn = duckdb.connect(str(self.silver_db))
        silver_db_name = self.silver_db.stem

        # Build column definitions
        col_defs = ", ".join([f'"{col}" {self._get_duckdb_type(dtype)}' for col, dtype in cleaned_df.dtypes.items()])

        # Drop and create table with explicit catalog.schema notation
        silver_conn.execute(f'DROP TABLE IF EXISTS {silver_db_name}.silver."{table_name}"')
        silver_conn.execute(f'CREATE TABLE {silver_db_name}.silver."{table_name}" ({col_defs})')

        # Register and insert
        silver_conn.register('df_data', cleaned_df)
        silver_conn.execute(f'INSERT INTO {silver_db_name}.silver."{table_name}" SELECT * FROM df_data')

        silver_conn.commit()
        silver_conn.close()

        return audit
