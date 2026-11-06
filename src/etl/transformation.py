"""Transformation module for deterministic data cleaning."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

from agent.cleaner import clean_frame, _parse_currency_text, NULL_WORDS, _is_id

# Date column detection
_DATE_TOKENS = {"date", "time", "timestamp", "created", "updated"}
_DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y",
    "%m-%d-%Y", "%Y/%m/%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y",
    "%m.%d.%Y", "%Y.%m.%d",
)


def _is_date_column(column_name: str) -> bool:
    """Identify date/time fields without matching unrelated names like 'format'."""
    name = column_name.casefold()
    tokens = set(re.split(r"[^a-z0-9]+", name))
    return bool(tokens.intersection(_DATE_TOKENS)) or name.endswith("_at")


def _convert_date_column(series: pd.Series) -> pd.Series:
    """Convert date column to datetime with multiple format support."""
    def parse_date(val):
        if pd.isna(val):
            return pd.NaT
        s = str(val).strip()
        for date_format in _DATE_FORMATS:
            try:
                return pd.Timestamp(datetime.strptime(s, date_format))
            except ValueError:
                continue
        return pd.NaT

    return series.apply(parse_date)


def transform_dataframe(
    df: pd.DataFrame,
    table_name: str,
    config: dict[str, Any] | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Apply deterministic cleaning transformations to a DataFrame.

    Args:
        df: Input DataFrame to clean
        table_name: Name of the table (for logging)
        config: Optional configuration dict with keys:
            - null_tokens: Set of strings to treat as null
            - date_formats: Additional date formats to try
            - standardize_categories: Whether to apply fuzzy category standardization

    Returns:
        Tuple of (cleaned DataFrame, audit dict with actions, rows_before, rows_after, quality_metrics)
    """
    config = config or {}
    clean = df.copy(deep=True)
    actions: list[dict[str, Any]] = []
    rows_before = len(clean)

    # 1. Text normalization: trim whitespace, normalize null tokens
    for col in clean.columns:
        series = clean[col]
        if pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.StringDtype):
            before = series.astype("string")
            trimmed = before.str.strip().str.replace(r"\s+", " ", regex=True)

            null_words = config.get("null_tokens", NULL_WORDS)
            null_mask = trimmed.str.lower().isin(null_words)
            trimmed = trimmed.mask(null_mask)

            changed = int((before.fillna("<NA>") != trimmed.fillna("<NA>")).sum())
            if changed:
                examples = before[before.fillna("<NA>") != trimmed.fillna("<NA>")].head(3).tolist()
                clean[col] = trimmed
                actions.append({
                    "operation": "normalize_text",
                    "column": col,
                    "affected_cells": changed,
                    "reason": "Trim whitespace and normalize common missing-value tokens.",
                    "examples": [str(x) for x in examples]
                })

            # 2. Currency/percentage parsing for non-ID columns
            if not _is_id(col):
                values = clean[col]
                nonnull = values.notna().sum()
                if nonnull:
                    numeric = _parse_currency_text(values)
                    ratio = float(numeric.notna().sum() / nonnull)
                    if ratio >= 0.95:
                        lost = int((values.notna() & numeric.isna()).sum())
                        clean[col] = numeric
                        actions.append({
                            "operation": "convert_numeric",
                            "column": col,
                            "affected_cells": int(nonnull),
                            "reason": f"At least 95% of nonmissing sample values parsed as numeric ({ratio:.1%}).",
                            "new_missing_cells": lost
                        })
                        continue

                    # 3. Date parsing for date-like columns
                    date_values = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
                    date_ratio = float(date_values.notna().sum() / nonnull)
                    date_name = any(word in col.lower() for word in ("date", "time", "created", "updated"))
                    if (date_name or _is_date_column(col)) and date_ratio >= 0.8:
                        lost = int((values.notna() & date_values.isna()).sum())
                        clean[col] = date_values.dt.tz_localize(None) if date_values.dt.tz else date_values
                        actions.append({
                            "operation": "convert_datetime",
                            "column": col,
                            "affected_cells": int(nonnull),
                            "reason": f"Date-like column; {date_ratio:.1%} parsed successfully.",
                            "new_missing_cells": lost
                        })

    # 4. Remove completely empty rows
    empty_rows = int(clean.isna().all(axis=1).sum())
    if empty_rows:
        clean = clean.dropna(how="all").reset_index(drop=True)
        actions.append({
            "operation": "drop_empty_rows",
            "column": None,
            "affected_rows": empty_rows,
            "reason": "Rows with no values contain no usable observations."
        })

    # 5. Remove exact duplicate rows
    dupes = int(clean.duplicated().sum())
    if dupes:
        preview = clean.loc[clean.duplicated(keep="first")].head(3).astype("string").fillna("<NA>").to_dict(orient="records")
        clean = clean.drop_duplicates(keep="first").reset_index(drop=True)
        actions.append({
            "operation": "remove_exact_duplicates",
            "column": None,
            "affected_rows": dupes,
            "reason": "Exact duplicate rows were previewed and removed; non-identical key collisions are preserved.",
            "preview": preview
        })

    rows_after = len(clean)

    # Quality metrics
    quality_metrics = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_before - rows_after,
        "columns": int(clean.shape[1]),
        "null_cells": int(clean.isna().sum().sum()),
        "memory_mb": round(clean.memory_usage(deep=True).sum() / (1024 * 1024), 2)
    }

    audit = {
        "table_name": table_name,
        "actions": actions,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "quality_metrics": quality_metrics,
        "retention_rate": rows_after / rows_before if rows_before > 0 else 1.0
    }

    return clean, audit