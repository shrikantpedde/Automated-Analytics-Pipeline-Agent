"""Bounded column selection and cardinality checks for presentation aggregates."""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.analytics_guardrails import classify_column_role, is_internal_column


PRESENTATION_COLUMN_LIMIT = 30
WIDE_SCHEMA_THRESHOLD = 35
HIGH_CARDINALITY_DISTINCT = 500
HIGH_CARDINALITY_UNIQUE_RATIO = 0.5


def is_high_cardinality(series: pd.Series, name: str | None = None) -> bool:
    """Identify identifier-like categoricals before building frequency tables."""
    non_null = int(series.notna().sum())
    if not non_null:
        return False
    distinct = int(series.nunique(dropna=True))
    if distinct <= HIGH_CARDINALITY_DISTINCT or distinct / non_null <= HIGH_CARDINALITY_UNIQUE_RATIO:
        return False
    if pd.api.types.is_numeric_dtype(series):
        if name is None:
            return False
        role = classify_column_role(str(name), series.dropna().head(100).tolist(), str(series.dtype))
        return role == "identifier"
    return True


def analytical_dimensions(frame: pd.DataFrame, dimensions: list[str]) -> list[str]:
    """Keep only dimensions whose full available sample supports useful aggregation."""
    selected: list[str] = []
    for name in dimensions:
        if name not in frame.columns or is_internal_column(str(name)):
            continue
        series = frame[name]
        role = classify_column_role(str(name), series.dropna().head(100).tolist(), str(series.dtype))
        if role in {"identifier", "internal_metadata", "free_text", "lifecycle_status", "pii", "sensitive"}:
            continue
        if is_high_cardinality(series, str(name)):
            continue
        selected.append(name)
    return selected


def presentation_columns(
    frame: pd.DataFrame,
    safe_columns: list[str],
    fields: Any,
    *,
    limit: int = PRESENTATION_COLUMN_LIMIT,
    wide_threshold: int = WIDE_SCHEMA_THRESHOLD,
) -> list[str]:
    """Rank dashboard and summary-table fields without shrinking exported data."""
    available = [
        name for name in safe_columns
        if name in frame.columns and not is_internal_column(str(name))
    ]
    if len(available) <= wide_threshold:
        return available

    priority: dict[str, float] = {}

    def eligible_dimension(name: Any) -> bool:
        if name not in available or is_high_cardinality(frame[name], str(name)):
            return False
        role = classify_column_role(str(name), frame[name].dropna().head(100).tolist(), str(frame[name].dtype))
        return role not in {"identifier", "internal_metadata", "free_text", "lifecycle_status", "pii", "sensitive"}

    def promote(name: Any, score: float) -> None:
        if name in available:
            priority[str(name)] = max(priority.get(str(name), float("-inf")), score)

    promote(getattr(fields, "metric", None), 10_000.0)
    promote(getattr(fields, "date", None), 9_500.0)
    for index, name in enumerate(getattr(fields, "dims", []) or []):
        if eligible_dimension(name):
            promote(name, 9_000.0 - index)
    for name, score in ((getattr(fields, "entity", None), 8_000.0), (getattr(fields, "order", None), 7_900.0)):
        if eligible_dimension(name):
            promote(name, score)
    for index, name in enumerate(getattr(fields, "measures", []) or []):
        promote(name, 7_000.0 - index)
    for index, name in enumerate(getattr(fields, "secondary", []) or []):
        if eligible_dimension(name):
            promote(name, 6_000.0 - index)

    for name in available:
        series = frame[name]
        if is_high_cardinality(series, str(name)):
            continue
        role = classify_column_role(str(name), series.dropna().head(100).tolist(), str(series.dtype))
        if role in {"identifier", "internal_metadata", "free_text", "lifecycle_status", "pii", "sensitive"}:
            continue
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            promote(name, 4_000.0 - len(priority) / 10_000)
        elif 1 < int(series.nunique(dropna=True)) <= HIGH_CARDINALITY_DISTINCT:
            promote(name, 3_000.0 - len(priority) / 10_000)

    ranked = sorted(priority, key=lambda name: (-priority[name], available.index(name)))
    return ranked[:limit]
