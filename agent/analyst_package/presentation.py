"""Bounded column selection and cardinality checks for presentation aggregates."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.analytics_guardrails import classify_column_role, is_internal_column


PRESENTATION_COLUMN_LIMIT = 30
WIDE_SCHEMA_THRESHOLD = 35
HIGH_CARDINALITY_DISTINCT = 500
HIGH_CARDINALITY_UNIQUE_RATIO = 0.5


def _is_analysis_diagnostic(name: str) -> bool:
    return bool(re.search(r"_(?:analysis|missing_flag|outlier_flag|raw_audit)(?:_\d+)?$", str(name), re.IGNORECASE))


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
        if name not in frame.columns or is_internal_column(str(name)) or _is_analysis_diagnostic(str(name)):
            continue
        series = frame[name]
        role = classify_column_role(str(name), series.dropna().head(100).tolist(), str(series.dtype))
        if role in {"identifier", "internal_metadata", "free_text", "lifecycle_status", "pii", "sensitive", "datetime"}:
            continue
        if re.fullmatch(r"(?:order_?|event_?|sale_?|invoice_?|transaction_?)?period", str(name), re.I):
            continue
        if is_high_cardinality(series, str(name)):
            continue
        selected.append(name)
    return selected


def dashboard_dimensions(frame: pd.DataFrame, preferred: list[str], *, limit: int = 5) -> list[str]:
    """Choose stable, business-facing filter dimensions before engineered fallbacks."""
    available = [
        str(name) for name in frame.columns
        if not is_internal_column(str(name)) and not _is_analysis_diagnostic(str(name))
    ]
    normalized = {name: "".join(ch for ch in name.casefold() if ch.isalnum()) for name in available}
    families = (
        ("category", lambda value: "categor" in value),
        ("geography", lambda value: any(token in value for token in ("state", "region", "country", "city"))),
        ("payment", lambda value: "payment" in value),
        ("status", lambda value: value.endswith("orderstatus") or value == "status"),
        ("segment", lambda value: any(token in value for token in ("segment", "tier", "channel", "group"))),
    )
    preferred_rank = {str(name): index for index, name in enumerate(preferred)}

    def usable(name: str, *, lifecycle_status: bool = False) -> bool:
        series = frame[name]
        if pd.api.types.is_numeric_dtype(series) and int(series.nunique(dropna=True)) > 50:
            return False
        if is_high_cardinality(series, name):
            return False
        role = classify_column_role(name, series.dropna().head(100).tolist(), str(series.dtype))
        if role == "lifecycle_status":
            return lifecycle_status and (normalized[name].endswith("orderstatus") or normalized[name] == "status")
        if pd.api.types.is_numeric_dtype(series) and role == "numeric_measure":
            return False
        if re.fullmatch(r"(?:order|event|sale|invoice|transaction)?period", normalized[name]):
            return False
        return role not in {"identifier", "internal_metadata", "free_text", "pii", "sensitive", "datetime"}

    selected: list[str] = []
    for family, matches in families:
        candidates = [name for name in available if matches(normalized[name])]
        if family == "geography":
            candidates.sort(key=lambda name: (
                0 if "state" in normalized[name] or "region" in normalized[name] else
                1 if "country" in normalized[name] else 2,
                preferred_rank.get(name, len(preferred_rank)),
                available.index(name),
            ))
        elif family == "status":
            candidates.sort(key=lambda name: (
                0 if normalized[name].endswith("orderstatus") else 1,
                preferred_rank.get(name, len(preferred_rank)),
                available.index(name),
            ))
        elif family == "payment":
            candidates.sort(key=lambda name: (
                0 if any(token in normalized[name] for token in ("method", "type", "mode")) else 1,
                0 if not pd.api.types.is_numeric_dtype(frame[name]) else 1,
                preferred_rank.get(name, len(preferred_rank)),
                available.index(name),
            ))
        else:
            candidates.sort(key=lambda name: (preferred_rank.get(name, len(preferred_rank)), available.index(name)))
        usable_candidates = [name for name in candidates if usable(name, lifecycle_status=family == "status")]
        if usable_candidates:
            selected.append(usable_candidates[0])

    fallback_order = [str(name) for name in preferred if str(name) in available]
    fallback_order.extend(name for name in available if name not in fallback_order)
    for name in analytical_dimensions(frame, fallback_order):
        if name not in selected and usable(name, lifecycle_status=normalized.get(name, "").endswith("orderstatus")):
            selected.append(name)
        if len(selected) >= max(1, int(limit)):
            break
    return selected[:max(1, int(limit))]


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
        if name in frame.columns and not is_internal_column(str(name)) and not _is_analysis_diagnostic(str(name))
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
        if role in {"identifier", "internal_metadata", "free_text", "lifecycle_status", "pii", "sensitive", "datetime"}:
            continue
        if re.fullmatch(r"(?:order_?|event_?|sale_?|invoice_?|transaction_?)?period", str(name), re.I):
            continue
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            promote(name, 4_000.0 - len(priority) / 10_000)
        elif 1 < int(series.nunique(dropna=True)) <= HIGH_CARDINALITY_DISTINCT:
            promote(name, 3_000.0 - len(priority) / 10_000)

    ranked = sorted(priority, key=lambda name: (-priority[name], available.index(name)))
    return ranked[:limit]
