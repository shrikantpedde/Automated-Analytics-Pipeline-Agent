from __future__ import annotations
import re
from typing import Any
import pandas as pd

def validate_frame(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate table shape and report mixed-type drift without discarding rows."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a tabular DataFrame.")
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("The dataset has no data rows or columns.")
    if frame.columns.has_duplicates:
        duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
        raise ValueError(f"Column names must be unique before analysis. Duplicates: {duplicates[:5]}")
    if len(frame.columns) > 1000:
        raise ValueError("The dataset has more than 1,000 columns; reduce its width before analysis.")
    warnings: list[dict[str, Any]] = []
    mixed: list[dict[str, Any]] = []
    for col in frame.columns:
        s = frame[col]
        if s.dtype == "object" or isinstance(s.dtype, pd.StringDtype):
            sample = s.dropna().head(5000)
            kinds = {type(v).__name__ for v in sample}
            if len(kinds) > 1:
                mixed.append({"column": str(col), "observed_types": sorted(kinds), "sample_rows_checked": int(len(sample))})
            text = sample.astype("string").str.strip()
            number_ratio = pd.to_numeric(text.str.replace(",", "", regex=False), errors="coerce").notna().mean() if len(text) else 0
            date_ratio = pd.to_datetime(text, errors="coerce", format="mixed", utc=True).notna().mean() if len(text) else 0
            if 0.2 < number_ratio < 0.9:
                warnings.append({"column": str(col), "kind": "mixed_numeric_text", "numeric_parse_ratio": round(float(number_ratio), 3)})
            if 0.2 < date_ratio < 0.9:
                warnings.append({"column": str(col), "kind": "mixed_date_text", "date_parse_ratio": round(float(date_ratio), 3)})
    return {"rows": int(len(frame)), "columns": int(len(frame.columns)), "duplicate_column_names": [],
            "mixed_python_types": mixed, "schema_drift_warnings": warnings,
            "null_cells": int(frame.isna().sum().sum())}

def normalize_column_names(columns: list[Any]) -> list[str]:
    result: list[str] = []
    counts: dict[str, int] = {}
    for value in columns:
        key = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip()).strip("_").lower() or "column"
        counts[key] = counts.get(key, 0) + 1
        result.append(key if counts[key] == 1 else f"{key}_{counts[key]}")
    return result
