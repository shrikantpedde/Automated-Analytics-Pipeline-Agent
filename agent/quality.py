from __future__ import annotations
from typing import Any
import pandas as pd

def quality_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    cells = max(1, frame.shape[0] * frame.shape[1])
    missing = int(frame.isna().sum().sum())
    null_tokens = {"", "n/a", "na", "null", "none", "nan", "-", "?"}
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.StringDtype):
            missing += int(series.dropna().astype("string").str.strip().str.lower().isin(null_tokens).sum())
    duplicates = int(frame.duplicated().sum())
    return {"rows": int(len(frame)), "columns": int(frame.shape[1]), "missing_cells": missing,
            "missing_pct": round(100 * missing / cells, 2), "exact_duplicate_rows": duplicates,
            "memory_mb": round(frame.memory_usage(deep=True).sum() / (1024 * 1024), 2)}

def check_cleaning_invariants(rows_before: int, rows_after: int, actions: list[dict[str, Any]]) -> dict[str, Any]:
    explained = sum(int(a.get("affected_rows", 0) or 0) for a in actions)
    dropped = rows_before - rows_after
    ok = dropped >= 0 and dropped == explained
    return {"passed": ok, "rows_before": rows_before, "rows_after": rows_after,
            "rows_dropped": dropped, "documented_rows_dropped": explained,
            "message": "Every removed row is accounted for in the cleaning audit." if ok else "Row-count change does not match the cleaning audit."}
