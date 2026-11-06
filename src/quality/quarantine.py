"""Record quarantine module for failed quality checks."""
from __future__ import annotations

from typing import Any

import pandas as pd


def quarantine_records(
    df: pd.DataFrame,
    failed_checks: list[dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate failed records into a quarantine DataFrame.

    Args:
        df: DataFrame to process
        failed_checks: List of check results with keys:
            - column: Column name
            - rule: Rule that failed
            - failed_indices: List of row indices that failed

    Returns:
        Tuple of (clean DataFrame, quarantined DataFrame)
    """
    if not failed_checks:
        return df.copy(), pd.DataFrame(columns=list(df.columns) + ["_quarantine_reason"])

    # Collect all failed indices with their reasons
    failed_with_reason = {}
    for check in failed_checks:
        col = check.get("column")
        rule = check.get("rule")
        indices = check.get("failed_indices", [])

        for idx in indices:
            if idx not in failed_with_reason:
                failed_with_reason[idx] = []
            failed_with_reason[idx].append(f"{col}:{rule}")

    # Create mask for failed rows
    failed_indices = set(failed_with_reason.keys())
    mask = pd.Series([i in failed_indices for i in range(len(df))], index=df.index)

    # Split into clean and quarantined
    clean_df = df[~mask].reset_index(drop=True)

    # Create quarantined DataFrame with reason column
    quarantined_df = df[mask].copy()
    quarantined_df["_quarantine_reason"] = [
        "; ".join(failed_with_reason.get(idx, []))
        for idx in quarantined_df.index
    ]
    quarantined_df = quarantined_df.reset_index(drop=True)

    return clean_df, quarantined_df


def detect_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    multiplier: float = 1.5
) -> dict[str, Any]:
    """
    Detect IQR outliers in a numeric column (flagging only, no removal).

    Args:
        df: DataFrame to analyze
        column: Column name to check
        multiplier: IQR multiplier (default 1.5 for outliers, 3.0 for extreme)

    Returns:
        Dict with outlier detection results
    """
    if column not in df.columns:
        return {"passed": True, "reason": "Column not found", "flagged_count": 0}

    if not pd.api.types.is_numeric_dtype(df[column]):
        return {"passed": True, "reason": "Column is not numeric", "flagged_count": 0}

    values = df[column].dropna()
    if len(values) == 0:
        return {"passed": True, "reason": "No non-null values", "flagged_count": 0}

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    outlier_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
    flagged_count = int(outlier_mask.sum())

    return {
        "column": column,
        "passed": True,  # Outliers are flagged, not failed
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "flagged_count": flagged_count,
        "flagged_pct": flagged_count / len(values) if len(values) > 0 else 0
    }