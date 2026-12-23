"""Shared skewness-aware robust outlier bounds helper used by both cleaning and DQ audits."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def compute_robust_bounds_from_stats(stats: dict[str, Any]) -> tuple[float, float, str] | None:
    """Compute identical outlier fences from pre-aggregated summary statistics.

    Rules (shared across ``analysis_ready.py`` and ``data_quality.py``):
    - Requires ``count >= 5`` and finite ``q1`` / ``q3`` (and ``nunique > 2`` when known).
    - ``count >= 30`` and ``skew > 1.0`` and ``minimum >= 0.0`` -> upper-tail log-MAD / P99.5
      (lower bound anchored at ``0.0`` to avoid false lower-bound flags).
    - ``abs(skew) > 1.0`` (including small skewed ``5 <= count < 30``) with positive ``mad`` ->
      robust MAD 3.5 (clamped ``lower >= 0.0`` when ``minimum >= 0.0``).
    - Roughly symmetric (``abs(skew) <= 1.0``) -> Tukey ``IQR 1.5x`` (clamped at ``0.0`` when non-negative).
    """
    count = int(stats.get("count") or 0)
    q1 = stats.get("q1")
    q3 = stats.get("q3")
    if count < 5 or q1 is None or q3 is None:
        return None
    nunique = stats.get("nunique")
    if nunique is not None and int(nunique) <= 2:
        return None
    q1 = float(q1)
    q3 = float(q3)
    if not (math.isfinite(q1) and math.isfinite(q3)):
        return None
    iqr = q3 - q1
    skew_raw = stats.get("skew")
    try:
        skew = float(skew_raw) if skew_raw is not None else 0.0
    except (TypeError, ValueError):
        skew = 0.0
    if not math.isfinite(skew):
        skew = 0.0
    minimum = float(stats.get("minimum") or 0.0)

    if count >= 30 and skew > 1.0 and minimum >= 0.0:
        p995 = float(stats.get("p995") if stats.get("p995") is not None else q3)
        log_med = stats.get("log_med")
        log_mad = stats.get("log_mad")
        if log_med is not None and log_mad is not None and float(log_mad) > 0.0:
            upper = max(p995, math.expm1(min(700.0, float(log_med) + 3.5 * float(log_mad) / 0.6745)))
        else:
            upper = p995
        return 0.0, float(upper), f"upper-tail log-MAD / P99.5 (skew {skew:.1f})"

    mad = stats.get("mad")
    if abs(skew) > 1.0 and mad is not None and float(mad) > 0.0:
        half_width = 3.5 * float(mad) / 0.6745
        median = float(stats["median"])
        lower = max(0.0, median - half_width) if minimum >= 0.0 else (median - half_width)
        return float(lower), float(median + half_width), f"MAD 3.5 (skew {skew:.1f})"

    if abs(skew) > 1.0 and count >= 30 and minimum >= 0.0 and stats.get("p995") is not None:
        p995 = float(stats["p995"])
        if math.isfinite(p995) and p995 > q3:
            return 0.0, p995, f"upper-tail P99.5 (skew {skew:.1f})"

    if iqr <= 0.0 or not math.isfinite(iqr):
        return None
    lower = max(0.0, q1 - 1.5 * iqr) if minimum >= 0.0 else (q1 - 1.5 * iqr)
    return float(lower), float(q3 + 1.5 * iqr), "IQR 1.5x"


def compute_robust_bounds_from_series(series: pd.Series) -> dict[str, Any] | None:
    """Compute summary stats and robust outlier bounds from an in-memory numeric Series."""
    s = pd.to_numeric(series, errors="coerce").replace([float("inf"), float("-inf")], pd.NA).dropna()
    count = int(len(s))
    if count < 5:
        return None
    nunique = int(s.nunique())
    if nunique <= 2:
        return None
    q1 = float(s.quantile(0.25))
    median = float(s.median())
    q3 = float(s.quantile(0.75))
    minimum = float(s.min())
    maximum = float(s.max())
    p995 = float(s.quantile(0.995))
    skew = float(s.skew()) if count >= 5 else 0.0
    if not math.isfinite(skew):
        skew = 0.0
    mad = float((s - median).abs().median())
    log_med = None
    log_mad = None
    if minimum >= 0.0:
        non_neg = s[s >= 0.0]
        if len(non_neg) > 0:
            log_s = (non_neg + 1.0).map(math.log)
            log_med = float(log_s.median())
            log_mad = float((log_s - log_med).abs().median())
    stats = {
        "count": count,
        "nunique": nunique,
        "minimum": minimum,
        "maximum": maximum,
        "median": median,
        "q1": q1,
        "q3": q3,
        "skew": skew,
        "p995": p995,
        "mad": mad,
        "log_med": log_med,
        "log_mad": log_mad,
    }
    bounds = compute_robust_bounds_from_stats(stats)
    if bounds is None:
        return None
    lower, upper, method = bounds
    outliers = int(((s < lower) | (s > upper)).sum())
    return {
        "count": count,
        "skewness": round(skew, 3),
        "lower": lower,
        "upper": upper,
        "method": method,
        "flagged_count": outliers,
        "flag_rate_pct": round(outliers * 100.0 / count, 3),
    }
