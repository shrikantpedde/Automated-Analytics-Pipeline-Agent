"""Like-for-like year-over-year comparison.

Comparing a full calendar year with a partial one (e.g. 2010 vs 2011 when 2011 ends on 9 December) understates growth
and can flip its sign. This helper finds the latest two consecutive calendar years, drops the trailing month when it is
only partly observed, and compares the months present in BOTH years (e.g. Jan-Nov vs Jan-Nov).
"""
from __future__ import annotations

import calendar
from datetime import date, datetime
from typing import Any

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fiscal_year_number(year: int, month: int, start_month: int = 1) -> int:
    """Return fiscal start-year identifier (calendar year when start_month=1)."""
    sm = max(1, min(12, int(start_month or 1)))
    if sm == 1:
        return int(year)
    return int(year) if int(month) >= sm else int(year) - 1


def fiscal_month_index(month: int, start_month: int = 1) -> int:
    """Return 1-indexed month position within the fiscal year (1=start_month .. 12)."""
    sm = max(1, min(12, int(start_month or 1)))
    return ((int(month) - sm) % 12) + 1


def fiscal_quarter_number(month: int, start_month: int = 1) -> int:
    """Return fiscal quarter 1..4 aligned to fiscal_year_start_month."""
    return (fiscal_month_index(month, start_month) - 1) // 3 + 1


def fiscal_year_label(
    year: int,
    month: int | None = None,
    start_month: int = 1,
    *,
    short: bool = True,
) -> str:
    """Format canonical fiscal year label (e.g. 'FY2025-26' when start_month=4)."""
    sm = max(1, min(12, int(start_month or 1)))
    fy_start = int(year) if month is None else fiscal_year_number(year, month, sm)
    if sm == 1:
        return f"FY{fy_start}" if short else f"FY{fy_start} (Jan\u2013Dec)"
    fy_end = fy_start + 1
    end_month = sm - 1
    if short:
        return f"FY{fy_start}-{str(fy_end)[-2:]}"
    return f"FY{fy_start}-{str(fy_end)[-2:]} ({_MONTHS[sm - 1]}\u2013{_MONTHS[end_month - 1]})"


def fiscal_quarter_label(year: int, month: int, start_month: int = 1) -> str:
    """Format canonical fiscal quarter label (e.g. 'FY2025-26 Q1')."""
    return f"{fiscal_year_label(year, month, start_month, short=True)} Q{fiscal_quarter_number(month, start_month)}"


def fiscal_year_duckdb_sql(date_expr: str, start_month: int = 1) -> str:
    """Return a pure DuckDB SQL expression emitting canonical fiscal year labels."""
    sm = max(1, min(12, int(start_month or 1)))
    if sm == 1:
        return f"'FY' || CAST(EXTRACT(YEAR FROM {date_expr})::INTEGER AS VARCHAR)"
    fy_start_expr = (
        f"(CASE WHEN EXTRACT(MONTH FROM {date_expr})::INTEGER >= {sm} "
        f"THEN EXTRACT(YEAR FROM {date_expr})::INTEGER "
        f"ELSE EXTRACT(YEAR FROM {date_expr})::INTEGER - 1 END)"
    )
    return (
        f"'FY' || CAST({fy_start_expr} AS VARCHAR) || '-' || "
        f"RIGHT(CAST({fy_start_expr} + 1 AS VARCHAR), 2)"
    )


def month_span_label(months: list[int], fiscal_year_start_month: int = 1) -> str:
    sm = max(1, min(12, int(fiscal_year_start_month or 1)))
    unique_months = sorted(set(months), key=lambda m: fiscal_month_index(m, sm))
    if not unique_months:
        return ""
    runs: list[tuple[int, int]] = []
    start = prev = unique_months[0]
    for m in unique_months[1:]:
        if fiscal_month_index(m, sm) == fiscal_month_index(prev, sm) + 1:
            prev = m
            continue
        runs.append((start, prev))
        start = prev = m
    runs.append((start, prev))
    return ", ".join(_MONTHS[a - 1] if a == b else f"{_MONTHS[a - 1]}\u2013{_MONTHS[b - 1]}" for a, b in runs)


def compute_like_for_like(
    monthly: dict[tuple[int, int], float],
    max_date: date | datetime,
    *,
    tolerance_days: int = 2,
    fiscal_year_start_month: int = 1,
) -> dict[str, Any] | None:
    """``monthly`` maps (year, month) -> total. Returns growth plus how it was measured, or None if not computable."""
    if not monthly:
        return None
    sm = max(1, min(12, int(fiscal_year_start_month or 1)))
    fiscal_monthly: dict[tuple[int, int], tuple[int, float]] = {}
    for (cal_y, cal_m), val in monthly.items():
        fy = fiscal_year_number(int(cal_y), int(cal_m), sm)
        fm = fiscal_month_index(int(cal_m), sm)
        fiscal_monthly[(fy, fm)] = (int(cal_m), float(val))

    fyears = sorted({fy for fy, _ in fiscal_monthly})
    if len(fyears) < 2:
        return None
    latest_fy, prior_fy = fyears[-1], fyears[-2]
    if latest_fy - prior_fy != 1:
        return {
            "status": "non_consecutive",
            "latest_year": latest_fy,
            "prior_year": prior_fy,
            "fiscal_year_start_month": sm,
        }
    last_fy = fiscal_year_number(max_date.year, max_date.month, sm)
    last_fm = fiscal_month_index(max_date.month, sm)
    last_ym = (last_fy, last_fm)
    days_in = calendar.monthrange(max_date.year, max_date.month)[1]
    last_month_partial = max_date.day < days_in - tolerance_days
    latest_fms = {fm for (fy, fm) in fiscal_monthly if fy == latest_fy and not (last_month_partial and (fy, fm) == last_ym)}
    prior_fms = {fm for (fy, fm) in fiscal_monthly if fy == prior_fy}
    common_fms = sorted(latest_fms & prior_fms)
    if not common_fms:
        return None
    common_cal_months = [fiscal_monthly[(latest_fy, fm)][0] for fm in common_fms]
    latest_total = sum(fiscal_monthly[(latest_fy, fm)][1] for fm in common_fms)
    prior_total = sum(fiscal_monthly[(prior_fy, fm)][1] for fm in common_fms)
    if not prior_total:
        return None
    full_latest = len(latest_fms) == 12 and not (last_month_partial and last_ym[0] == latest_fy)
    full_prior = len(prior_fms) == 12
    basis = "full_year" if (full_latest and full_prior and len(common_fms) == 12) else "like_for_like"
    return {
        "status": "ok",
        "basis": basis,
        "growth": latest_total / prior_total - 1,
        "latest_year": latest_fy,
        "prior_year": prior_fy,
        "latest_fy_label": fiscal_year_label(latest_fy, None, sm, short=True) if sm != 1 else str(latest_fy),
        "prior_fy_label": fiscal_year_label(prior_fy, None, sm, short=True) if sm != 1 else str(prior_fy),
        "fiscal_year_start_month": sm,
        "months": common_cal_months,
        "months_label": month_span_label(common_cal_months, sm),
        "latest_total": latest_total,
        "prior_total": prior_total,
        "latest_data_ends": max_date.strftime("%Y-%m-%d"),
        "latest_year_partial": not full_latest,
        "dropped_partial_month": (_MONTHS[max_date.month - 1] + f" {max_date.year}") if last_month_partial else None,
    }


def like_for_like_from_duckdb(
    con: Any,
    table: str,
    date_expr: str,
    value_expr: str,
    *,
    fiscal_year_start_month: int = 1,
) -> dict[str, Any] | None:
    rows = con.execute(
        f"SELECT EXTRACT(YEAR FROM {date_expr})::INTEGER, EXTRACT(MONTH FROM {date_expr})::INTEGER, SUM({value_expr}) "
        f"FROM {table} WHERE {date_expr} IS NOT NULL AND {value_expr} IS NOT NULL GROUP BY 1, 2"
    ).fetchall()
    top = con.execute(f"SELECT MAX({date_expr}) FROM {table} WHERE {date_expr} IS NOT NULL").fetchall()[0][0]
    if top is None:
        return None
    monthly = {(int(y), int(m)): float(v or 0.0) for y, m, v in rows}
    return compute_like_for_like(monthly, top, fiscal_year_start_month=fiscal_year_start_month)
