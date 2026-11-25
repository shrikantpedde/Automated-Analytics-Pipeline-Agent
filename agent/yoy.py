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


def month_span_label(months: list[int]) -> str:
    months = sorted(set(months))
    if not months:
        return ""
    runs: list[tuple[int, int]] = []
    start = prev = months[0]
    for m in months[1:]:
        if m == prev + 1:
            prev = m
            continue
        runs.append((start, prev))
        start = prev = m
    runs.append((start, prev))
    return ", ".join(_MONTHS[a - 1] if a == b else f"{_MONTHS[a - 1]}\u2013{_MONTHS[b - 1]}" for a, b in runs)


def compute_like_for_like(monthly: dict[tuple[int, int], float], max_date: date | datetime, *, tolerance_days: int = 2) -> dict[str, Any] | None:
    """``monthly`` maps (year, month) -> total. Returns growth plus how it was measured, or None if not computable."""
    if not monthly:
        return None
    years = sorted({y for y, _ in monthly})
    if len(years) < 2:
        return None
    latest, prior = years[-1], years[-2]
    if latest - prior != 1:
        return {"status": "non_consecutive", "latest_year": latest, "prior_year": prior}
    last_ym = (max_date.year, max_date.month)
    days_in = calendar.monthrange(max_date.year, max_date.month)[1]
    last_month_partial = max_date.day < days_in - tolerance_days
    latest_months = {m for (y, m) in monthly if y == latest and not (last_month_partial and (y, m) == last_ym)}
    prior_months = {m for (y, m) in monthly if y == prior}
    common = sorted(latest_months & prior_months)
    if not common:
        return None
    latest_total = sum(monthly[(latest, m)] for m in common)
    prior_total = sum(monthly[(prior, m)] for m in common)
    if not prior_total:
        return None
    full_latest = len(latest_months) == 12 and not (last_month_partial and last_ym[0] == latest)
    full_prior = len(prior_months) == 12
    basis = "full_year" if (full_latest and full_prior and len(common) == 12) else "like_for_like"
    return {
        "status": "ok", "basis": basis, "growth": latest_total / prior_total - 1, "latest_year": latest, "prior_year": prior,
        "months": common, "months_label": month_span_label(common), "latest_total": latest_total, "prior_total": prior_total,
        "latest_data_ends": max_date.strftime("%Y-%m-%d"), "latest_year_partial": not full_latest,
        "dropped_partial_month": (_MONTHS[last_ym[1] - 1] + f" {last_ym[0]}") if last_month_partial else None,
    }


def like_for_like_from_duckdb(con: Any, table: str, date_expr: str, value_expr: str) -> dict[str, Any] | None:
    rows = con.execute(
        f"SELECT EXTRACT(YEAR FROM {date_expr})::INTEGER, EXTRACT(MONTH FROM {date_expr})::INTEGER, SUM({value_expr}) "
        f"FROM {table} WHERE {date_expr} IS NOT NULL AND {value_expr} IS NOT NULL GROUP BY 1, 2"
    ).fetchall()
    top = con.execute(f"SELECT MAX({date_expr}) FROM {table} WHERE {date_expr} IS NOT NULL").fetchall()[0][0]
    if top is None:
        return None
    monthly = {(int(y), int(m)): float(v or 0.0) for y, m, v in rows}
    return compute_like_for_like(monthly, top)
