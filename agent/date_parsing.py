"""Deterministic multi-format date parsing shared by the pandas-side modules.

Why: ``pd.to_datetime(x, errors="coerce")`` infers ONE format from the first value, so a column that mixes
``2011-12-09 09:15:00``, ``12/31/2011`` and ``31/12/2011`` silently turns most rows into NaT; ``format="mixed"`` parses
everything but silently reads ``03/04/2024`` month-first even when the rest of the column is day-first.

This helper mirrors the DuckDB plan in ``multi_pipeline._date_parse_plan``:
  1. ISO-8601 first (identical result to the old behaviour for ISO data);
  2. otherwise every known format is scored on the column's distinct values; the best-scoring format wins and the
     others only fill values it cannot read (per-row fallback, like SQL COALESCE);
  3. ties between day-first and month-first (every value ambiguous) resolve day-first and are reported as ambiguous;
  4. whatever is still unparsed goes through ``format="mixed"`` as a last resort.
Parsing runs on distinct values, so a 1M-row timestamp column costs a fraction of a naive per-row parse.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

# Order is the tie-break priority (identical to multi_pipeline._DATE_FORMATS).
DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y",
    "%m-%d-%Y", "%Y/%m/%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y",
    "%m.%d.%Y", "%Y.%m.%d",
    # Date + time variants (24h and 12h). Without these a column such as '12/1/2010 8:26' or '31/01/2011 09:15' fails to parse
    # entirely. Day-first precedes month-first in every family (ties are reported as ambiguous).
    "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M",
    "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M", "%m-%d-%Y %H:%M:%S", "%m-%d-%Y %H:%M",
    "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%m.%d.%Y %H:%M:%S", "%m.%d.%Y %H:%M",
    "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M",
    "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M %p", "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p",
    "%d %b %Y %H:%M", "%d %B %Y %H:%M", "%b %d, %Y %I:%M %p", "%B %d, %Y %I:%M %p",
)


def _attempt(text: pd.Series, fmt: str, utc: bool) -> pd.Series:
    try:
        return pd.to_datetime(text, errors="coerce", format=fmt, utc=utc)
    except (ValueError, TypeError):
        return pd.Series(pd.NaT, index=text.index)


def parse_dates_report(values: Any, *, utc: bool = False) -> tuple[pd.Series, dict[str, Any]]:
    """Return (parsed datetimes aligned to ``values``, report with formats used / parse counts / ambiguity)."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    report: dict[str, Any] = {"formats": [], "ambiguous_day_month": False, "non_empty": 0, "parsed": 0, "unparsed_examples": []}
    if pd.api.types.is_datetime64_any_dtype(series):
        out = series
        if utc and getattr(out.dt, "tz", None) is None:
            out = out.dt.tz_localize("UTC")
        report.update(non_empty=int(series.notna().sum()), parsed=int(series.notna().sum()), formats=["native datetime"])
        return out, report

    text = series.astype("string").str.strip()
    text = text.where(text.ne(""))
    uniques = pd.Series(text.dropna().unique(), dtype="string")
    report["non_empty"] = int(text.notna().sum())
    if uniques.empty:
        empty = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]" if utc else "datetime64[ns]")
        return empty, report

    # 1) ISO-8601 (also covers offsets / 'T' separators).
    parsed = _attempt(uniques, "ISO8601", utc)
    best = parsed
    used: list[str] = []
    if parsed.notna().sum() >= 0.99 * len(uniques):
        used.append("ISO8601")
    else:
        # 2) Score every known format on the distinct values; best format wins, others fill gaps.
        scored: list[tuple[int, int, str, pd.Series]] = []
        for idx, fmt in enumerate(DATE_FORMATS):
            got = _attempt(uniques, fmt, utc)
            n = int(got.notna().sum())
            if n:
                scored.append((n, idx, fmt, got))
        iso_n = int(parsed.notna().sum())
        if iso_n:
            scored.append((iso_n, -1, "ISO8601", parsed))
        scored.sort(key=lambda item: (-item[0], item[1]))
        if len(scored) > 1 and scored[0][0] == scored[1][0]:
            names = [scored[0][2], scored[1][2]]
            report["ambiguous_day_month"] = all("%d" in n and "%m" in n for n in names) and set(names[0].replace("%d", "%x").split()) != set(names[1].replace("%d", "%x").split())
        best = pd.Series(pd.NaT, index=uniques.index, dtype=scored[0][3].dtype) if scored else parsed
        for n, _, fmt, got in scored[:5]:
            fill = best.isna() & got.notna()
            if fill.any():
                best = best.where(~fill, got)
                used.append(fmt)
        # 3) Last resort for stragglers.
        left = best.isna()
        if left.any():
            try:
                fallback = pd.to_datetime(uniques[left], errors="coerce", format="mixed", utc=utc)
                if fallback.notna().any():
                    best = best.copy()
                    best.loc[left] = fallback
                    used.append("mixed (fallback)")
            except (ValueError, TypeError):
                pass

    lookup = pd.Series(best.values, index=uniques.values)
    out = pd.Series(text.map(lookup).values, index=series.index)
    out = pd.to_datetime(out, errors="coerce", utc=utc)
    report["formats"] = used
    report["parsed"] = int(out.notna().sum())
    report["unparsed_examples"] = [str(v) for v in text[out.isna() & text.notna()].head(5).tolist()]
    return out, report


def parse_dates(values: Any, *, utc: bool = False) -> pd.Series:
    """Deterministic multi-format parse; never raises, unparseable values become NaT."""
    return parse_dates_report(values, utc=utc)[0]
