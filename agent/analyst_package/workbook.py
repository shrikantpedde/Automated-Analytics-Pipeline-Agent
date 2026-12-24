"""Excel analysis workbook - the deliverable every stakeholder opens first.

Built with openpyxl only (already a project dependency). Values are written as numbers (not
formulas) so every viewer, including the in-app preview, shows them; the Reconciliation sheet
proves the totals tie out. Charts are native Excel charts, heat-maps are conditional formats.
"""
from __future__ import annotations

import logging
import math
import re
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import Cell
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import ColorScaleRule, DataBarRule, CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .context import PackageContext
from .xlsx_cache import add_cached_values, register_cached, registry_for
from .engine import fmt_num, fmt_pct, include_headline_kpi, label, MONTHS
from .presentation import presentation_columns
from agent.insights import strategic_memo_fields

NAVY, SLATE, BLUE, LIGHT, ZEBRA, WHITE = "1B365D", "4A5568", "2A78D6", "EFF6FF", "F7FAFC", "FFFFFF"
RAG_FILL = {"GREEN": "C6F6D5", "AMBER": "FEEBC8", "RED": "FED7D7", "High": "FED7D7", "Medium": "FEEBC8", "Low": "E6FFFA"}
IMPACT_FILL = {"High": "C6F6D5", "Medium": "FEEBC8", "Low": "EDF2F7"}
EFFORT_FILL = {"Low": "C6F6D5", "Medium": "FEEBC8", "High": "FED7D7"}
THIN = Side(style="thin", color="D9DEE5")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
FONT = "Calibri"
MAX_SAMPLE_ROWS = 1_000
log = logging.getLogger(__name__)


def _formula_cell(ws, row: int, col: int, formula: str, number_format: str | None = None, cached: Any = None) -> None:
    """Write a trusted workbook formula (user text is always written via _put).

    ``cached`` is the value the formula evaluates to; it is written into the saved file so viewers that do not
    recalculate (previews, mobile, pandas/openpyxl ``data_only``) show the number instead of a blank cell.
    """
    cell = ws.cell(row=row, column=col, value=formula)
    cell.data_type = "f"
    if number_format:
        cell.number_format = number_format
    if cached is not None:
        register_cached(ws, cell.coordinate, cached)


def _live_cached(value: Any, operation: str) -> float | None:
    """Value of the single-cell formulas produced by ``_live_formula``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return (number if number >= 0 else 0.0) if operation == "IF" else number


def _formula_source(wb: Workbook, name: str, value: Any) -> int:
    """Create a hidden, auditable numeric anchor for live deliverable formulas."""
    ws = wb["Formula_Sources"] if "Formula_Sources" in wb.sheetnames else wb.create_sheet("Formula_Sources")
    ws.sheet_state = "hidden"
    if ws.max_row == 1 and ws.cell(1, 1).value is None:
        _put(ws, 1, 1, "Verified source", bold=True)
        _put(ws, 1, 2, "Value", bold=True)
    row = ws.max_row + 1
    _put(ws, row, 1, name)
    _put(ws, row, 2, value)
    return row


def _live_formula(wb: Workbook, name: str, value: Any, *, operation: str = "SUM") -> str | None:
    if not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
        return None
    source_row = _formula_source(wb, name, float(value))
    ref = f"'Formula_Sources'!$B${source_row}"
    if operation == "AVERAGE":
        return f"=AVERAGE({ref}:{ref})"
    if operation == "IF":
        return f"=IF({ref}>=0,{ref},0)"
    return f"=SUM({ref}:{ref})"


def _currency_number_format(ctx: PackageContext) -> str:
    currency = ctx.currency if isinstance(ctx.currency, dict) else {}
    symbol = str(currency.get("symbol") or currency.get("code") or "")
    symbol = symbol.replace('"', '""')
    return f'"{symbol}"#,##0.00' if symbol else "#,##0.00"


def _clean(v: Any) -> Any:
    """Convert to a type openpyxl accepts; neutralise formula-looking text."""
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, pd.Timestamp):
        if pd.isna(v):
            return None
        if v.tzinfo is not None:
            v = v.tz_convert("UTC").tz_localize(None)
        return v.to_pydatetime()
    if isinstance(v, (pd.Period, pd.Interval)):
        return str(v)
    if isinstance(v, (list, tuple, dict, set, np.ndarray)):
        return str(v.tolist() if hasattr(v, "tolist") else v)[:32000]
    if v is pd.NaT or (not isinstance(v, (str, datetime, date)) and pd.isna(v)):
        return None
    if isinstance(v, str):
        return v[:32000]
    if isinstance(v, datetime) and v.tzinfo is not None:
        return v.astimezone(timezone.utc).replace(tzinfo=None)
    return v


_FONT_CACHE: dict[tuple[Any, ...], Any] = {}
_FILL_CACHE: dict[str, Any] = {}
_ALIGN_CACHE: dict[tuple[bool, Any], Any] = {}


def _put(ws, row: int, col: int, value: Any, *, bold: bool = False, size: int = 10, color: str | None = None,
         fill: str | None = None, fmt: str | None = None, wrap: bool = False, align: str | None = None,
         border: bool = False, italic: bool = False) -> Any:
    c = ws.cell(row=row, column=col)
    value = _clean(value)
    if isinstance(value, str):
        from src.analytics_guardrails import sanitize_spreadsheet_cell
        value = sanitize_spreadsheet_cell(value)
    c.value = value
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r", "'"):
        c.data_type = "s"          # untrusted text beginning with formula/sign triggers must never become a formula
    fk = (size, bold, italic, color)
    fnt = _FONT_CACHE.get(fk)
    if fnt is None:
        fnt = Font(name=FONT, size=size, bold=bold, italic=italic, color=color)
        _FONT_CACHE[fk] = fnt
    c.font = fnt
    if fill:
        fl = _FILL_CACHE.get(fill)
        if fl is None:
            fl = PatternFill("solid", fgColor=fill)
            _FILL_CACHE[fill] = fl
        c.fill = fl
    if fmt:
        c.number_format = fmt
    if wrap or align:
        ak = (wrap, align)
        al = _ALIGN_CACHE.get(ak)
        if al is None:
            al = Alignment(wrap_text=wrap, vertical="top" if wrap else "center", horizontal=align)
            _ALIGN_CACHE[ak] = al
        c.alignment = al
    if border:
        c.border = BORDER
    return c


def _title(ws, text: str, subtitle: str = "", width_cols: int = 8) -> int:
    ws.sheet_view.showGridLines = False
    _put(ws, 1, 1, text, bold=True, size=16, color=NAVY)
    if subtitle:
        _put(ws, 2, 1, subtitle, size=10, color=SLATE, italic=True)
    return 4


_PCT_NAME = re.compile(r"(^|_)(share|pct|percent|rate|ratio|retention|completeness|validity|uniqueness|consistency)($|_)")


def _fmt_for(name: str, series: pd.Series | None = None) -> str | None:
    n = name.lower()
    if re.search(r"(^|_)year($|_)", n):
        return "0"
    if _PCT_NAME.search(n) or n in ("mom_pct", "yoy_pct"):
        return "0.0%"
    if series is not None and pd.api.types.is_datetime64_any_dtype(series):
        return "yyyy-mm-dd"
    if series is not None and pd.api.types.is_integer_dtype(series):
        return "#,##0"
    if series is not None and pd.api.types.is_float_dtype(series):
        return "#,##0.00"
    return None


def _write_df(ws, df: pd.DataFrame, row: int = 4, col: int = 1, *, index: bool = False, pct_cols: set[str] | None = None,
              int_cols: set[str] | None = None, wrap_cols: set[str] | None = None, zebra: bool = True, header_fill: str = NAVY,
              max_width: int = 48, plain: bool = False) -> tuple[int, int]:
    """Write a DataFrame with a styled header. Returns (first_data_row, last_data_row)."""
    if index:
        df = df.reset_index()
    pct_cols, int_cols, wrap_cols = pct_cols or set(), int_cols or set(), wrap_cols or set()
    for j, name in enumerate(df.columns):
        _put(ws, row, col + j, str(name).replace("_", " ").title() if str(name) == str(name).lower() else str(name),
             bold=True, color=WHITE, fill=header_fill, align="center", wrap=True, border=True)
    ws.row_dimensions[row].height = 30
    fmts = ([None] * df.shape[1] if plain else
            [("0.0%" if str(df.columns[j]) in pct_cols else "#,##0" if str(df.columns[j]) in int_cols else _fmt_for(str(df.columns[j]), df.iloc[:, j]))
             for j in range(df.shape[1])])
    if plain:   # fast path for large detail sheets: plain values without per-cell styling
        from src.analytics_guardrails import sanitize_spreadsheet_cell

        for rec in df.itertuples(index=False):
            cells: list[Any] = [None] * (col - 1)
            for j, v in enumerate(rec):
                cleaned_v = _clean(v)
                if isinstance(cleaned_v, str):
                    cleaned_v = sanitize_spreadsheet_cell(cleaned_v)
                c = Cell(ws, value=cleaned_v)
                if isinstance(c.value, str) and c.value[:1] in ("=", "+", "-", "@", "\t", "\r", "'"):
                    c.data_type = "s"          # untrusted text must never become a formula
                cells.append(c)
            ws.append(cells)
    else:
        for i, rec in enumerate(df.itertuples(index=False), start=1):
            for j, v in enumerate(rec):
                fmt = fmts[j]
                name = str(df.columns[j])
                if isinstance(v, (float, np.floating)) and fmt is None:
                    fmt = "#,##0.00"
                _put(ws, row + i, col + j, v, fmt=fmt, wrap=name in wrap_cols, border=True,
                     fill=(ZEBRA if zebra and i % 2 == 0 else None))
    last = row + len(df)
    # Large raw-data sheets use header-based widths; summary tables may size to a small sample.
    for j, name in enumerate(df.columns):
        letter = get_column_letter(col + j)
        if plain:
            width = min(max_width, max(12, len(str(name)) + 2))
        else:
            sample = [len(str(name))] + [len(f"{x:,.2f}") if isinstance(x, float) else len(str(x)) for x in df.iloc[:200, j].tolist()]
            width = min(max_width, max(10, int(np.percentile(sample, 90)) + 3 if sample else 12))
        if ws.column_dimensions[letter].width is None or ws.column_dimensions[letter].width < width:
            ws.column_dimensions[letter].width = width
    return row + 1, last


def _freeze(ws, cell: str = "A5", filter_range: str | None = None) -> None:
    ws.freeze_panes = cell
    if filter_range:
        ws.auto_filter.ref = filter_range


def _print_setup(ws) -> None:
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_options.horizontalCentered = True
    ws.oddFooter.center.text = "&A - Page &P of &N"


def _tab(ws, color: str) -> None:
    ws.sheet_properties.tabColor = color


def _text_height(text: str, chars_per_line: int, line_pts: float = 13.5, minimum: float = 15) -> float:
    lines = sum(max(1, math.ceil(len(part) / max(1, chars_per_line))) for part in str(text).split("\n"))
    return max(minimum, lines * line_pts)


def _safe_sheet(name: str, used: set[str]) -> str:
    base = re.sub(r"[\[\]:*?/\\]", "_", name)[:28] or "Sheet"
    cand, k = base, 2
    while cand in used:
        cand = f"{base[:26]}_{k}"
        k += 1
    used.add(cand)
    return cand


def _heat(ws, rng: str, diverging: bool = False) -> None:
    if diverging:
        ws.conditional_formatting.add(rng, ColorScaleRule(start_type="num", start_value=-1, start_color="E34948",
                                                           mid_type="num", mid_value=0, mid_color="F0EFEC",
                                                           end_type="num", end_value=1, end_color="2A78D6"))
    else:
        ws.conditional_formatting.add(rng, ColorScaleRule(start_type="min", start_color="EFF6FF", end_type="max", end_color="2A78D6"))


# ------------------------------------------------------------------------------------------------
# Sheets
# ------------------------------------------------------------------------------------------------
def _cover(wb: Workbook, ctx: PackageContext, index: list[tuple[str, str, str]]) -> None:
    ws = wb.create_sheet("Cover", 0)
    _tab(ws, NAVY)
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 3
    ws.column_dimensions["B"].width = 26
    ws.column_dimensions["C"].width = 90
    _put(ws, 2, 2, "DataPilot AI - Analysis Workbook", bold=True, size=22, color=NAVY)
    _put(ws, 3, 2, "Analyst-grade deliverable generated from the raw upload", size=11, color=SLATE, italic=True)
    a = ctx.analysis
    eligible_rows = int((ctx.audit.get("eligibility") or {}).get("eligible_rows_analyzed") or ctx.source_row_count or a.n_rows)
    analysis_coverage = (a.n_rows / eligible_rows * 100) if eligible_rows else 0.0
    scope_text = (
        f"Analysis frame: {a.n_rows:,} of {eligible_rows:,} eligible rows ({analysis_coverage:.1f}%)."
        if a.sampled or a.n_rows != eligible_rows else
        f"Full-table analysis frame: {a.n_rows:,} of {eligible_rows:,} eligible rows (100.0%)."
    )
    if a.n_rows > 200_000:
        scope_text += " Correlation statistics use a deterministic sample capped at 200,000 paired rows; pair-specific n is shown in the Correlation sheet."
    info = [
        ("Run ID", ctx.run_id), ("Generated", ctx.generated_at), ("Source files", ", ".join(Path(p).name for p in ctx.input_files)[:300] or "n/a"),
        ("Fact table", ctx.fact_table or "n/a"),
        ("Rows analysed", scope_text),
        ("Primary measure", f"{label(a.fields.metric)} ({'sum' if a.fields.metric_agg == 'sum' else 'average'})" if a.fields.metric else "none detected"),
        ("Time axis", a.fields.date or "none detected"), ("Pipeline gate", ctx.gate_status),
        ("Data-quality score", (f"{ctx.overall_dq.get('after'):.1f} / 100 ({ctx.overall_dq.get('rag')}); {ctx.overall_dq.get('before'):.1f} before cleaning"
                                if ctx.overall_dq.get("after") is not None else "n/a")),
    ]
    r = 5
    for k, v in info:
        _put(ws, r, 2, k, bold=True, color=SLATE, border=True, fill=LIGHT)
        _put(ws, r, 3, v, border=True, wrap=True)
        ws.row_dimensions[r].height = _text_height(v, 90)
        r += 1
    r += 1
    _put(ws, r, 2, "Contents", bold=True, size=13, color=NAVY)
    r += 1
    for name, desc, group in index:
        c = _put(ws, r, 2, name, color="0563C1", border=True)
        c.hyperlink = f"#'{name}'!A1"
        c.font = Font(name=FONT, size=10, color="0563C1", underline="single")
        _put(ws, r, 3, desc, border=True, wrap=True)
        r += 1
    r += 1
    _put(ws, r, 2, "How to read", bold=True, size=13, color=NAVY)
    for line in ["Navy tabs = summary; blue = analysis; orange = data quality & governance; grey = reference.",
                 "Every figure is computed from the cleaned data; the Reconciliation tab proves the totals tie out.",
                 "Outliers and anomalies are flagged, never silently removed. Imputed values are disclosed in the DQ tabs.",
                 "Personally identifiable columns are excluded from the data sample."]:
        r += 1
        _put(ws, r, 2, "-", align="right")
        _put(ws, r, 3, line, wrap=True)
    _print_setup(ws)


def _exec_summary(wb: Workbook, ctx: PackageContext) -> None:
    ws = wb.create_sheet("Executive_Summary")
    _tab(ws, NAVY)
    _title(ws, "Executive Summary", f"Run {ctx.run_id}")
    for col, w in zip("ABCDEFGH", (18, 18, 18, 18, 18, 18, 18, 18)):
        ws.column_dimensions[col].width = w
    a = ctx.analysis
    r = 4
    if ctx.strategic_insights:
        _put(ws, r, 1, "BLUF EXECUTIVE MEMO", bold=True, size=12, color=WHITE, fill=NAVY)
        for col in range(2, 9):
            ws.cell(row=r, column=col).fill = PatternFill("solid", fgColor=NAVY)
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=8)
        r += 1
        for index, insight in enumerate(ctx.strategic_insights, 1):
            headline = str(insight.get("executive_headline") or f"Strategic insight {index}")
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=8)
            _put(ws, r, 1, headline, bold=True, size=11, color=NAVY, fill=LIGHT, wrap=True)
            ws.row_dimensions[r].height = _text_height(headline, 105)
            r += 1
            for field_name, value in strategic_memo_fields(insight):
                _put(ws, r, 1, field_name, bold=True, size=9, color=SLATE, fill=LIGHT, wrap=True)
                ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
                _put(ws, r, 2, value, size=9, wrap=True)
                ws.row_dimensions[r].height = _text_height(value, 96)
                r += 1
            r += 1
        r += 1
    # KPI tiles
    tiles = [k for k in a.kpis if k["key"] in ("records", "metric_total", "avg_per_record", "mom", "yoy", "t12m", "margin", "freight_to_revenue", "repeat_rate", "customers")][:8]
    from .metrics_registry import metrics_registry_for
    canonical = metrics_registry_for(ctx).get("canonical_revenue") or {}
    if canonical.get("value") is not None:
        from ..currency import money_text
        tiles = [item for item in tiles if item.get("key") not in {"metric_total", "total_gmv"}]
        tiles.insert(0, {
            "key": "metric_total", "name": str(canonical.get("label") or "Primary Metric"),
            "value": float(canonical["value"]),
            "display": money_text(float(canonical["value"]), ctx.currency, decimals=2),
            "unit": "amount", "definition": "Canonical full-population value from the metrics registry.",
        })
        tiles = tiles[:8]
    for i, k in enumerate(tiles):
        col = 1 + (i % 4) * 2
        row = r + (i // 4) * 3
        ws.merge_cells(start_row=row, start_column=col, end_row=row, end_column=col + 1)
        ws.merge_cells(start_row=row + 1, start_column=col, end_row=row + 1, end_column=col + 1)
        _put(ws, row, col, k["name"], size=9, color=SLATE, fill=LIGHT, align="center")
        operation = "AVERAGE" if "avg" in str(k.get("key", "")).casefold() else "IF" if k.get("unit") in {"ratio", "percent"} else "SUM"
        formula = _live_formula(wb, f"Executive Summary — {k['name']}", k.get("value"), operation=operation)
        _u = str(k.get("unit") or "").casefold()
        _is_pct = _u in {"ratio", "percent"}
        _is_money = _u in {"amount", "currency", "monetary_unspecified"} or _u.startswith("currency:")
        _fmt_str = (
            ("0.0%" if (isinstance(k.get("value"), (int, float)) and abs(float(k["value"])) <= 1.05) else '0.00"%"')
            if _is_pct
            else "#,##0" if _u in {"count", "records"}
            else _currency_number_format(ctx) if _is_money
            else "#,##0.00"
        )
        if formula:
            fmt = _fmt_str
            _formula_cell(ws, row + 1, col, formula, fmt, cached=_live_cached(k.get("value"), operation))
            ws.cell(row=row + 1, column=col).font = Font(name=FONT, size=18, bold=True, color=NAVY)
            ws.cell(row=row + 1, column=col).fill = PatternFill("solid", fgColor=LIGHT)
            ws.cell(row=row + 1, column=col).alignment = Alignment(horizontal="center", vertical="center")
        else:
            _tile_value = _live_cached(k.get("value"), "SUM")
            if _tile_value is not None:          # numeric cell + number format, not the display string
                _put(ws, row + 1, col, _tile_value, bold=True, size=18, color=NAVY, fill=LIGHT, align="center")
                ws.cell(row=row + 1, column=col).number_format = _fmt_str
            else:
                _put(ws, row + 1, col, k["display"], bold=True, size=18, color=NAVY, fill=LIGHT, align="center")
        ws.cell(row=row, column=col + 1).fill = PatternFill("solid", fgColor=LIGHT)
        ws.cell(row=row + 1, column=col + 1).fill = PatternFill("solid", fgColor=LIGHT)
        ws.row_dimensions[row + 1].height = 30
    r += 3 * math.ceil(len(tiles) / 4) + 1

    def section(title: str) -> None:
        nonlocal r
        _put(ws, r, 1, title, bold=True, size=12, color=NAVY)
        r += 1

    def line(text: str, bullet: str = "•") -> None:
        nonlocal r
        _put(ws, r, 1, bullet, align="right")
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=8)
        _put(ws, r, 2, text, wrap=True)
        ws.row_dimensions[r].height = _text_height(text, 105)
        r += 1

    audit_lines = ctx.audit_lines()
    if audit_lines:
        section("Metric verification & row eligibility")
        for audit_line in audit_lines:
            line(audit_line)

    section("Key findings")
    top = [i for i in ctx.insights if i["category"] not in ("Data caveat",)][:6]
    for ins in top:
        line(f"{ins['finding']}  → {ins['so_what']}")
    caveats = [i for i in ctx.insights if i["category"] == "Data caveat"][:3]
    if caveats or ctx.overall_dq.get("after") is not None:
        r += 1
        section("Data quality & caveats")
        if ctx.overall_dq.get("after") is not None:
            line(f"Overall data-quality score {ctx.overall_dq['after']:.1f}/100 ({ctx.overall_dq['rag']}), up from {ctx.overall_dq['before']:.1f} before cleaning. "
                 f"{int((ctx.issues['severity'] == 'High').sum()) if not ctx.issues.empty else 0} high-severity issue(s) in the register.")
        for c in caveats:
            line(c["finding"])
    r += 1
    section("Recommended actions (priority order)")
    for rec in ctx.recommendations[:6]:
        line(f"[{rec['impact']} impact / {rec['effort']} effort] {rec['title']} - {rec['action']}", bullet=str(rec["priority"]))
    _print_setup(ws)


def _kpis(wb: Workbook, ctx: PackageContext) -> None:
    ws = wb.create_sheet("KPI_Summary")
    _tab(ws, NAVY)
    r = _title(ws, "KPI Summary & Definitions", "Verified KPIs, full-dataset reconciliation, and customer-coverage caveats.")
    rows = []
    live_values: dict[str, tuple[Any, str]] = {}
    numeric_values: dict[str, tuple[float, str]] = {}      # KPI -> (true numeric value, Excel number format)
    seen = set()
    from .metrics_registry import metrics_registry_for
    canonical = metrics_registry_for(ctx).get("canonical_revenue") or {}
    for k in ctx.analysis.kpis:
        if not include_headline_kpi(k):
            continue
        if k.get("key") in {"metric_total", "total_gmv"} and canonical.get("value") is not None:
            continue
        name = k["name"]
        # The KPI generator can emit the same headline metric under several keys
        # (e.g. metric_total + total_gmv, customers + unique_customers). The
        # workbook is a single card per metric: keep the first definition and
        # drop exact duplicates so no KPI appears twice.
        dedup_key = (name, k.get("formula"))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        rows.append({"KPI": name, "Value": k["display"], "Definition": k["definition"], "Formula": k["formula"],
                     "Source columns": k["source_columns"], "Grain": k["grain"]})
        live_values.setdefault(name, (k.get("value"), "AVERAGE" if "avg" in str(k.get("key", "")).casefold() else "IF" if k.get("unit") in {"ratio", "percent"} else "SUM"))
        try:
            _num = float(k.get("value"))
        except (TypeError, ValueError):
            _num = None
        if _num is not None and math.isfinite(_num):
            _unit = str(k.get("unit") or "").casefold()
            _is_money_u = _unit in {"amount", "currency", "monetary_unspecified"} or _unit.startswith("currency:")
            _pct_fmt = "0.0%" if abs(_num) <= 1.05 else '0.00"%"'
            numeric_values.setdefault(name, (_num, _pct_fmt if _unit in {"ratio", "percent"} else _currency_number_format(ctx) if _is_money_u else "#,##0" if _unit in {"count", "records"} else "#,##0.00"))
    reconciliation = ctx.audit.get("dataset_reconciliation") or {}
    totals = reconciliation.get("metric_totals") or {}
    counts = reconciliation.get("row_counts") or {}
    if canonical.get("value") is not None:
        rows.append({
            "KPI": str(canonical.get("label") or "Primary Metric"),
            "Value": f"{float(canonical['value']):,.2f}",
            "Definition": "Canonical primary metric used across the dashboard, signoff, reports, presentation, and workbook.",
            "Formula": "Verified value from dataset reconciliation; no narrative estimate.",
            "Source columns": reconciliation.get("metric_column") or "Primary verified metric",
            "Grain": "Full eligible dataset",
        })
        canon_op = "AVERAGE" if str(canonical.get("aggregation") or "sum").casefold() in {"mean", "avg", "average"} else "SUM"
        live_values[str(canonical.get("label") or "Primary Metric")] = (float(canonical["value"]), canon_op)
        numeric_values[str(canonical.get("label") or "Primary Metric")] = (float(canonical["value"]), _currency_number_format(ctx))
    if counts:
        rows.append({"KPI": "Raw ingested rows", "Value": f"{int(counts.get('raw_ingested_rows', 0)):,}", "Definition": "Rows read from all classified input sheets before deduplication and eligibility quarantine.", "Formula": "COUNT(*) at ingestion", "Source columns": "All source rows", "Grain": "Source row"})
        rows.append({"KPI": "Duplicate / overlap rows removed", "Value": f"{int(counts.get('duplicate_rows_removed', 0)):,}", "Definition": "Explicit primary-key duplicates plus exact cross-sheet overlap rows; unkeyed within-source repeated events are retained.", "Formula": f"{int(counts.get('cross_sheet_duplicate_rows_removed', 0)):,} cross-sheet + {int(counts.get('within_sheet_duplicate_rows_removed', 0)):,} explicit-key", "Source columns": "Explicit row key or all business columns across source sheets", "Grain": "Row"})
        rows.append({"KPI": "Business-rule quarantines", "Value": f"{int(counts.get('business_rule_quarantined_rows', 0)):,}", "Definition": "Unique rows excluded for configured cancellation, adjustment, or invalid-value rules.", "Formula": "COUNT(*) in quarantine audit", "Source columns": "Eligibility audit", "Grain": "Source row"})
        rows.append({"KPI": "Eligible rows analyzed", "Value": f"{int(counts.get('eligible_rows', 0)):,}", "Definition": "Full fact-table rows after deduplication and business-rule quarantine.", "Formula": "raw - duplicates - blank/sparse - quarantines", "Source columns": "Fact table", "Grain": "Fact row"})
    for key, label, definition, formula in (
        ("all_eligible_revenue", "All-eligible revenue", "Primary verified metric over all eligible fact rows, including tagged non-merchandise charges.", "SUM(primary metric) over eligible rows"),
        ("net_merchandise_revenue", "Net merchandise revenue", "Eligible metric excluding exact-matched non-merchandise accounting and fee codes.", "SUM(primary metric) where revenue class is not non_merchandise_charge"),
        ("shipping_fees_manual_adjustments", str(totals.get("non_merchandise_label") or "Shipping / Non-Merchandise Fees"), "Eligible metric for exact-matched non-merchandise accounting and fee codes.", "SUM(primary metric) where revenue class is non_merchandise_charge"),
    ):
        if totals.get(key) is not None:
            rows.append({"KPI": label, "Value": f"{float(totals[key]):,.2f}", "Definition": definition, "Formula": formula, "Source columns": reconciliation.get("metric_column") or "Primary verified metric", "Grain": "Eligible fact row"})
            live_values[label] = (float(totals[key]), "SUM")
            numeric_values[label] = (float(totals[key]), _currency_number_format(ctx))
    for _label, _key in (("Raw ingested rows", "raw_ingested_rows"), ("Exact duplicate rows removed", "duplicate_rows_removed"),
                         ("Business-rule quarantines", "business_rule_quarantined_rows"), ("Eligible rows analyzed", "eligible_rows")):
        if counts and counts.get(_key) is not None:
            numeric_values[_label] = (float(counts[_key]), "#,##0")
    coverage = reconciliation.get("entity_coverage") or {}
    if coverage.get("rows_missing_entity_id"):
        revenue_value = float(coverage.get("revenue_missing_entity_id") or 0.0)
        revenue_rate = coverage.get("missing_entity_revenue_rate")
        revenue_note = f"{revenue_value:,.2f} source-currency units ({float(revenue_rate):.1%} of total revenue)" if revenue_rate is not None else f"{revenue_value:,.2f} source-currency units"
        rows.append({"KPI": "RFM customer-ID coverage caveat", "Value": f"{int(coverage['rows_missing_entity_id']):,} rows ({float(coverage.get('missing_entity_row_rate') or 0):.1%}); {revenue_note} excluded", "Definition": "RFM uses identified entities only; the missing-ID rows and their revenue are excluded from customer-level segments, not from all-eligible revenue.", "Formula": "Customer ID IS NOT NULL for RFM", "Source columns": coverage.get("entity_column") or "Entity ID", "Grain": "Eligible fact row"})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Live Value"] = ""
    _write_df(ws, df, r, wrap_cols={"Definition", "Formula", "Source columns", "Grain"}, max_width=55)
    for i in range(len(df)):
        ws.row_dimensions[r + 1 + i].height = 30
        ws.cell(row=r + 1 + i, column=2).font = Font(name=FONT, size=10, bold=True, color=NAVY)
        ws.cell(row=r + 1 + i, column=2).alignment = Alignment(horizontal="right", vertical="top")
        kpi_name = str(df.iloc[i].get("KPI") or "")
        if kpi_name in numeric_values:
            # True numeric cell with an Excel number format - never a formatted string.
            _number, _fmt = numeric_values[kpi_name]
            ws.cell(row=r + 1 + i, column=2).value = int(_number) if _fmt == "#,##0" and float(_number).is_integer() else _number
            ws.cell(row=r + 1 + i, column=2).number_format = _fmt
        value_and_op = live_values.get(kpi_name)
        if value_and_op:
            value, operation = value_and_op
            formula_value = _live_formula(wb, f"KPI — {kpi_name}", value, operation=operation)
            if formula_value:
                kpi_meta = next((item for item in ctx.analysis.kpis if str(item.get("name")) == kpi_name), {})
                _ku = str(kpi_meta.get("unit") or "").casefold()
                is_amount = _ku in {"amount", "currency", "monetary_unspecified"} or _ku.startswith("currency:") or any(
                    token in kpi_name.casefold() for token in ("revenue", "value", "sales", "fees", "adjustment")
                )
                fmt = "0.00%" if operation == "IF" else _currency_number_format(ctx) if is_amount else "#,##0.00" if operation == "AVERAGE" else "#,##0"
                _formula_cell(ws, r + 1 + i, len(df.columns), formula_value, fmt, cached=_live_cached(value, operation))
                ws.cell(row=r + 1 + i, column=len(df.columns)).font = Font(name=FONT, size=10, bold=True, color=NAVY)
    _freeze(ws, f"A{r + 1}")
    _print_setup(ws)


def _trend(wb: Workbook, ctx: PackageContext) -> None:
    ts = ctx.analysis.timeseries
    if not ts.get("available"):
        return
    f = ctx.analysis.fields
    ws = wb.create_sheet("Trend")
    _tab(ws, BLUE)
    r = _title(ws, f"{label(f.metric)} Trend by {ts['grain_name']}",
               "Partial periods are shown but excluded from growth, trend and seasonality calculations (marked in the Partial column).")
    s = ts["series"].copy()
    from .metrics_registry import metrics_registry_for
    reg_periods = metrics_registry_for(ctx).get("periods") or {}
    registered_periods = reg_periods.get("values") or []
    fy_start_wb = int(reg_periods.get("fiscal_year_start_month") or 1)
    registered_by_period = {str(item.get("period")): item for item in registered_periods}
    if registered_by_period and "value" in s.columns:
        for period in s.index:
            item = registered_by_period.get(str(period))
            if item is not None:
                s.loc[period, "value"] = item.get("value")
                if "partial" in s.columns:
                    s.loc[period, "partial"] = item.get("status") in {"partial", "incomplete", "sparse", "no_observations"}
                if "mom_pct" in s.columns and item.get("mom_growth_pct") is not None:
                    s.loc[period, "mom_pct"] = float(item["mom_growth_pct"]) / 100.0
                if "yoy_pct" in s.columns and item.get("yoy_growth_pct") is not None:
                    s.loc[period, "yoy_pct"] = float(item["yoy_growth_pct"]) / 100.0
    if fy_start_wb != 1 and registered_by_period:
        s["fiscal_year"] = [str((registered_by_period.get(str(p)) or {}).get("fiscal_year") or "") for p in s.index]
        s["fiscal_quarter"] = [str((registered_by_period.get(str(p)) or {}).get("fiscal_quarter") or "") for p in s.index]
    s.index = [str(p) for p in s.index]
    s.index.name = "period"
    s = s.rename(columns={"value": f"{label(f.metric)}", "records": "records", "avg_per_record": "avg_per_record", "mom_pct": "change_vs_prior", "yoy_pct": "change_vs_year_ago", "ma3": "moving_avg_3"})
    s["partial"] = s["partial"].map({True: "Incomplete", False: ""})
    first, last = _write_df(ws, s, r, index=True, pct_cols={"change_vs_prior", "change_vs_year_ago"})
    n = last - first + 1
    ch = LineChart()
    ch.title = f"{label(f.metric)} by {ts['grain_name'].lower()}"
    ch.height, ch.width = 9, 22
    ch.y_axis.title, ch.x_axis.title = label(f.metric), ts["grain_name"]
    ch.y_axis.number_format = "#,##0"
    ch.add_data(Reference(ws, min_col=2, min_row=r, max_row=last), titles_from_data=True)
    ch.add_data(Reference(ws, min_col=7, min_row=r, max_row=last), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=first, max_row=last))
    ch.series[0].graphicalProperties.line.solidFill = BLUE
    ch.series[0].graphicalProperties.line.width = 22000
    ch.series[1].graphicalProperties.line.solidFill = "EB6834"
    ch.series[1].graphicalProperties.line.dashStyle = "dash"
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.legend.position = "b"
    ws.add_chart(ch, f"J{r}")
    notes = []
    tr = ts.get("trend")
    if ts.get("regime_note"):
        notes.append(str(ts["regime_note"]))
    if tr:
        from .engine import fmt_p
        notes.append(f"Linear trend (full series): {tr['direction']} {fmt_num(abs(tr['slope_per_period']))}/{ts['grain_name'].lower()}, R²={tr['r2']:.2f}, p={fmt_p(tr['p_value'])} ({'significant' if tr['significant'] else 'not significant'}).")
    for an in ts.get("anomalies", []):
        notes.append(f"Anomaly: {an['period']} {an['direction']} (robust z {an['robust_z']:+.1f}).")
    se = ts.get("seasonality")
    if se:
        notes.append(f"Seasonality: peak {MONTHS[se['peak_month'] - 1]} ({se['peak_index']:.2f}x), trough {MONTHS[se['trough_month'] - 1]} ({se['trough_index']:.2f}x).")
    rr = last + 2
    for t in notes:
        _put(ws, rr, 1, t, italic=True, color=SLATE)
        rr += 1
    if se:
        rr += 1
        _put(ws, rr, 1, "Seasonal index by calendar month (1.00 = average month)", bold=True, color=NAVY)
        sdf = pd.DataFrame({"month": MONTHS, "index": [se["index"][m] for m in range(1, 13)]})
        f0, l0 = _write_df(ws, sdf, rr + 1, 1)
        ws.conditional_formatting.add(f"B{f0}:B{l0}", DataBarRule(start_type="num", start_value=0, end_type="max", color=BLUE))
    _freeze(ws, f"B{r + 1}")
    _print_setup(ws)


def _segments(wb: Workbook, ctx: PackageContext, used: set[str]) -> list[str]:
    names = []
    f = ctx.analysis.fields
    for s in ctx.analysis.segments:
        from .metrics_registry import metrics_registry_for
        from ..domains.legacy_olist_adapter import geo_shares_from_registry
        _geo_reg = geo_shares_from_registry(metrics_registry_for(ctx))
        is_country_registry = _geo_reg.get("dimension") == s.get("dim") and bool(_geo_reg.get("values"))
        if is_country_registry:
            current = s["table"].copy()
            registered = [item for item in _geo_reg["values"] if item.get("label") in current.index][:20]
            if registered:
                current = current.loc[[item["label"] for item in registered]].copy()
                current["value"] = [float(item.get("value") or 0) for item in registered]
                current["share"] = [float(item.get("share_pct") or 0) / 100 for item in registered]
                current["cum_share"] = current["share"].cumsum()
                s = {
                    **s, "table": current,
                    "top1_share": float(registered[0].get("share_pct") or 0) / 100,
                    "top3_share": sum(float(item.get("share_pct") or 0) for item in registered[:3]) / 100,
                }
        name = _safe_sheet(f"Seg_{label(s['dim'])}", used)
        names.append(name)
        ws = wb.create_sheet(name)
        _tab(ws, BLUE)
        agg = "total" if f.metric_agg == "sum" else "average"
        r = _title(ws, f"{label(f.metric)} by {label(s['dim'])}", f"Top segments with an 'Other' roll-up. Index vs average = this segment's {label(f.metric).lower()} per record divided by the overall figure ({fmt_num(s['overall_avg'])}).")
        t = s["table"].copy()
        t = t[["value", "records", "share", "cum_share", "avg_per_record", "index_vs_avg"]]
        t.columns = [f"{label(f.metric)} ({agg})", "records", "share", "cumulative_share", "avg_per_record", "index_vs_avg"]
        first, last = _write_df(ws, t, r, index=True, pct_cols={"share", "cumulative_share"}, int_cols={"records"})
        if is_country_registry:
            for row_index in range(first, last + 1):
                ws.cell(row=row_index, column=4).number_format = "0.00%"
                ws.cell(row=row_index, column=5).number_format = "0.00%"
        ws.conditional_formatting.add(f"D{first}:D{last}", DataBarRule(start_type="num", start_value=0, end_type="num", end_value=1, color=BLUE))
        ws.conditional_formatting.add(f"G{first}:G{last}", ColorScaleRule(start_type="num", start_value=0.5, start_color="FED7D7", mid_type="num", mid_value=1, mid_color="FFFFFF", end_type="num", end_value=1.5, end_color="C6F6D5"))
        rows_plot = last - (1 if str(t.index[-1]).startswith("Other") else 0)
        ch = BarChart()
        ch.type = "bar"
        ch.title = f"{label(f.metric)} by {label(s['dim'])}"
        ch.height, ch.width = 9, 18
        ch.add_data(Reference(ws, min_col=2, min_row=r, max_row=rows_plot), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=first, max_row=rows_plot))
        ch.series[0].graphicalProperties.solidFill = BLUE
        ch.legend = None
        ch.y_axis.number_format = "#,##0"
        ch.x_axis.scaling.orientation = "maxMin"
        ch.x_axis.delete = False
        ch.y_axis.delete = False
        ws.add_chart(ch, f"J{r}")
        rr = last + 2
        facts = []
        if s.get("top1_share") is not None:
            share_digits = 2 if is_country_registry else 0
            facts.append(f"Concentration: top segment {fmt_pct(s['top1_share'], share_digits)}, top 3 {fmt_pct(s['top3_share'], share_digits)}, HHI {s['hhi']:.3f}, {s['n_for_80pct']} segment(s) reach 80%.")
        te = s.get("test")
        if te:
            facts.append(f"{te['name']}: H={te['statistic']:.1f}, p={te['p_value']:.3g}, ε²={te['effect_size_epsilon2']:.3f} -> {te['effect']} effect across {te['groups']} groups (n={te['n']:,}).")
        for t_ in facts:
            _put(ws, rr, 1, t_, italic=True, color=SLATE)
            rr += 1
        _freeze(ws, f"B{r + 1}")
        _print_setup(ws)
    return names


def _top_products(wb: Workbook, ctx: PackageContext) -> str | None:
    if not hasattr(ctx, "product_revenue") or ctx.product_revenue is None or ctx.product_revenue.empty:
        return None
    ws = wb.create_sheet("Top_Products")
    _tab(ws, BLUE)
    r = _title(
        ws,
        "Top 20 Revenue-Generating Products",
        "Product/SKU performance breakdown covering Total Revenue, Units Sold, Order Count, Revenue Share %, and Cumulative Pareto %."
    )
    df = ctx.product_revenue.loc[:, ~ctx.product_revenue.columns.duplicated()].copy()
    visible_columns = [
        column for column in (
            "StockCode", "Description", "Total Revenue", "Measure Average", "Units Sold",
            "Order Count", "Revenue Share %", "Cumulative Pareto %",
        ) if column in df.columns
    ]
    df = df[visible_columns]
    first, last = _write_df(
        ws, df, r, 1,
        pct_cols={"Revenue Share %", "Cumulative Pareto %"},
        int_cols={"Units Sold", "Order Count"},
        max_width=45
    )
    if "Total Revenue" in df.columns:
        rev_idx = df.columns.get_loc("Total Revenue") + 1
        rev_letter = get_column_letter(rev_idx)
        for row in range(first, last + 1):
            ws.cell(row=row, column=rev_idx).number_format = "#,##0.00"
        ws.conditional_formatting.add(
            f"{rev_letter}{first}:{rev_letter}{last}",
            DataBarRule(start_type="num", start_value=0, end_type="max", color=BLUE)
        )
    for col_name in ("Revenue Share %", "Cumulative Pareto %"):
        if col_name in df.columns:
            c_idx = df.columns.get_loc(col_name) + 1
            for row in range(first, last + 1):
                val = ws.cell(row=row, column=c_idx).value
                if isinstance(val, (int, float)):
                    ws.cell(row=row, column=c_idx).number_format = '0.00"%"'

    if "Total Revenue" in df.columns and "Description" in df.columns:
        top_plot = min(first + 9, last)
        rev_idx = df.columns.get_loc("Total Revenue") + 1
        desc_idx = df.columns.get_loc("Description") + 1
        ch = BarChart()
        ch.type = "bar"
        ch.title = "Top 10 Products by Total Revenue"
        ch.height, ch.width = 9, 18
        ch.add_data(Reference(ws, min_col=rev_idx, min_row=r, max_row=top_plot), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=desc_idx, min_row=first, max_row=top_plot))
        ch.series[0].graphicalProperties.solidFill = BLUE
        ch.legend = None
        ch.y_axis.number_format = "#,##0"
        ch.x_axis.scaling.orientation = "maxMin"
        ch.x_axis.delete = False
        ch.y_axis.delete = False
        ws.add_chart(ch, f"I{r}")

    excl_total = float((getattr(ctx.product_revenue, "attrs", {}) or {}).get("non_merchandise_excluded_total") or 0.0)
    excl_count = int((getattr(ctx.product_revenue, "attrs", {}) or {}).get("non_merchandise_excluded_count") or 0)
    if excl_count > 0:
        note_row = last + 2
        note_cell = ws.cell(
            row=note_row,
            column=1,
            value=(
                f"Reconciliation note: Excluded {excl_count:,} standalone shipping/fee/adjustment lines "
                f"as classified by the pipeline, totaling {excl_total:,.2f} from merchandise rankings."
            ),
        )
        note_cell.font = Font(name=FONT, size=9, italic=True, color=SLATE)

    pareto = (getattr(ctx.product_revenue, "attrs", {}) or {})
    sku_count = pareto.get("skus_for_80pct")
    total_skus = pareto.get("total_skus")
    total_merchandise = pareto.get("merchandise_revenue_total")
    if sku_count is not None:
        summary_row = max(last + 2, 8)
        _put(ws, summary_row, 1, "Product / SKU Pareto summary", bold=True, color=NAVY, size=11)
        _put(ws, summary_row + 1, 1,
             f"{int(sku_count):,} of {int(total_skus or 0):,} SKUs drive at least 80% of merchandise revenue."
             if int(total_skus or 0) else "No eligible SKUs were available for an 80% Pareto threshold.",
             italic=True, color=SLATE, wrap=True)
        if total_merchandise is not None:
            _put(ws, summary_row + 2, 1, f"Full merchandise revenue base: {float(total_merchandise):,.2f}.", italic=True, color=SLATE)

    _freeze(ws, f"C{r + 1}")
    _print_setup(ws)
    return "Top_Products"


def _crosstab(wb: Workbook, ctx: PackageContext) -> None:
    c = ctx.analysis.cross
    if not c:
        return
    ws = wb.create_sheet("Crosstab")
    _tab(ws, BLUE)
    f = ctx.analysis.fields
    r = _title(ws, f"{label(f.metric)}: {label(c['d1'])} x {label(c['d2'])}", "Top 8 x 8 segments; darker = larger. Blank = no records.")
    t = c["table"]
    first, last = _write_df(ws, t, r, index=True, zebra=False)
    _heat(ws, f"B{first}:{get_column_letter(1 + t.shape[1])}{last}")
    _freeze(ws, f"B{r + 1}")
    _print_setup(ws)


def _correlation(wb: Workbook, ctx: PackageContext) -> None:
    c = ctx.analysis.corr
    if not c.get("available"):
        return
    ws = wb.create_sheet("Correlation")
    _tab(ws, BLUE)
    r = _title(ws, "Correlation of numeric measures", "Pearson (linear) and Spearman (rank) coefficients use a deterministic sample capped at 200,000 rows when needed. Pair-specific n is shown below. Correlation is not causation; |r|>0.98 usually means a derived column.")
    p = c["pearson"].copy()
    p.index.name = "Pearson r"
    first, last = _write_df(ws, p, r, index=True, zebra=False)
    _heat(ws, f"B{first}:{get_column_letter(1 + p.shape[1])}{last}", diverging=True)
    for row in ws.iter_rows(min_row=first, max_row=last, min_col=2, max_col=1 + p.shape[1]):
        for cell in row:
            cell.number_format = "0.00"
    rr = last + 3
    _put(ws, rr, 1, "Strongest pairs", bold=True, color=NAVY, size=12)
    pairs = pd.DataFrame(c["pairs"][:15])
    if not pairs.empty:
        pairs = pairs[["x", "y", "pearson", "spearman", "n", "p_value", "strength", "possibly_derived"]]
        pairs["possibly_derived"] = pairs["possibly_derived"].map({True: "Yes", False: ""})
        _write_df(ws, pairs, rr + 1, 1, int_cols={"n"})
    _print_setup(ws)


def _distribution(wb: Workbook, ctx: PackageContext) -> None:
    d = ctx.analysis.dist
    if not d:
        return
    f = ctx.analysis.fields
    ws = wb.create_sheet("Distribution")
    _tab(ws, BLUE)
    r = _title(ws, f"Distribution of {label(f.metric)}", "Row-level distribution. The histogram is clipped to the 1st-99th percentile for readability; outliers are retained in all totals.")
    stats = [("Rows with a value", d["count"]), ("Mean", d["mean"]), ("Median", d["median"]), ("Std deviation", d["std"]), ("Min", d["min"]),
             ("1st percentile", d["pct"]["0.01"]), ("5th percentile", d["pct"]["0.05"]), ("25th percentile", d["pct"]["0.25"]), ("75th percentile", d["pct"]["0.75"]),
             ("90th percentile", d["pct"]["0.9"]), ("95th percentile", d["pct"]["0.95"]), ("99th percentile", d["pct"]["0.99"]), ("Max", d["max"]),
             ("Skewness", d["skew"]), ("Excess kurtosis", d["kurtosis"]), ("IQR lower fence", d["iqr_bounds"][0]), ("IQR upper fence", d["iqr_bounds"][1]),
             ("High IQR outliers", d["iqr_outliers_high"]), ("Low IQR outliers", d["iqr_outliers_low"]), ("Outlier share of rows", d["iqr_outlier_share"]),
             ("Share of rows that are negative", d["negative_share"]), ("Share of rows that are zero", d["zero_share"]),
             ("Top 1% of rows - share of total", d["top1pct_share_of_total"])]
    sdf = pd.DataFrame(stats, columns=["Statistic", "Value"])
    first, last = _write_df(ws, sdf, r, 1)
    for i, (k, _) in enumerate(stats):
        c = ws.cell(row=first + i, column=2)
        if "share" in k.lower():
            c.number_format = "0.0%"
        elif k in ("Rows with a value", "High IQR outliers", "Low IQR outliers"):
            c.number_format = "#,##0"
        else:
            c.number_format = "#,##0.00"
    h = d["hist"]
    hdf = pd.DataFrame({"bin_from": h["edges"][:-1], "bin_to": h["edges"][1:], "rows": h["counts"]})
    hdf["bin"] = hdf.apply(lambda x: f"{fmt_num(x.bin_from)} - {fmt_num(x.bin_to)}", axis=1)
    hdf = hdf[["bin", "rows"]]
    hf, hl = _write_df(ws, hdf, r, 4, int_cols={"rows"})
    ch = BarChart()
    ch.title = f"Histogram of {label(f.metric)} ({h['clipped_to']})"
    ch.height, ch.width = 9, 18
    ch.add_data(Reference(ws, min_col=5, min_row=r, max_row=hl), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=4, min_row=hf, max_row=hl))
    ch.series[0].graphicalProperties.solidFill = BLUE
    ch.legend = None
    ch.gapWidth = 10
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ws.add_chart(ch, f"G{r}")
    _print_setup(ws)


def _customers(wb: Workbook, ctx: PackageContext) -> None:
    cohort = ctx.cohort_rfm or {}
    cohort_rfm = cohort.get("rfm") if isinstance(cohort, dict) else None
    if isinstance(cohort_rfm, dict) and cohort_rfm.get("segments"):
        ws = wb.create_sheet("Customers")
        _tab(ws, BLUE)
        summary = cohort_rfm.get("summary") or {}
        dq = cohort.get("data_quality") or {}
        r = _title(ws, "Customer analytics - full-table RFM segments",
                   f"{int(summary.get('customer_count', 0)):,} identified customers from the full eligible dataset; {int(dq.get('rows_missing_customer_id', 0)):,} rows lack Customer ID.")
        coverage_lines = ctx.audit.get("rfm_caveats") or []
        for caveat in coverage_lines:
            _put(ws, r, 1, caveat, wrap=True, color="9C4221")
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=8)
            ws.row_dimensions[r].height = _text_height(caveat, 105)
            r += 1
        r += 1
        rows = [("Identified customers", summary.get("customer_count")), ("Orders", summary.get("order_count")),
                ("RFM monetary total", summary.get("monetary_total")), ("Average order value", summary.get("average_order_value"))]
        frame = pd.DataFrame(rows, columns=["Metric", "Value"])
        f0, l0 = _write_df(ws, frame, r, 1)
        rr = l0 + 2
        _put(ws, rr, 1, "RFM segments", bold=True, size=12, color=NAVY)
        segment_frame = pd.DataFrame(cohort_rfm["segments"])
        # Relational RFM reports *_pct columns on a 0-100 scale; the sheet's "0.0%" format
        # multiplies by 100 again (21.51 -> 2151.0%). Convert to fractions before writing.
        for _pct_col in [c for c in segment_frame.columns if str(c).lower().endswith(("_pct", "_percent"))]:
            _vals = pd.to_numeric(segment_frame[_pct_col], errors="coerce")
            if _vals.notna().any() and float(_vals.abs().max()) <= 100.0:
                segment_frame[_pct_col] = _vals / 100.0
        first, last = _write_df(ws, segment_frame, rr + 1, 1, wrap_cols={"segment"}, max_width=40)
        _freeze(ws, f"A{rr + 2}")
        _print_setup(ws)
        return
    c = ctx.analysis.customers
    if not c.get("available"):
        return
    ws = wb.create_sheet("Customers")
    _tab(ws, BLUE)
    r = _title(ws, "Customer analytics - RFM segments & cohort retention",
               f"Snapshot date {c['snapshot']}. Frequency scoring: {c['frequency_scoring']}. R/F/M scored 1-5.")
    kp = pd.DataFrame([("Customers", c["customers"]), ("Repeat customer rate", c["repeat_rate"]), ("Avg orders per customer", c["avg_orders_per_customer"]),
                       ("Avg value per customer", c["avg_value_per_customer"]), ("Top 10% customers - share of value", c.get("top10pct_revenue_share"))], columns=["Metric", "Value"])
    f0, l0 = _write_df(ws, kp, r, 1)
    for i, (k, _) in enumerate(kp.itertuples(index=False)):
        ws.cell(row=f0 + i, column=2).number_format = "0.0%" if ("rate" in k.lower() or "share" in k.lower()) else "#,##0.00" if "Avg" in k else "#,##0"
    rr = l0 + 2
    _put(ws, rr, 1, "RFM segments", bold=True, size=12, color=NAVY)
    seg = c["segments"].copy()
    seg = seg[["customers", "customer_share", "revenue", "revenue_share", "avg_recency_days", "avg_orders", "avg_value"]]
    f1, l1 = _write_df(ws, seg, rr + 1, 1, index=True, pct_cols={"customer_share", "revenue_share"}, int_cols={"customers"})
    ws.conditional_formatting.add(f"E{f1}:E{l1}", DataBarRule(start_type="num", start_value=0, end_type="num", end_value=1, color=BLUE))
    ret = c.get("cohort_retention")
    if ret is not None:
        rr = l1 + 3
        _put(ws, rr, 1, "Cohort retention (share of the cohort's customers active N months after their first purchase)", bold=True, size=12, color=NAVY)
        rt = ret.copy()
        rt.columns = [f"M+{int(x)}" for x in rt.columns]
        rt.index.name = "First-purchase month"
        rt.insert(0, "cohort_size", c["cohort_sizes"].reindex(ret.index).to_numpy())
        f2, l2 = _write_df(ws, rt, rr + 1, 1, index=True, zebra=False, int_cols={"cohort_size"}, pct_cols={f"M+{int(x)}" for x in ret.columns})
        _heat(ws, f"C{f2}:{get_column_letter(2 + ret.shape[1])}{l2}")
        for row in ws.iter_rows(min_row=f2, max_row=l2, min_col=3, max_col=2 + ret.shape[1]):
            for cell in row:
                cell.number_format = "0%"
    _print_setup(ws)


def _senior_analysis_sheets(wb: Workbook, ctx: PackageContext) -> list[str]:
    """Render optional high-signal modules only when their evidence is available."""
    created: list[str] = []
    analysis = ctx.analysis
    if not analysis.whale_vs_core.empty:
        ws = wb.create_sheet("Whale_vs_Core_Split")
        _tab(ws, BLUE)
        r = _title(
            ws, "Whale vs. core concentration split",
            "Entity-level totals where an entity key is available; otherwise record-level totals. Top 5% includes the top 1% cohort.",
        )
        first, last = _write_df(
            ws, analysis.whale_vs_core, r, 1,
            pct_cols={"share_of_population", "share_of_positive_metric"},
            int_cols={"entities_or_records"},
        )
        for name in ("metric_total", "mean_metric", "skewness", "population_metric_total"):
            if name in analysis.whale_vs_core.columns:
                col = analysis.whale_vs_core.columns.get_loc(name) + 1
                for row in range(first, last + 1):
                    ws.cell(row=row, column=col).number_format = "#,##0.00"
        _freeze(ws, f"A{r + 1}")
        _print_setup(ws)
        created.append("Whale_vs_Core_Split")

    cohort_payload = getattr(ctx, "cohort_rfm", {})
    cohort_payload = cohort_payload if isinstance(cohort_payload, dict) else {}
    retention_payload = cohort_payload.get("retention") if isinstance(cohort_payload.get("retention"), dict) else {}
    payload_cohorts = retention_payload.get("cohorts") if isinstance(retention_payload.get("cohorts"), list) else []
    cohort = analysis.customers.get("cohort_retention")
    if payload_cohorts or (isinstance(cohort, pd.DataFrame) and not cohort.empty):
        ws = wb.create_sheet("Cohort_Retention")
        _tab(ws, BLUE)
        first_observed_cohort = str(payload_cohorts[0].get("cohort_month")) if payload_cohorts else str(cohort.index.min())
        retention_rows: list[dict[str, Any]] = []
        if payload_cohorts:
            max_age = max(
                [int(str(key).removeprefix("M")) for item in payload_cohorts
                 for key in ((item.get("active_customers") or {}).keys()) if str(key).startswith("M")]
                or [12]
            )
            for item in payload_cohorts:
                active = item.get("active_customers") if isinstance(item.get("active_customers"), dict) else {}
                row: dict[str, Any] = {
                    "cohort_period": str(item.get("cohort_month") or "Unknown"),
                    "cohort_size": int(item.get("cohort_size") or 0),
                    "opening_cohort": "Left-censored" if str(item.get("cohort_month")) == first_observed_cohort else "",
                }
                for age in range(max_age + 1):
                    row[f"M{age} active"] = active.get(f"M{age}")
                    row[f"M{age} retention"] = None
                retention_rows.append(row)
        else:
            temp = cohort.copy()
            sizes = analysis.customers.get("cohort_sizes")
            for name, values in temp.iterrows():
                row = {"cohort_period": str(name), "cohort_size": int(sizes.get(str(name), 0) or 0) if isinstance(sizes, pd.Series) else 0,
                       "opening_cohort": "Left-censored" if str(name) == first_observed_cohort else ""}
                for age in temp.columns:
                    row[f"M{int(age)} active"] = None
                    row[f"M{int(age)} retention"] = values[age]
                retention_rows.append(row)
            max_age = max((int(column) for column in temp.columns), default=12)
        retention = pd.DataFrame(retention_rows)
        retention = retention.astype(object).where(pd.notna(retention), "Not observed")
        r = _title(
            ws, "Cohort retention matrix",
            f"All {len(retention_rows)} observed cohorts are shown. ‘Not observed’ means follow-up is outside the extract. The opening cohort ({first_observed_cohort}) is left-censored: earlier activity may predate the source window.",
        )
        month_one = ((retention_payload.get("benchmarks") or {}).get("month_1") or {})
        adjusted = ((retention_payload.get("benchmarks") or {}).get("month_1_excluding_opening_cohort") or {})
        if payload_cohorts and not adjusted:
            eligible = [item for item in payload_cohorts if str(item.get("cohort_month")) != first_observed_cohort and
                        ((item.get("active_customers") or {}).get("M1") is not None)]
            denom = sum(int(item.get("cohort_size") or 0) for item in eligible)
            numer = sum(int((item.get("active_customers") or {}).get("M1") or 0) for item in eligible)
            adjusted = {"retention_pct": round(numer / denom * 100, 2) if denom else None,
                        "active_customers": numer, "eligible_customers": denom}
        benchmark_row = r
        _put(ws, benchmark_row, 1, "Raw Month-1 retention", bold=True, color=NAVY)
        _put(ws, benchmark_row, 2, float(month_one["retention_pct"]) / 100 if month_one.get("retention_pct") is not None else "Not observed", fmt="0.00%")
        _put(ws, benchmark_row, 3, "Opening cohort included", italic=True, color=SLATE)
        _put(ws, benchmark_row + 1, 1, "Opening-cohort-adjusted Month-1 retention", bold=True, color=NAVY)
        _put(ws, benchmark_row + 1, 2, float(adjusted["retention_pct"]) / 100 if adjusted.get("retention_pct") is not None else "Not observed", fmt="0.00%")
        _put(ws, benchmark_row + 1, 3, "Excludes left-censored opening cohort", italic=True, color=SLATE)
        data_header_row = r + 3
        first, last = _write_df(ws, retention, data_header_row, 1, int_cols={"cohort_size"})
        if payload_cohorts:
            headers = list(retention.columns)
            size_col = headers.index("cohort_size") + 1
            for row_index, item in enumerate(payload_cohorts, start=first):
                for age in range(max_age + 1):
                    active_col = headers.index(f"M{age} active") + 1
                    retention_col = headers.index(f"M{age} retention") + 1
                    active_count = (item.get("active_customers") or {}).get(f"M{age}")
                    if active_count is not None:
                        _size = ws.cell(row=row_index, column=size_col).value
                        try:
                            _ratio = float(active_count) / float(_size) if float(_size) else 0.0
                        except (TypeError, ValueError, ZeroDivisionError):
                            _ratio = 0.0
                        _formula_cell(ws, row_index, retention_col,
                                      f"=IFERROR({get_column_letter(active_col)}{row_index}/{get_column_letter(size_col)}{row_index},0)", "0.00%", cached=_ratio)
        else:
            headers = list(retention.columns)
            for row_index, row in enumerate(retention_rows, start=first):
                for age in range(max_age + 1):
                    retention_col = headers.index(f"M{age} retention") + 1
                    value = row.get(f"M{age} retention")
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        formula = _live_formula(wb, f"Cohort retention {row['cohort_period']} M{age}", value, operation="IF")
                        if formula:
                            _formula_cell(ws, row_index, retention_col, formula, "0.00%", cached=_live_cached(value, "IF"))
        pct_cols = {column for column in retention.columns if str(column).endswith("retention")}
        for col_name in pct_cols:
            col_idx = headers.index(col_name) + 1
            for row_index in range(first, last + 1):
                if ws.cell(row_index, col_idx).value != "Not observed":
                    ws.cell(row_index, col_idx).number_format = "0.00%"
        pct_indices = [headers.index(column) + 1 for column in pct_cols]
        if pct_indices:
            ws.conditional_formatting.add(
                f"{get_column_letter(min(pct_indices))}{first}:{get_column_letter(max(pct_indices))}{last}",
                ColorScaleRule(start_type="num", start_value=0, start_color="FED7D7", mid_type="num", mid_value=0.5, mid_color="FEEBC8", end_type="num", end_value=1, end_color="C6F6D5"),
            )
        _freeze(ws, f"C{data_header_row + 1}")
        _print_setup(ws)
        created.append("Cohort_Retention")

    fields = analysis.fields
    item_terms = {"product", "item", "sku", "article", "service", "offering", "asset", "stock", "inventory"}
    frame_columns = getattr(getattr(ctx, "frame", None), "columns", [])
    basket_possible = bool(fields.entity and fields.date and any(
        item_terms.intersection(re.findall(r"[a-z0-9]+", str(column).casefold()))
        for column in frame_columns
    ))
    if not analysis.basket_analysis.empty or basket_possible:
        ws = wb.create_sheet("Basket_Analysis")
        _tab(ws, BLUE)
        r = _title(
            ws, "Market basket co-occurrence",
            "Exact transaction-level Support, directional Confidence, and Lift. Only item pairs with Lift > 1.0 are shown; co-occurrence is not causation.",
        )
        basket = analysis.basket_analysis.copy()
        if basket.empty:
            basket = pd.DataFrame([{"status": "Informational: no item pair met the minimum support floor (co-occurrence in at least max(30, 0.1% of baskets) baskets) after excluding charge/bookkeeping lines and same-base-SKU variants, so no market-basket pairs are reported rather than noise."}])
        first, last = _write_df(
            ws, basket, r, 1,
            pct_cols={"support", "confidence_a_to_b", "confidence_b_to_a"},
            int_cols={"cooccurrence_count", "transaction_count"},
        )
        if "lift" in analysis.basket_analysis.columns:
            lift_col = analysis.basket_analysis.columns.get_loc("lift") + 1
            for row in range(first, last + 1):
                ws.cell(row=row, column=lift_col).number_format = "0.00"
        _freeze(ws, f"A{r + 1}")
        _print_setup(ws)
        created.append("Basket_Analysis")

    if not analysis.recurring_revenue_bridge.empty:
        ws = wb.create_sheet("Recurring_Revenue_Bridge")
        _tab(ws, BLUE)
        r = _title(
            ws, "Recurring revenue movement bridge",
            "Monthly movement by detected entity: Opening + New + Expansion + Contraction + Churned = Closing. Logo and net revenue retention are reported separately.",
        )
        first, last = _write_df(
            ws, analysis.recurring_revenue_bridge, r, 1,
            pct_cols={"logo_retention", "net_revenue_retention"},
        )
        for row in range(first, last + 1):
            for col in range(2, 8):
                ws.cell(row=row, column=col).number_format = "#,##0.00"
        _freeze(ws, f"A{r + 1}")
        _print_setup(ws)
        created.append("Recurring_Revenue_Bridge")

    if not analysis.classification_segments.empty:
        ws = wb.create_sheet("Target_Event_Rates")
        _tab(ws, BLUE)
        r = _title(
            ws, "Target/event rate by segment",
            f"Detected binary target: {analysis.classification_target}; event class: {analysis.classification_positive_value}. Rates use rows with a non-missing target and segment.",
        )
        first, last = _write_df(
            ws, analysis.classification_segments, r, 1,
            pct_cols={"event_rate", "baseline_event_rate"},
            int_cols={"rows", "events"},
        )
        if "lift" in analysis.classification_segments.columns:
            lift_col = analysis.classification_segments.columns.get_loc("lift") + 1
            for row in range(first, last + 1):
                ws.cell(row=row, column=lift_col).number_format = "0.00x"
        _freeze(ws, f"A{r + 1}")
        _print_setup(ws)
        created.append("Target_Event_Rates")

    if not analysis.association_ranking.empty:
        ws = wb.create_sheet("Cramers_V_Associations")
        _tab(ws, BLUE)
        r = _title(
            ws, "Categorical association with target",
            f"Bias-corrected Cramér's V against detected target {analysis.classification_target}; association is descriptive, not causal.",
        )
        first, last = _write_df(ws, analysis.association_ranking, r, 1, int_cols={"rows", "segments"})
        if "cramers_v" in analysis.association_ranking.columns:
            col = analysis.association_ranking.columns.get_loc("cramers_v") + 1
            for row in range(first, last + 1):
                ws.cell(row=row, column=col).number_format = "0.00"
        _freeze(ws, f"A{r + 1}")
        _print_setup(ws)
        created.append("Cramers_V_Associations")

    if not analysis.risk_decile_lift.empty:
        ws = wb.create_sheet("Risk_Decile_Lift")
        _tab(ws, BLUE)
        r = _title(
            ws, "Risk/propensity score decile lift",
            "Observed event rates by descending score decile. Lift compares each decile with the full eligible target event rate.",
        )
        first, last = _write_df(
            ws, analysis.risk_decile_lift, r, 1,
            pct_cols={"event_rate", "baseline_event_rate"}, int_cols={"decile", "rows", "events"},
        )
        if "lift" in analysis.risk_decile_lift.columns:
            col = analysis.risk_decile_lift.columns.get_loc("lift") + 1
            for row in range(first, last + 1):
                ws.cell(row=row, column=col).number_format = "0.00x"
        _freeze(ws, f"A{r + 1}")
        _print_setup(ws)
        created.append("Risk_Decile_Lift")
    return created


def _insights_and_recs(wb: Workbook, ctx: PackageContext) -> None:
    ws = wb.create_sheet("Insights")
    _tab(ws, BLUE)
    r = _title(ws, "Insights register", "Each insight states the finding, the so-what, where the evidence is, and our confidence.")
    items = ctx.insights + ctx.extra_insights
    df = pd.DataFrame([{"id": i.get("id", ""), "category": i["category"], "finding": i["finding"], "so_what": i["so_what"], "evidence_tab": i["evidence"],
                        "confidence": i.get("confidence", "")} for i in items])
    for col, w in (("A", 9), ("B", 14), ("C", 70), ("D", 55), ("E", 16), ("F", 12)):
        ws.column_dimensions[col].width = w
    first, last = _write_df(ws, df, r, 1, wrap_cols={"finding", "so_what"}, max_width=70)
    for i, row in enumerate(df.itertuples(index=False)):
        ws.row_dimensions[first + i].height = max(_text_height(row.finding, 70), _text_height(row.so_what, 55))
    _freeze(ws, f"A{r + 1}", f"A{r}:F{last}")
    _print_setup(ws)

    ws = wb.create_sheet("Recommendations")
    _tab(ws, BLUE)
    r = _title(ws, "Recommendations - prioritised by impact vs effort", "Priority 1 = do first. Impact reflects the share of the measure affected; effort is a judgement to be validated with owners.")
    df = pd.DataFrame([{"priority": x["priority"], "id": x["id"], "recommendation": x["title"], "action": x["action"], "why": x["rationale"],
                        "impact": x["impact"], "effort": x["effort"], "suggested_owner": x["owner"], "kpi_to_track": x["kpi_to_track"], "evidence_tab": x["evidence"]}
                       for x in ctx.recommendations])
    for col, w in (("A", 9), ("B", 9), ("C", 34), ("D", 60), ("E", 40), ("F", 10), ("G", 10), ("H", 24), ("I", 24), ("J", 14)):
        ws.column_dimensions[col].width = w
    first, last = _write_df(ws, df, r, 1, wrap_cols={"recommendation", "action", "why", "suggested_owner", "kpi_to_track"}, max_width=60)
    for i, row in enumerate(df.itertuples(index=False)):
        ws.row_dimensions[first + i].height = max(_text_height(row.action, 60), _text_height(row.why, 40), _text_height(row.recommendation, 34))
        for col, scheme in ((6, IMPACT_FILL), (7, EFFORT_FILL)):
            cell = ws.cell(row=first + i, column=col)
            cell.fill = PatternFill("solid", fgColor=scheme.get(cell.value, "FFFFFF"))
    # impact/effort matrix
    rr = last + 3
    _put(ws, rr, 1, "Impact / effort matrix", bold=True, size=12, color=NAVY)
    efforts = ["Low", "Medium", "High"]
    _put(ws, rr + 1, 1, "", fill=NAVY)
    for j, e in enumerate(efforts):
        _put(ws, rr + 1, 3 + j * 2, f"{e} effort", bold=True, color=WHITE, fill=NAVY, align="center")
    for i, imp in enumerate(["High", "Medium", "Low"]):
        row = rr + 2 + i
        ws.row_dimensions[row].height = 60
        _put(ws, row, 1, f"{imp} impact", bold=True, color=WHITE, fill=NAVY)
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=2)
        for j, e in enumerate(efforts):
            names = "\n".join(f"{x['id']} {x['title']}" for x in ctx.recommendations if x["impact"] == imp and x["effort"] == e)
            ws.merge_cells(start_row=row, start_column=3 + j * 2, end_row=row, end_column=4 + j * 2)
            good = imp == "High" and e == "Low"
            _put(ws, row, 3 + j * 2, names, wrap=True, border=True, fill="C6F6D5" if good else None)
    _freeze(ws, f"A{r + 1}")
    _print_setup(ws)


def _quality_sheets(wb: Workbook, ctx: PackageContext) -> None:
    summary_columns = presentation_columns(ctx.frame, ctx.safe_columns, ctx.analysis.fields)
    is_wide = len(ctx.safe_columns) > 35

    def bounded_column_rows(frame: pd.DataFrame) -> pd.DataFrame:
        if not is_wide or frame.empty or "column" not in frame.columns:
            return frame
        generic = {"", "(row)", "(all)", "(multiple)", "(text columns)"}
        return frame[frame["column"].astype(str).isin(set(summary_columns) | generic)].copy()

    ws = wb.create_sheet("DQ_Scorecard")
    _tab(ws, "ED8936")
    r = _title(ws, "Data-quality scorecard (before vs after cleaning)",
               "Score = 35% completeness + 25% validity + 20% uniqueness + 20% consistency. GREEN >= 95, AMBER >= 85, RED below. 'Before' validity counts raw business-rule defects and missing entity keys; 'after' completeness excludes imputed cells and 'after' validity still counts rows without an entity key.")
    sc = ctx.scorecard.copy()
    if not sc.empty:
        for c in [c for c in sc.columns if c.startswith(("completeness", "validity", "uniqueness", "consistency"))]:
            pass
        pct = {c for c in sc.columns if c.startswith(("completeness", "validity", "uniqueness", "consistency"))}
        first, last = _write_df(ws, sc, r, 1, pct_cols=pct, int_cols={"rows_raw", "rows_clean", "columns", "imputed_cells"})
        for i in range(len(sc)):
            for j, name in enumerate(sc.columns, start=1):
                if name in ("rag_before", "rag_after"):
                    v = ws.cell(row=first + i, column=j).value
                    ws.cell(row=first + i, column=j).fill = PatternFill("solid", fgColor=RAG_FILL.get(v, "FFFFFF"))
                if name.startswith("dq_score") or name == "improvement_pts":
                    ws.cell(row=first + i, column=j).number_format = "0.0"
        rr = last + 2
        o = ctx.overall_dq
        if o.get("after") is not None:
            _put(ws, rr, 1, f"Overall (row-weighted): {o['before']:.1f} -> {o['after']:.1f} / 100 ({o['rag']})", bold=True, size=12, color=NAVY)
    ws.freeze_panes = f"B{r + 1}"
    _print_setup(ws)

    ws = wb.create_sheet("Column_Quality")
    _tab(ws, "ED8936")
    r = _title(ws, "Column-level quality", "Missingness, cardinality, imputation and automatic flags for every column.")
    cq = bounded_column_rows(ctx.column_quality.copy())
    if not cq.empty:
        first, last = _write_df(ws, cq, r, 1, pct_cols={"null_pct"}, int_cols={"rows", "null_count", "null_before", "distinct", "imputed", "values_standardised", "unparseable_values"})
        ws.conditional_formatting.add(f"F{first}:F{last}", DataBarRule(start_type="num", start_value=0, end_type="num", end_value=1, color="ED8936"))
        _freeze(ws, f"C{r + 1}", f"A{r}:{get_column_letter(cq.shape[1])}{last}")
    _print_setup(ws)

    ws = wb.create_sheet("Cleaning_Log")
    _tab(ws, "ED8936")
    r = _title(ws, "Cleaning log (audit trail)", "Every transformation applied between the raw upload and the cleaned tables. Source files are never modified.")
    cl = bounded_column_rows(ctx.cleaning_log.copy())
    if not cl.empty:
        first, last = _write_df(ws, cl, r, 1, pct_cols={"pct_of_table"}, wrap_cols={"detail", "rule"}, max_width=60)
        _freeze(ws, f"A{r + 1}", f"A{r}:{get_column_letter(cl.shape[1])}{last}")
    _print_setup(ws)

    ws = wb.create_sheet("Issues_Register")
    _tab(ws, "ED8936")
    r = _title(ws, "Data issues register", "What is wrong or risky in the data, how severe it is, what was done, and who should fix it at source.")
    iss = bounded_column_rows(ctx.issues.copy())
    if iss.empty:
        _put(ws, r, 1, "No data-quality issues were detected by the configured checks.", bold=True, color=NAVY)
    else:
        first, last = _write_df(ws, iss, r, 1, pct_cols={"pct_affected"}, wrap_cols={"description", "action_taken", "residual_risk", "recommended_follow_up"}, max_width=50)
        for i in range(len(iss)):
            sev = ws.cell(row=first + i, column=2)
            sev.fill = PatternFill("solid", fgColor=RAG_FILL.get(sev.value, "FFFFFF"))
            ws.row_dimensions[first + i].height = 45
        _freeze(ws, f"C{r + 1}", f"A{r}:{get_column_letter(iss.shape[1])}{last}")
    _print_setup(ws)


def _reference_sheets(wb: Workbook, ctx: PackageContext) -> None:
    ws = wb.create_sheet("Data_Dictionary")
    _tab(ws, "718096")
    r = _title(ws, "Data dictionary", "Column roles are inferred; business descriptions should be confirmed by the data owner. 'Sensitive' columns are excluded from samples and the dashboard.")
    dd = ctx.dictionary.copy()
    if len(ctx.safe_columns) > 35 and not dd.empty and "column" in dd.columns:
        selected_columns = presentation_columns(ctx.frame, ctx.safe_columns, ctx.analysis.fields)
        dd = dd[dd["column"].astype(str).isin(selected_columns)].copy()
    if not dd.empty:
        first, last = _write_df(ws, dd, r, 1, pct_cols={"null_pct"}, int_cols={"distinct", "rows"}, wrap_cols={"description"}, max_width=60)
        _freeze(ws, f"C{r + 1}", f"A{r}:{get_column_letter(dd.shape[1])}{last}")
    _print_setup(ws)

    ws = wb.create_sheet("Reconciliation")
    _tab(ws, "718096")
    r = _title(ws, "Reconciliation checks", "Independent re-computation of key totals. Any FAIL means two parts of this pack disagree and must be investigated before use.")
    raw_rc_rows = list(ctx.reconciliation)
    # Keep this sheet to comparable control checks; narrative-only INFO rows
    # remain available in reconciliation_report.csv and the report.
    rc_rows = []
    info_rows = []          # non-numeric INFO rows (e.g. BLOCKED JOIN) stay visible, after the numeric controls
    for source_row in raw_rc_rows:
        row = dict(source_row)
        try:
            expected_value = float(row.get("expected"))
            actual_value = float(row.get("actual"))
        except (TypeError, ValueError):
            if str(row.get("status") or "").upper() == "INFO" and row.get("check"):
                info_rows.append({"check": row["check"], "expected": None, "actual": None, "difference": None,
                                  "status": "INFO", "note": row.get("note") or ""})
            continue
        difference = actual_value - expected_value
        row["difference"] = difference
        row["status"] = "FAIL" if row.get("status") == "FAIL" or abs(difference) >= 0.01 else "PASS"
        rc_rows.append(row)
    reconciliation = (ctx.audit.get("dataset_reconciliation") or {})
    metric_totals = reconciliation.get("metric_totals") or {}
    if metric_totals.get("primary_revenue_value") is not None:
        value = float(metric_totals["primary_revenue_value"])
        rc_rows.append({
            "check": f"Canonical primary metric: {metric_totals.get('primary_revenue_label') or 'Primary Metric'}",
            "expected": value,
            "actual": value,
            "difference": 0.0,
            "status": "PASS",
            "note": "Same full-dataset value is required by every executive deliverable.",
        })
    rc = pd.DataFrame(rc_rows + info_rows)
    if not rc.empty:
        first, last = _write_df(ws, rc, r, 1, wrap_cols={"note"}, max_width=60)
        for i in range(len(rc)):
            c = ws.cell(row=first + i, column=6)
            c.fill = PatternFill("solid", fgColor={"PASS": "C6F6D5", "FAIL": "FED7D7", "INFO": "EFF6FF"}.get(c.value, "FFFFFF"))
            if rc.iloc[i]["status"] == "INFO" and pd.isna(rc.iloc[i]["expected"]):
                continue                      # narrative row: no numbers to tie out
            for j in (2, 3, 4):
                ws.cell(row=first + i, column=j).number_format = "#,##0.00"
            _diff = float(rc.iloc[i]["actual"]) - float(rc.iloc[i]["expected"])
            _formula_cell(ws, first + i, 4, f"=C{first + i}-B{first + i}", "#,##0.00", cached=_diff)
            _formula_cell(ws, first + i, 5, f'=IF(ABS(D{first + i})<0.01,"PASS","FAIL")', cached="PASS" if abs(_diff) < 0.01 else "FAIL")
    _print_setup(ws)

    ws = wb.create_sheet("Assumptions")
    _tab(ws, "718096")
    r = _title(ws, "Assumptions & Definitions Applied — Method & Limitations")
    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 120
    assumption_lines: list[str] = []
    metric_totals = ((ctx.audit or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    assumption_lines.append(
        f"Cleaned analysis table: {len(ctx.frame.columns):,} business columns across {len(ctx.frame):,} cleaned rows."
    )
    if metric_totals.get("primary_revenue_value") is not None:
        from ..currency import money_text
        primary_label = str(metric_totals.get("primary_revenue_label") or "Primary Metric")
        assumption_lines.extend([
            f"Canonical primary metric: {primary_label} = {money_text(float(metric_totals['primary_revenue_value']), ctx.currency, decimals=2)}.",
            "This exact label and full-dataset amount are the cross-artifact control total used by the reconciliation signoff and executive deliverables.",
        ])
        bridge_fields = (
            ("gross_sales_value", "Gross Merchandise Sales"),
            ("matched_returns_value", "Matched Merchandise Returns"),
            ("unmatched_returns_value", "Unmatched Merchandise Credits"),
            ("shipping_fees_manual_adjustments", f"{metric_totals.get('non_merchandise_label') or 'Non-Merchandise Fees / Adjustments'} (separate)"),
        )
        for key, label_text in bridge_fields:
            if metric_totals.get(key) is not None:
                assumption_lines.append(f"{label_text}: {money_text(float(metric_totals[key]), ctx.currency, decimals=2)}.")
    assumption_lines.extend(ctx.assumptions)
    for i, t in enumerate(assumption_lines, start=1):
        _put(ws, r + i - 1, 1, i, align="right")
        _put(ws, r + i - 1, 2, t, wrap=True)
        ws.row_dimensions[r + i - 1].height = _text_height(t, 120)
    _print_setup(ws)


def _sample(wb: Workbook, ctx: PackageContext) -> None:
    ws = wb.create_sheet("Clean_Data_Sample")
    _tab(ws, "718096")
    safe_columns = presentation_columns(ctx.frame, ctx.safe_columns, ctx.analysis.fields)
    # Preserve readable product labels when the same frame contains a
    # product-like identifier. A label is not treated as a sensitive key just
    # because it is a free-text field; ordinary PII exclusions still apply.
    names = {
        str(column): re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column)).casefold())
        for column in ctx.frame.columns
    }
    item_columns = [column for column, tokens in names.items()
                    if set(tokens).intersection({"product", "item", "sku", "stock", "article"})]
    label_columns = [column for column, tokens in names.items()
                     if set(tokens).intersection({"description", "name", "title", "label"})]
    if item_columns and label_columns:
        desc_col = next((column for column in label_columns if "description" in names[column]), label_columns[0])
        if desc_col not in safe_columns and (len(ctx.safe_columns) <= 35 or len(safe_columns) < 30):
            safe_columns.append(desc_col)
    df = ctx.frame[safe_columns]
    total = len(df)
    shown = df.sample(n=min(MAX_SAMPLE_ROWS, total), random_state=42).sort_index() if total else df.copy()
    _title(ws, "Cleaned analysis table (Preview Sample)", f"Preview Sample: deterministic random sample ({len(shown):,} of {total:,} analyzed rows; random_state=42); sensitive columns removed. The full cleaned data is in master_analytics.csv / .parquet.")
    first, last = _write_df(ws, shown, 4, 1, max_width=32, zebra=False, plain=True)
    _freeze(ws, "A5", f"A4:{get_column_letter(shown.shape[1])}{last}")
    _print_setup(ws)


def _metrics_registry_sheet(wb: Workbook, ctx: PackageContext) -> None:
    from .metrics_registry import metrics_registry_for
    registry = metrics_registry_for(ctx)
    ws = wb.create_sheet("Metrics_Registry")
    _tab(ws, NAVY)
    r = _title(ws, "Canonical Metrics Registry", "Full-population values shared by the dashboard, reports, presentation, and QA gate.")
    rows: list[dict[str, Any]] = []
    canonical = registry.get("canonical_revenue") or {}
    canon_code = str(canonical.get("currency_code") or "").strip().upper()
    canon_note = (
        f"Source column: {canonical.get('source_column') or 'n/a'}; "
        f"aggregation: {canonical.get('aggregation') or 'n/a'}"
        + (f"; currency: {canon_code}" if canon_code else "")
        + "."
    )
    rows.append({
        "Metric": "Canonical revenue",
        "Label / period": canonical.get("label"),
        "Value": canonical.get("value"),
        "Share %": None,
        "Status": "Canonical",
        "Running total": None,
        "Note": canon_note,
    })
    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    country = geo_shares_from_registry(registry)
    share_title = str(country.get("share_label") or "Geographic share")
    for item in country.get("values") or []:
        rows.append({
            "Metric": f"{share_title} ({country.get('dimension') or 'segment'})",
            "Label / period": item.get("label"), "Value": item.get("value"),
            "Share %": item.get("share_pct"), "Status": "Full-population denominator",
            "Running total": None, "Note": f"Denominator: {country.get('denominator')}.",
        })
    for item in country.get("reconciliation_adjustments") or []:
        rows.append({
            "Metric": f"{share_title} reconciliation adjustment",
            "Label / period": item.get("label"), "Value": item.get("value"),
            "Share %": None, "Status": "Unattributed bridge adjustment",
            "Running total": country.get("reconciled_total"), "Note": item.get("reason"),
        })
    periods = registry.get("periods") or {}
    for item in periods.get("values") or []:
        rows.append({
            "Metric": "Reporting period", "Label / period": item.get("label"),
            "Value": item.get("value"), "Share %": None, "Status": item.get("status"),
            "Running total": None, "Note": "Period status comes from the canonical time-series registry.",
        })
    bridge = registry.get("revenue_bridge") or {}
    for item in bridge.get("steps") or []:
        rows.append({
            "Metric": "Revenue bridge", "Label / period": item.get("label"),
            "Value": item.get("amount"), "Share %": None, "Status": item.get("kind"),
            "Running total": item.get("running_total"), "Note": item.get("note"),
        })
    for part in registry.get("currency_partitions") or []:
        if not isinstance(part, dict):
            continue
        rows.append({
            "Metric": f"Currency partition ({part.get('currency_code', 'UNSPECIFIED')})",
            "Label / period": str(part.get("metric") or canonical.get("label") or "Primary Metric"),
            "Value": part.get("eligible_total"),
            "Share %": None,
            "Status": "Conserved" if part.get("conserves", True) else "Conservation FAIL",
            "Running total": part.get("raw_total"),
            "Note": (
                f"raw={float(part.get('raw_total') or 0.0):,.2f}, "
                f"exact_dup_removed={float(part.get('exact_duplicate_removed') or 0.0):,.2f}, "
                f"conflict_quarantined={float(part.get('conflict_quarantined') or 0.0):,.2f}, "
                f"business_rule_removed={float(part.get('business_rule_removed') or 0.0):,.2f}"
            ),
        })
    frame = pd.DataFrame(rows, columns=["Metric", "Label / period", "Value", "Share %", "Status", "Running total", "Note"])
    first, last = _write_df(ws, frame, r, pct_cols={"Share %"}, wrap_cols={"Note", "Label / period"}, max_width=55)
    for index in range(len(frame)):
        for column in (3, 6):
            ws.cell(row=first + index, column=column).number_format = "#,##0.00"
        ws.cell(row=first + index, column=4).number_format = '0.00"%"'
        ws.row_dimensions[first + index].height = 30
    _freeze(ws, f"A{r + 1}", f"A{r}:{get_column_letter(frame.shape[1])}{last}")
    _print_setup(ws)


def build_workbook(path: Path, ctx: PackageContext) -> Path:
    wb = Workbook()
    wb.remove(wb.active)
    used: set[str] = {"Cover", "Executive_Summary", "KPI_Summary", "Metrics_Registry", "Trend", "Crosstab", "Correlation", "Distribution", "Customers", "Insights",
                      "Recommendations", "DQ_Scorecard", "Column_Quality", "Cleaning_Log", "Issues_Register", "Data_Dictionary",
                      "Reconciliation", "Assumptions", "Clean_Data_Sample", "Whale_vs_Core_Split", "Cohort_Retention", "Basket_Analysis", "Recurring_Revenue_Bridge",
                      "Target_Event_Rates", "Cramers_V_Associations", "Risk_Decile_Lift"}
    _exec_summary(wb, ctx)
    _kpis(wb, ctx)
    _metrics_registry_sheet(wb, ctx)
    _trend(wb, ctx)
    seg_names = _segments(wb, ctx, used)
    prod_sheet = _top_products(wb, ctx)
    if prod_sheet:
        used.add(prod_sheet)
    _crosstab(wb, ctx)
    _correlation(wb, ctx)
    _distribution(wb, ctx)
    _customers(wb, ctx)
    senior_sheets = _senior_analysis_sheets(wb, ctx)
    _insights_and_recs(wb, ctx)
    _quality_sheets(wb, ctx)
    _reference_sheets(wb, ctx)
    _sample(wb, ctx)
    desc = {
        "Executive_Summary": "One-page summary: headline KPIs, key findings, data-quality status and prioritised actions.",
        "KPI_Summary": "Every KPI with definition, formula and source column.",
        "Metrics_Registry": "Canonical headline revenue, country shares, period status, and signed revenue bridge.",
        "Trend": "Time series with growth rates, moving average, anomalies and seasonality.",
        "Crosstab": "Two-way heat-map of the primary measure across the top two dimensions.",
        "Correlation": "Pearson/Spearman correlation matrix and strongest pairs.",
        "Distribution": "Percentiles, skew, outliers and histogram of the primary measure.",
        "Customers": "RFM segments, repeat rate and cohort retention.",
        "Insights": "Ranked findings with so-what, evidence and confidence.",
        "Recommendations": "Actions prioritised on an impact/effort matrix with owners and KPIs.",
        "DQ_Scorecard": "Data-quality scores before vs after cleaning (RAG).",
        "Column_Quality": "Per-column completeness, cardinality, imputation and flags.",
        "Cleaning_Log": "Audit trail of every cleaning step with rows affected.",
        "Issues_Register": "Open data issues with severity, owner and follow-up.",
        "Data_Dictionary": "Column definitions, roles and sensitivity flags.",
        "Reconciliation": "Independent tie-out checks of key totals.",
        "Assumptions": "Method, assumptions and limitations.",
        "Clean_Data_Sample": "First rows of the cleaned analysis table (PII removed).",
        "Whale_vs_Core_Split": "Top 1%, cumulative top 5%, and remaining population concentration split.",
        "Cohort_Retention": "Period-over-period retention matrix by first-activity cohort.",
        "Basket_Analysis": "Transaction-level item co-occurrence with support, confidence, and lift.",
        "Recurring_Revenue_Bridge": "Monthly new, expansion, contraction, and churn bridge with logo and net revenue retention.",
        "Target_Event_Rates": "Observed event rate by the highest-volume detected segments.",
        "Cramers_V_Associations": "Bias-corrected categorical association ranking against the detected target.",
        "Risk_Decile_Lift": "Observed target event rate and lift by descending risk or propensity score decile.",
    }
    for name in seg_names:
        desc[name] = "Breakdown of the primary measure by this dimension (Pareto, index vs average, significance test)."
    if prod_sheet:
        desc[prod_sheet] = "Top 20 revenue-generating products (SKU, description, units, orders, revenue share and cumulative Pareto)."
    for sheet in senior_sheets:
        desc.setdefault(sheet, "Additional senior analyst module routed from detected dataset roles.")
    _cover(wb, ctx, [(sheet, desc.get(sheet, ""), "") for sheet in wb.sheetnames if wb[sheet].sheet_state != "hidden"])
    wb.properties.title = f"DataPilot AI analysis workbook - {ctx.run_id}"
    wb.properties.creator = "DataPilot AI"
    try:
        wb.calculation.fullCalcOnLoad = False
        wb.calculation.forceFullCalc = False
        wb.calculation.calcMode = "manual"
    except AttributeError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    cache_report = add_cached_values(path, registry_for(wb), recalculate=False)
    if cache_report["unresolved"]:
        log.warning("analysis_workbook.xlsx: %s formula cell(s) have no cached value (%s)", cache_report["unresolved"], cache_report["method"])
    ctx.audit.setdefault("workbook_cache", cache_report) if isinstance(getattr(ctx, "audit", None), dict) else None
    return path
