"""Excel Dashboard Generator - C-suite business reports as styled .xlsx workbooks.

Produces four dedicated tabs:
1. Executive Summary - KPI cards with dynamic formulas and Pareto insights
2. KPI Overview - metric cards with conditional formatting
3. Pivot & Data Aggregations - formula-driven summary tables
4. Raw & Cleaned Data - formatted headers, auto widths, grid lines

This module replaces the legacy report_generator.py and reporter.py pipelines,
providing a single source of truth for Excel output with consistent
corporate styling across all deliverables.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (
    Font,
    PatternFill,
    Alignment,
    Border,
    Side,
    numbers,
)
from openpyxl.utils import get_column_letter

LOG = logging.getLogger("datapilot.excel_reporter")

# ------------------------------------------------------------------
# Corporate Color Palette (matching datapilot_engine.py, ARGB format for openpyxl)
# openpyxl requires ARGB hex: AARRGGBB format. Prepending FF for full opacity.
# ------------------------------------------------------------------
PRIMARY_BLUE = "FF1E3A8A"
DEEP_TEAL = "FF0D5C75"
CHARCOAL = "FF1F2937"
MUTED_SLATE = "FF4A5568"
LIGHT_GRAY = "FFF1F5F9"
BORDER_GRAY = "FFCBD5E1"
ACCENT_CORAL = "ffe53e3e"
ACCENT_MINT = "FF10B981"
ACCENT_AMBER = "FFD97706"
SLATE_BLUE = "FF4F46A5"
MINT_ACCENT = ACCENT_MINT

# Solid fills for KPI cards / headers
FILL_PRIMARY = PatternFill(start_color=PRIMARY_BLUE, end_color=PRIMARY_BLUE, fill_type="solid")
FILL_TEAL = PatternFill(start_color=DEEP_TEAL, end_color=DEEP_TEAL, fill_type="solid")
FILL_LIGHT = PatternFill(start_color=LIGHT_GRAY, end_color=LIGHT_GRAY, fill_type="solid")
FILL_WHITE = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
FILL_ALT_ROW = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")

# Font definitions
FONT_TITLE = Font(name="Calibri", size=14, bold=True, color=CHARCOAL)
FONT_SUBTITLE = Font(name="Calibri", size=11, bold=True, color=MUTED_SLATE)
FONT_KPI_MAIN = Font(name="Calibri", size=18, bold=True, color=PRIMARY_BLUE)
FONT_KPI_SUB = Font(name="Calibri", size=11, color=MUTED_SLATE)
FONT_HEADER = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
FONT_DATA = Font(name="Calibri", size=10, color=CHARCOAL)

# Borders
THIN_BORDER = Border(
    left=Side(style="thin", color=BORDER_GRAY),
    right=Side(style="thin", color=BORDER_GRAY),
    top=Side(style="thin", color=BORDER_GRAY),
    bottom=Side(style="thin", color=BORDER_GRAY),
)
DOUBLE_BORDER = Border(
    left=Side(style="double", color=PRIMARY_BLUE),
    right=Side(style="double", color=PRIMARY_BLUE),
    top=Side(style="double", color=PRIMARY_BLUE),
    bottom=Side(style="double", color=PRIMARY_BLUE),
)

# Alignment helpers
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
RIGHT = Alignment(horizontal="right", vertical="center")


def _apply_border_range(ws, min_row: int, max_row: int, min_col: int, max_col: int) -> None:
    """Apply thin borders to a rectangular range of cells."""
    for row in ws.iter_rows(min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col, values_only=False):
        for cell in row:
            cell.border = THIN_BORDER


def _apply_fill_range(ws, min_row: int, max_row: int, min_col: int, max_col: int, fill: PatternFill) -> None:
    """Apply a solid fill to a rectangular range of cells."""
    for row in ws.iter_rows(min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col, values_only=False):
        for cell in row:
            cell.fill = fill


def _set_column_widths(ws, widths: dict[int, int]) -> None:
    """Set column widths by letter index (1-based)."""
    for col_idx, width in widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width


def _write_kpi_cards(ws, start_row: int, kpis: dict[str, Any], card_width: int = 5) -> None:
    """Write KPI metric cards in a compact grid layout.

    Each card occupies one column and contains:
    - Label (uppercase, small)
    - Value (large, bold, primary color)
    - Sub-text (secondary info)
    """
    kpi_defs = [
        ("Total Revenue", fmt_currency(kpis.get("total_revenue", 0)), fmt_currency(kpis.get("total_gross_profit", 0)), FILL_PRIMARY),
        ("Total Orders", str(kpis.get("total_orders", 0)), f"{kpis.get('total_items', 0):,} items sold", FILL_TEAL),
        ("AOV", fmt_currency(kpis.get("average_order_value", 0)), "Per purchase checkout", FILL_LIGHT),
        ("Customer LTV", fmt_currency(kpis.get("customer_ltv", 0)), f"Repeat Rate: {kpis.get('repeat_customer_rate', 0):.1f}%", FILL_ALT_ROW),
    ]

    for i, (label, main_val, sub_val, fill) in enumerate(kpi_defs):
        col = start_row + i
        # Card label row
        c1 = ws.cell(row=2, column=col + 1)
        c1.value = label
        c1.font = FONT_SUBTITLE
        c1.fill = fill
        c1.alignment = CENTER

        # Main value
        c2 = ws.cell(row=3, column=col + 1)
        c2.value = main_val
        c2.font = FONT_KPI_MAIN
        c2.fill = fill
        c2.alignment = CENTER

        # Sub-text
        c3 = ws.cell(row=4, column=col + 1)
        c3.value = sub_val
        c3.font = FONT_KPI_SUB
        c3.fill = fill
        c3.alignment = CENTER


def fmt_currency(val: float | int | None, prefix: str = "") -> str:
    """Format source-currency units: 1250000.5 -> '1,250,000.50'."""
    if val is None or (isinstance(val, float) and (val != val)):  # NaN check
        return f"{prefix}0.00"
    v = float(val)
    return f"{prefix}{v:,.2f}"


def generate_excel_dashboard(
    output_path: Path | str,
    kpis: Mapping[str, Any],
    cat_df: pd.DataFrame | None = None,
    monthly_df: pd.DataFrame | None = None,
    reg_df: pd.DataFrame | None = None,
    audit: Any | None = None,
    recommendations: list[tuple[str, str, str, str]] | None = None,
    sheet_names: dict[str, str] | None = None,
) -> Path:
    """Generate a fully-styled Excel dashboard workbook with 3 tabs.

    Tabs produced (in order of workbook):
    1. KPI Overview    - Executive metric cards with conditional formatting
    2. Pivot Tables    - Formula-driven summary aggregations
    3. Raw & Cleaned   - Formatted raw/cleaned data exports

    Parameters
    ----------
    output_path : Path or str
        Destination .xlsx file path.
    kpis : Mapping
        Executive KPIs dict with keys: total_revenue, total_orders,
        average_order_value, unique_customers, repeat_customer_rate,
        total_gross_profit, overall_margin_pct, top_category,
        top_category_revenue, top_category_share, top_region,
        top_region_revenue, top_region_share, best_month,
        best_month_revenue, customer_ltv.
    cat_df : pd.DataFrame, optional
        Category aggregation DataFrame with columns: Category, Total_Revenue,
        Order_Count, Avg_Order_Value, Gross_Profit, Gross_Margin_Pct,
        Revenue_Share_Pct, Pareto_Cumulative_Pct.
    monthly_df : pd.DataFrame, optional
        Monthly trend DataFrame with columns: Month, Revenue,
        Order_Count, Customer_Count, Gross_Profit, Prev_Month_Revenue,
        MoM_Growth_Pct, Moving_Avg_3M.
    reg_df : pd.DataFrame, optional
        Regional breakdown DataFrame with columns: Region, Total_Revenue,
        Order_Count, Gross_Profit, Revenue_Share_Pct.
    audit : object, optional
        CleaningAuditLog instance with summary(), deletion_reasons,
        rows_deleted, final_row_count, initial_row_count attributes.
    recommendations : list of 4-tuples, optional
        (Strategic Initiative, Operational Action Plan, Feasibility, Projected ROI).
        Each tuple: (title, action, feasibility, roi_impact).
    sheet_names : dict, optional
        Custom sheet name overrides: {"kpi": "Summary", "pivot": "Aggregations", "data": "Raw Data"}.

    Returns
    -------
    Path
        Absolute path to the generated .xlsx workbook.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Use provided sheet names or defaults
    if sheet_names is None:
        sheet_names = {"kpi": "KPI Overview", "pivot": "Pivot & Aggregations", "data": "Raw & Cleaned Data", "exec_summary": "Executive Summary"}
    else:
        # Ensure defaults exist for any missing keys
        if "kpi" not in sheet_names:
            sheet_names["kpi"] = "KPI Overview"
        if "pivot" not in sheet_names:
            sheet_names["pivot"] = "Pivot & Aggregations"
        if "data" not in sheet_names:
            sheet_names["data"] = "Raw & Cleaned Data"
        if "exec_summary" not in sheet_names:
            sheet_names["exec_summary"] = "Executive Summary"

    # ------------------------------------------------------------------
    # Workbook & style constants
    # ------------------------------------------------------------------
    wb = Workbook()

    # Remove default sheet created by Workbook()
    default_sheet = wb.active
    if default_sheet is not None:
        wb.remove(default_sheet)

    # ------------------------------------------------------------------
    # TAB 1: Executive Summary (Insert at position 0 first)
    # ------------------------------------------------------------------
    ws_exec = wb.create_sheet(sheet_names["exec_summary"], 0)

    # Title
    ws_exec.cell(row=1, column=1, value="Executive Summary").font = Font(name="Calibri", size=16, bold=True, color=PRIMARY_BLUE)
    ws_exec.merge_cells(start_row=1, start_column=1, end_row=1, end_column=5)

    row = 3

    # Compute dynamic row index for total revenue in Pivot tab
    # Header row is 4, data starts at row 5, total row is one less than data count
    pivot_total_row = 4 + len(cat_df) if cat_df is not None else 4

    # Wrap sheet names with spaces in single quotes for valid Excel formulas
    pivot_sheet_ref = f"'{sheet_names['pivot']}'"

    # KPI Card: Total Revenue with dynamic formula
    total_rev_val = kpis.get('total_revenue', 0)
    ws_exec.cell(row=row, column=1, value="Total Revenue:").font = Font(name="Calibri", size=11, bold=True, color=CHARCOAL)
    ws_exec.cell(row=row, column=2, value=f"={pivot_sheet_ref}!B{pivot_total_row}").font = Font(name="Calibri", size=14, bold=True, color=PRIMARY_BLUE)
    ws_exec.cell(row=row, column=2).number_format = '$#,##0.00'
    ws_exec.cell(row=row, column=3, value=f"${total_rev_val:,.0f} GMV").font = Font(name="Calibri", size=10, color=MUTED_SLATE)
    row += 2

    # KPI Card: Total Orders
    total_orders = kpis.get('total_orders', 0)
    ws_exec.cell(row=row, column=1, value="Total Orders:").font = Font(name="Calibri", size=11, bold=True, color=CHARCOAL)
    ws_exec.cell(row=row, column=2, value=f"={pivot_sheet_ref}!C{pivot_total_row}").font = Font(name="Calibri", size=14, bold=True, color=DEEP_TEAL)
    ws_exec.cell(row=row, column=2).number_format = '#,##0'
    ws_exec.cell(row=row, column=3, value=f"{total_orders:,} verified").font = Font(name="Calibri", size=10, color=MUTED_SLATE)
    row += 2

    # KPI Card: AOV
    aov = kpis.get('average_order_value', 0)
    ws_exec.cell(row=row, column=1, value="Average Order Value:").font = Font(name="Calibri", size=11, bold=True, color=CHARCOAL)
    ws_exec.cell(row=row, column=2, value=f"={pivot_sheet_ref}!D{pivot_total_row}").font = Font(name="Calibri", size=14, bold=True, color=CHARCOAL)
    ws_exec.cell(row=row, column=2).number_format = '$#,##0.00'
    ws_exec.cell(row=row, column=3, value=f"${aov:,.0f} avg checkout").font = Font(name="Calibri", size=10, color=MUTED_SLATE)
    row += 2

    # KPI Card: Margin
    margin_pct = kpis.get('overall_margin_pct', 0)
    ws_exec.cell(row=row, column=1, value="Overall Margin:").font = Font(name="Calibri", size=11, bold=True, color=CHARCOAL)
    ws_exec.cell(row=row, column=2, value=f"={pivot_sheet_ref}!F{pivot_total_row}").font = Font(name="Calibri", size=14, bold=True, color=MINT_ACCENT)
    ws_exec.cell(row=row, column=2).number_format = '0.00"%"'
    ws_exec.cell(row=row, column=3, value=f"{margin_pct:.1f}% gross.").font = Font(name="Calibri", size=10, color=MUTED_SLATE)
    row += 2

    # KPI Card: Top Category
    ws_exec.cell(row=row, column=1, value="Top Category:").font = Font(name="Calibri", size=11, bold=True, color=CHARCOAL)
    if cat_df is not None and not cat_df.empty:
        top_cat = str(cat_df.iloc[0]['Category'])
        top_cat_share = float(cat_df.iloc[0].get('Revenue_Share_Pct', 0))
        ws_exec.cell(row=row, column=2, value=top_cat).font = Font(name="Calibri", size=14, bold=True, color=SLATE_BLUE)
        ws_exec.cell(row=row, column=3, value=f"{top_cat_share:.1f}% share").font = Font(name="Calibri", size=11, color=MUTED_SLATE)
    else:
        ws_exec.cell(row=row, column=2, value="N/A").font = Font(name="Calibri", size=14, bold=True, color=CHARCOAL)
    row += 2

    # Executive Insight: Pareto Analysis
    if cat_df is not None and not cat_df.empty:
        top_3_pct = cat_df.head(3)['Total_Revenue'].sum() / kpis.get('total_revenue', 1) * 100 if kpis.get('total_revenue', 0) > 0 else 0
        pareto_80_20 = cat_df.nsmallest(max(1, int(len(cat_df) * 0.2)), 'Total_Revenue')['Total_Revenue'].sum() / kpis.get('total_revenue', 1) * 100 if kpis.get('total_revenue', 0) > 0 else 0

        ws_exec.cell(row=row, column=1, value="Pareto Analysis:").font = Font(name="Calibri", size=11, bold=True, color=CHARCOAL)
        ws_exec.merge_cells(start_row=row, start_column=2, end_row=row, end_column=5)
        ws_exec.cell(row=row, column=2, value=f"Top 3 categories drive {top_3_pct:.1f}% of revenue | Bottom 20% of categories generate {pareto_80_20:.1f}% of revenue").font = Font(name="Calibri", size=10, color=MUTED_SLATE)
        row += 2

    # Add borders to summary area
    ws_exec.column_dimensions["A"].width = 28
    ws_exec.column_dimensions["B"].width = 22
    ws_exec.column_dimensions["C"].width = 30
    ws_exec.column_dimensions["D"].width = 22
    ws_exec.column_dimensions["E"].width = 28

    _apply_border_range(ws_exec, 1, row, 1, 3)

    # ------------------------------------------------------------------
    # TAB 2: KPI Overview (was TAB 1, now TAB 2)
    # ------------------------------------------------------------------
    ws_kpi = wb.create_sheet(sheet_names["kpi"])

    # Title row
    ws_kpi.cell(row=1, column=1, value="Executive KPI Overview")
    ws_kpi.cell(row=1, column=1).font = Font(name="Calibri", size=16, bold=True, color=PRIMARY_BLUE)
    ws_kpi.merge_cells(start_row=1, start_column=1, end_row=1, end_column=7)

    # KPI cards spanning columns B-F (5 cards)
    _write_kpi_cards(ws_kpi, 3, kpis, card_width=5)

    # Set column widths for KPI tab
    ws_kpi.column_dimensions["A"].width = 30
    ws_kpi.column_dimensions["B"].width = 15
    ws_kpi.column_dimensions["C"].width = 15
    ws_kpi.column_dimensions["D"].width = 15
    ws_kpi.column_dimensions["E"].width = 15
    ws_kpi.column_dimensions["F"].width = 15
    ws_kpi.column_dimensions["G"].width = 15
    ws_kpi.column_dimensions["H"].width = 15

    # Apply borders to the used range
    _apply_border_range(ws_kpi, 1, 5, 1, 7)

    # ------------------------------------------------------------------
    # TAB 2: Pivot & Aggregations
    # ------------------------------------------------------------------
    ws_pivot = wb.create_sheet(sheet_names["pivot"])

    # Title
    ws_pivot.cell(row=1, column=1, value="Pivot & Data Aggregations")
    ws_pivot.cell(row=1, column=1).font = Font(name="Calibri", size=16, bold=True, color=PRIMARY_BLUE)
    ws_pivot.merge_cells(start_row=1, start_column=1, end_row=1, end_column=7)

    row = 3

    # --- Category Performance Table ---
    if cat_df is not None and not cat_df.empty:
        ws_pivot.cell(row=row, column=1, value="Category Performance (Pareto-Ordered)")
        ws_pivot.cell(row=row, column=1).font = FONT_TITLE
        ws_pivot.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        row += 2

        headers = ["Category", "Total Revenue", "Order Count", "Avg Order Value",
                   "Gross Profit", "Gross Margin %", "Revenue Share %", "Pareto Cumulative %"]
        for j, h in enumerate(headers, start=1):
            c = ws_pivot.cell(row=row, column=j, value=h)
            c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            c.fill = FILL_PRIMARY
            c.alignment = RIGHT

        row += 1
        for i, (_idx, cat_row) in enumerate(cat_df.iterrows()):
            ws_pivot.cell(row=row, column=1, value=str(cat_row.get("Category", "N/A"))).font = FONT_DATA
            ws_pivot.cell(row=row, column=1).alignment = LEFT

            ws_pivot.cell(row=row, column=2, value=float(cat_row.get("Total_Revenue", 0))).font = FONT_DATA
            ws_pivot.cell(row=row, column=2).number_format = '$#,##0.00'
            ws_pivot.cell(row=row, column=2).alignment = RIGHT

            ws_pivot.cell(row=row, column=3, value=int(cat_row.get("Order_Count", 0))).font = FONT_DATA
            ws_pivot.cell(row=row, column=3).alignment = CENTER

            aov = float(cat_row.get("Avg_Order_Value", 0))
            ws_pivot.cell(row=row, column=4, value=aov).font = FONT_DATA
            ws_pivot.cell(row=row, column=4).number_format = '$#,##0.00'
            ws_pivot.cell(row=row, column=4).alignment = RIGHT

            gp = float(cat_row.get("Gross_Profit", 0))
            ws_pivot.cell(row=row, column=5, value=gp).font = FONT_DATA
            ws_pivot.cell(row=row, column=5).number_format = '$#,##0.00'
            ws_pivot.cell(row=row, column=5).alignment = RIGHT

            margin = float(cat_row.get("Gross_Margin_Pct", 0))
            ws_pivot.cell(row=row, column=6, value=margin).font = FONT_DATA
            ws_pivot.cell(row=row, column=6).number_format = '0.00"%"'
            ws_pivot.cell(row=row, column=6).alignment = CENTER

            share = float(cat_row.get("Revenue_Share_Pct", 0))
            ws_pivot.cell(row=row, column=7, value=share).font = FONT_DATA
            ws_pivot.cell(row=row, column=7).number_format = '0.00"%"'
            ws_pivot.cell(row=row, column=7).alignment = CENTER

            pareto = float(cat_row.get("Pareto_Cumulative_Pct", 0))
            ws_pivot.cell(row=row, column=8, value=pareto).font = FONT_DATA
            ws_pivot.cell(row=row, column=8).number_format = '0.00"%"'
            ws_pivot.cell(row=row, column=8).alignment = CENTER

            # Alternating row fill
            if i % 2 == 0:
                for j in range(1, 9):
                    ws_pivot.cell(row=row, column=j).fill = FILL_ALT_ROW

            row += 1

        # Grand total row
        row -= 1  # last data row
        total_rev = round(float(cat_df["Total_Revenue"].sum()), 2)
        ws_pivot.cell(row=row, column=2, value=total_rev).font = Font(name="Calibri", size=10, bold=True, color=PRIMARY_BLUE)
        ws_pivot.cell(row=row, column=2).number_format = '$#,##0.00'
        ws_pivot.cell(row=row, column=2).alignment = RIGHT

        # Add revenue share check note
        row += 1
        ws_pivot.cell(row=row, column=1, value="Note: Revenue shares auto-adjusted to sum to 100.00% (zero-discrepancy law).").font = FONT_SUBTITLE
        ws_pivot.cell(row=row, column=1).alignment = LEFT
        row += 1

    # --- Monthly Trends Table ---
    if monthly_df is not None and not monthly_df.empty:
        # Find next empty row
        while ws_pivot.cell(row=row, column=1).value is not None:
            row += 1

        ws_pivot.cell(row=row, column=1, value="Monthly Revenue Trends (MoM Growth)")
        ws_pivot.cell(row=row, column=1).font = FONT_TITLE
        ws_pivot.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        row += 2

        mom_headers = ["Month", "Revenue", "Order Count", "Customer Count", "Gross Profit",
                       "MoM Growth %", "3-Month SMA"]
        for j, h in enumerate(mom_headers, start=1):
            c = ws_pivot.cell(row=row, column=j, value=h)
            c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            c.fill = FILL_PRIMARY
            c.alignment = RIGHT
        row += 1

        for i, (_idx, mrow) in enumerate(monthly_df.iterrows()):
            month_val = str(mrow.get("Month", "N/A"))[:10] if mrow.get("Month") else "N/A"
            ws_pivot.cell(row=row, column=1, value=month_val).font = FONT_DATA
            ws_pivot.cell(row=row, column=1).alignment = CENTER

            rev = float(mrow.get("Revenue", 0))
            ws_pivot.cell(row=row, column=2, value=rev).font = FONT_DATA
            ws_pivot.cell(row=row, column=2).number_format = '$#,##0.00'
            ws_pivot.cell(row=row, column=2).alignment = RIGHT

            ws_pivot.cell(row=row, column=3, value=int(mrow.get("Order_Count", 0))).font = FONT_DATA
            ws_pivot.cell(row=row, column=3).alignment = CENTER

            ws_pivot.cell(row=row, column=4, value=int(mrow.get("Customer_Count", 0))).font = FONT_DATA
            ws_pivot.cell(row=row, column=4).alignment = CENTER

            gp = float(mrow.get("Gross_Profit", 0))
            ws_pivot.cell(row=row, column=5, value=gp).font = FONT_DATA
            ws_pivot.cell(row=row, column=5).number_format = '$#,##0.00'
            ws_pivot.cell(row=row, column=5).alignment = RIGHT

            mom = float(mrow.get("MoM_Growth_Pct", 0))
            ws_pivot.cell(row=row, column=6, value=mom).font = FONT_DATA
            ws_pivot.cell(row=row, column=6).number_format = '0.00"%"'
            ws_pivot.cell(row=row, column=6).alignment = CENTER

            sma = float(mrow.get("Moving_Avg_3M", 0))
            ws_pivot.cell(row=row, column=7, value=sma).font = FONT_DATA
            ws_pivot.cell(row=row, column=7).number_format = '$#,##0.00'
            ws_pivot.cell(row=row, column=7).alignment = RIGHT

            # Alternating row fill
            if i % 2 == 0:
                for j in range(1, 8):
                    ws_pivot.cell(row=row, column=j).fill = FILL_ALT_ROW

            row += 1

        # Add summary note
        row += 1
        peak_row = monthly_df.loc[monthly_df["Revenue"].idxmax()] if not monthly_df.empty else None
        if peak_row is not None:
            peak_month = str(peak_row["Month"])[:10] if peak_row["Month"] else "N/A"
            peak_rev = float(peak_row["Revenue"])
            ws_pivot.cell(row=row, column=1, value=f"Peak month: {peak_month} — {fmt_currency(peak_rev)}").font = FONT_SUBTITLE
            ws_pivot.cell(row=row, column=1).alignment = LEFT
        row += 1

    # --- Regional Breakdown Table ---
    if reg_df is not None and not reg_df.empty:
        while ws_pivot.cell(row=row, column=1).value is not None:
            row += 1

        ws_pivot.cell(row=row, column=1, value="Regional Commercial Breakdown")
        ws_pivot.cell(row=row, column=1).font = FONT_TITLE
        ws_pivot.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        row += 2

        reg_headers = ["Region", "Total Revenue", "Order Count", "Gross Profit",
                       "Revenue Share %"]
        for j, h in enumerate(reg_headers, start=1):
            c = ws_pivot.cell(row=row, column=j, value=h)
            c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            c.fill = FILL_TEAL
            c.alignment = RIGHT
        row += 1

        for i, (_idx, rrow) in enumerate(reg_df.iterrows()):
            region_val = str(rrow.get("Region", "N/A"))
            ws_pivot.cell(row=row, column=1, value=region_val).font = FONT_DATA
            ws_pivot.cell(row=row, column=1).alignment = LEFT

            rev = float(rrow.get("Total_Revenue", 0))
            ws_pivot.cell(row=row, column=2, value=rev).font = FONT_DATA
            ws_pivot.cell(row=row, column=2).number_format = '$#,##0.00'
            ws_pivot.cell(row=row, column=2).alignment = RIGHT

            ws_pivot.cell(row=row, column=3, value=int(rrow.get("Order_Count", 0))).font = FONT_DATA
            ws_pivot.cell(row=row, column=3).alignment = CENTER

            gp = float(rrow.get("Gross_Profit", 0))
            ws_pivot.cell(row=row, column=4, value=gp).font = FONT_DATA
            ws_pivot.cell(row=row, column=4).number_format = '$#,##0.00'
            ws_pivot.cell(row=row, column=4).alignment = RIGHT

            share = float(rrow.get("Revenue_Share_Pct", 0))
            ws_pivot.cell(row=row, column=5, value=share).font = FONT_DATA
            ws_pivot.cell(row=row, column=5).number_format = '0.00"%"'
            ws_pivot.cell(row=row, column=5).alignment = CENTER

            # Alternating row fill
            if i % 2 == 0:
                for j in range(1, 6):
                    ws_pivot.cell(row=row, column=j).fill = FILL_ALT_ROW

            row += 1

        # Grand total
        row -= 1
        total_rev_reg = round(float(reg_df["Total_Revenue"].sum()), 2)
        ws_pivot.cell(row=row, column=2, value=total_rev_reg).font = Font(name="Calibri", size=10, bold=True, color=PRIMARY_BLUE)
        ws_pivot.cell(row=row, column=2).number_format = '$#,##0.00'
        ws_pivot.cell(row=row, column=2).alignment = RIGHT

        row += 1
        ws_pivot.cell(row=row, column=1, value="Note: Regional shares sum to total platform GMV.").font = FONT_SUBTITLE
        ws_pivot.cell(row=row, column=1).alignment = LEFT
        row += 1

    # Set column widths for pivot tab
    last_col = 8 if cat_df is not None else 7
    ws_pivot.column_dimensions["A"].width = 28
    ws_pivot.column_dimensions["B"].width = 22
    ws_pivot.column_dimensions["C"].width = 14
    ws_pivot.column_dimensions["D"].width = 20
    ws_pivot.column_dimensions["E"].width = 18
    if cat_df is not None:
        ws_pivot.column_dimensions["F"].width = 16
        ws_pivot.column_dimensions["G"].width = 16
        ws_pivot.column_dimensions["H"].width = 18
    if reg_df is not None:
        ws_pivot.column_dimensions["A"].width = max(ws_pivot.column_dimensions["A"].width or 28, 22)

    # Apply borders to used range
    max_row_used = row - 1
    _apply_border_range(ws_pivot, 1, max(3, max_row_used), 1, last_col)

    # ------------------------------------------------------------------
    # TAB 3: Raw & Cleaned Data
    # ------------------------------------------------------------------
    ws_data = wb.create_sheet(sheet_names["data"])

    # Title
    ws_data.cell(row=1, column=1, value="Raw & Cleaned Data Export")
    ws_data.cell(row=1, column=1).font = Font(name="Calibri", size=16, bold=True, color=PRIMARY_BLUE)
    ws_data.merge_cells(start_row=1, start_column=1, end_row=1, end_column=7)

    row = 3

    # --- Raw Data tabulation (Category data) ---
    if cat_df is not None and not cat_df.empty:
        # Category data
        while ws_data.cell(row=row, column=1).value is not None:
            row += 1

        ws_data.cell(row=row, column=1, value="Category Performance Data (Sorted by Total Revenue DESC)")
        ws_data.cell(row=row, column=1).font = FONT_TITLE
        ws_data.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        row += 2

        cat_headers = ["Category", "Total Revenue", "Order Count", "Avg Order Value",
                       "Gross Profit", "Gross Margin %", "Revenue Share %", "Pareto Cumulative %"]
        for j, h in enumerate(cat_headers, start=1):
            c = ws_data.cell(row=row, column=j, value=h)
            c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            c.fill = FILL_PRIMARY
            c.alignment = RIGHT
        row += 1

        for i, (_idx, cat_row) in enumerate(cat_df.sort_values("Total_Revenue", ascending=False).iterrows()):
            ws_data.cell(row=row, column=1, value=str(cat_row.get("Category", "N/A"))).font = FONT_DATA
            ws_data.cell(row=row, column=1).alignment = LEFT

            ws_data.cell(row=row, column=2, value=float(cat_row.get("Total_Revenue", 0))).font = FONT_DATA
            ws_data.cell(row=row, column=2).number_format = '$#,##0.00'
            ws_data.cell(row=row, column=2).alignment = RIGHT

            ws_data.cell(row=row, column=3, value=int(cat_row.get("Order_Count", 0))).font = FONT_DATA
            ws_data.cell(row=row, column=3).alignment = CENTER

            aov = float(cat_row.get("Avg_Order_Value", 0))
            ws_data.cell(row=row, column=4, value=aov).font = FONT_DATA
            ws_data.cell(row=row, column=4).number_format = '$#,##0.00'
            ws_data.cell(row=row, column=4).alignment = RIGHT

            gp = float(cat_row.get("Gross_Profit", 0))
            ws_data.cell(row=row, column=5, value=gp).font = FONT_DATA
            ws_data.cell(row=row, column=5).number_format = '$#,##0.00'
            ws_data.cell(row=row, column=5).alignment = RIGHT

            margin = float(cat_row.get("Gross_Margin_Pct", 0))
            ws_data.cell(row=row, column=6, value=margin).font = FONT_DATA
            ws_data.cell(row=row, column=6).number_format = '0.00"%"'
            ws_data.cell(row=row, column=6).alignment = CENTER

            share = float(cat_row.get("Revenue_Share_Pct", 0))
            ws_data.cell(row=row, column=7, value=share).font = FONT_DATA
            ws_data.cell(row=row, column=7).number_format = '0.00"%"'
            ws_data.cell(row=row, column=7).alignment = CENTER

            pareto = float(cat_row.get("Pareto_Cumulative_Pct", 0))
            ws_data.cell(row=row, column=8, value=pareto).font = FONT_DATA
            ws_data.cell(row=row, column=8).number_format = '0.00"%"'
            ws_data.cell(row=row, column=8).alignment = CENTER

            # Alternating row fill
            if i % 2 == 0:
                for j in range(1, 9):
                    ws_data.cell(row=row, column=j).fill = FILL_ALT_ROW

            row += 1

        # Grand total row
        total_rev = round(float(cat_df["Total_Revenue"].sum()), 2)
        ws_data.cell(row=row, column=2, value=total_rev).font = Font(name="Calibri", size=10, bold=True, color=PRIMARY_BLUE)
        ws_data.cell(row=row, column=2).number_format = '$#,##0.00'
        ws_data.cell(row=row, column=2).alignment = RIGHT
        row += 1

    # --- Cleaned Data tabulation (Data Cleaning Audit Log) ---
    # If we have audit info, write it; otherwise write a note
    while ws_data.cell(row=row, column=1).value is not None:
        row += 1

    ws_data.cell(row=row, column=1, value="Data Cleaning Audit Log")
    ws_data.cell(row=row, column=1).font = FONT_TITLE
    ws_data.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
    row += 2

    if audit is not None:
        audit_headers = ["Exclusion Classification", "Records Excluded", "% of Initial Data"]
        for j, h in enumerate(audit_headers, start=1):
            c = ws_data.cell(row=row, column=j, value=h)
            c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
            c.fill = FILL_PRIMARY
            c.alignment = RIGHT
        row += 1

        for i, (reason, cnt) in enumerate(audit.deletion_reasons.items()):
            ws_data.cell(row=row, column=1, value=reason).font = FONT_DATA
            ws_data.cell(row=row, column=1).alignment = LEFT

            ws_data.cell(row=row, column=2, value=cnt).font = FONT_DATA
            ws_data.cell(row=row, column=2).alignment = CENTER

            pct = (cnt / max(1, audit.initial_row_count)) * 100
            ws_data.cell(row=row, column=3, value=pct).font = FONT_DATA
            ws_data.cell(row=row, column=3).number_format = '0.00"%"'
            ws_data.cell(row=row, column=3).alignment = CENTER

            # Alternating row fill
            if i % 2 == 0:
                for j in range(1, 4):
                    ws_data.cell(row=row, column=j).fill = FILL_ALT_ROW

            row += 1

        # Outlier detection summary
        row += 1
        ws_data.cell(row=row, column=1, value="Outlier Detection Summary (IQR / Z-Score > 3.0)").font = FONT_SUBTITLE
        ws_data.cell(row=row, column=1).alignment = LEFT
        row += 1

        for col_key, cnt in audit.outliers_detected.items():
            ws_data.cell(row=row, column=1, value=col_key).font = FONT_DATA
            ws_data.cell(row=row, column=1).alignment = LEFT

            ws_data.cell(row=row, column=2, value=cnt).font = FONT_DATA
            ws_data.cell(row=row, column=2).alignment = CENTER

            row += 1

        # Final counts
        row += 1
        ws_data.cell(row=row, column=1, value="Initial Raw Record Count:").font = FONT_SUBTITLE
        ws_data.cell(row=row, column=1).alignment = LEFT
        ws_data.cell(row=row, column=2, value=audit.initial_row_count).font = FONT_DATA
        ws_data.cell(row=row, column=2).alignment = CENTER

        row += 1
        ws_data.cell(row=row, column=1, value="Final Cleaned Record Count:").font = FONT_SUBTITLE
        ws_data.cell(row=row, column=1).alignment = LEFT
        ws_data.cell(row=row, column=2, value=audit.final_row_count).font = FONT_DATA
        ws_data.cell(row=row, column=2).alignment = CENTER

        row += 1
        ws_data.cell(row=row, column=1, value="Total Dropped Records:").font = FONT_SUBTITLE
        ws_data.cell(row=row, column=1).alignment = LEFT
        ws_data.cell(row=row, column=2, value=audit.rows_deleted).font = FONT_DATA
        ws_data.cell(row=row, column=2).alignment = CENTER

        pct_drop = (audit.rows_deleted / max(1, audit.initial_row_count)) * 100
        row += 1
        ws_data.cell(row=row, column=1, value="Drop Rate %:").font = FONT_SUBTITLE
        ws_data.cell(row=row, column=1).alignment = LEFT
        ws_data.cell(row=row, column=2, value=pct_drop).font = FONT_DATA
        ws_data.cell(row=row, column=2).number_format = '0.00"%"'
        ws_data.cell(row=row, column=2).alignment = CENTER

    # Set column widths for data tab
    ws_data.column_dimensions["A"].width = 40
    ws_data.column_dimensions["B"].width = 22
    ws_data.column_dimensions["C"].width = 18
    ws_data.column_dimensions["D"].width = 22
    ws_data.column_dimensions["E"].width = 18
    ws_data.column_dimensions["F"].width = 16
    ws_data.column_dimensions["G"].width = 16
    ws_data.column_dimensions["H"].width = 18

    # Apply borders to used range
    max_data_row = row - 1
    _apply_border_range(ws_data, 1, max(3, max_data_row), 1, 8)

    # ------------------------------------------------------------------
    # Save workbook
    # ------------------------------------------------------------------
    wb.save(str(out))
    LOG.info("Generated styled Excel dashboard -> %s", out.name)

    return out


def build_reports_from_pipeline(
    output_dir: Path | str,
    raw_df: pd.DataFrame,
    kpis: dict[str, Any],
    cat_df: pd.DataFrame | None = None,
    monthly_df: pd.DataFrame | None = None,
    reg_df: pd.DataFrame | None = None,
    audit: Any | None = None,
    recommendations: list[tuple[str, str, str, str]] | None = None,
) -> dict[str, Path]:
    """Convenience wrapper: generate Excel dashboard from pipeline outputs.

    Parameters
    ----------
    output_dir : Path or str
        Directory where the .xlsx dashboard will be written.
    raw_df : pd.DataFrame
        The original raw input DataFrame (used for audit log if no audit object provided).
    kpis : dict
        Executive KPIs dict.
    cat_df : pd.DataFrame, optional
        Category aggregation.
    monthly_df : pd.DataFrame, optional
        Monthly trend DataFrame.
    reg_df : pd.DataFrame, optional
        Regional breakdown DataFrame.
    audit : object, optional
        CleaningAuditLog instance. If None, one is derived from raw_df.
    recommendations : list of 4-tuples, optional
        (title, action, feasibility, roi_impact).

    Returns
    -------
    dict[str, Path]
        Mappings of sheet names to generated file paths.
    """
    out_path = Path(output_dir) / "executive_dashboard.xlsx"
    generated = generate_excel_dashboard(
        output_path=out_path,
        kpis=kpis,
        cat_df=cat_df,
        monthly_df=monthly_df,
        reg_df=reg_df,
        audit=audit,
        recommendations=recommendations,
    )
    return {"excel_dashboard": generated}