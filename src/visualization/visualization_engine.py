"""Visualization Engine - Publication-grade charts with corporate styling.

This module provides:
1. Seaborn-based high-DPI visualization engine (300 DPI PNG export)
2. Dedicated corporate visual themes (dark/light palette)
3. Explicit data labels on bar charts, percentage distribution annotations
4. Dynamic Plotly HTML output generation for interactive reporting

Designed to replace standard Matplotlib plotting in datapilot_engine.py
and analytics_visualizer.py with a unified, production-grade styling module.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")  # Thread-safe headless backend

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots
from PIL import Image

LOG = logging.getLogger("datapilot.visualization_engine")

# Try to import graphviz for ERD generation
try:
    import graphviz
    GRAPHVIZ_AVAILABLE = True
except ImportError:
    GRAPHVIZ_AVAILABLE = False
    LOG.warning("graphviz not available - ERD generation will use matplotlib fallback")

# =============================================================================
# Corporate Color Palette (matching datapilot_engine.py)
# =============================================================================
SLATE_BLUE = "#1E3A8A"  # Primary brand color
DEEP_TEAL = "#0D5C75"   # Secondary accent
CHARCOAL = "#1F2937"    # Text/dark elements
MUTED_SLATE = "#4A5568" # Muted text
CORAL_ACCENT = "#E53E3E"  # Warning/highlight
MINT_ACCENT = "#10B981"   # Positive/growth
AMBER_ACCENT = "#D97706"  # Caution

LIGHT_BG = "#F8FAFC"    # Light theme background
GRID_COLOR = "#E2E8F0"  # Grid lines
BORDER_COLOR = "#CBD5E1"

# DPI Settings
DPI = 300
MIN_DPI_ON_DISK = 299
MAX_POINT_VISUAL_ROWS = 25_000

# =============================================================================
# Seaborn Style Configuration
# =============================================================================
def get_sns_style_config(dark_mode: bool = False) -> dict[str, Any]:
    """Return Seaborn style configuration for corporate visualization.

    Parameters
    ----------
    dark_mode : bool, optional
        Use dark background theme. Default is light theme.

    Returns
    -------
    dict
        Seaborn style configuration dictionary.
    """
    if dark_mode:
        return {
            "axes.facecolor": "#0F172A",
            "figure.facecolor": "#0F172A",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": CHARCOAL,
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "text.color": "#F1F5F9",
            "grid.color": "#334155",
            "grid.linestyle": "-",
        }
    else:
        return {
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": CHARCOAL,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "text.color": CHARCOAL,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "-",
        }


# =============================================================================
# Formatting Utilities
# =============================================================================
def fmt_currency(val: float | int | None, prefix: str = "") -> str:
    """Format source-currency units: 1250000.5 -> '1,250,000.50'."""
    if val is None or (isinstance(val, float) and (val != val)):
        return f"{prefix}0.00"
    v = float(val)
    sign = "-" if v < 0 else ""
    return f"{sign}{prefix}{abs(v):,.2f}"


def fmt_compact(val: float | int | None, prefix: str = "") -> str:
    """Format compact source-currency units: 1250000.5 -> '1.25M'."""
    if val is None or (isinstance(val, float) and (val != val)):
        return f"{prefix}0"
    v = abs(float(val))
    for threshold, suffix, decimals in [(1e9, "B", 2), (1e6, "M", 2), (1e3, "K", 1)]:
        if v >= threshold:
            return f"{prefix}{v / threshold:.{decimals}f}{suffix}"
    return f"{prefix}{v:,.0f}"


def fmt_pct(val: float | int | None, with_sign: bool = False) -> str:
    """Format percentage: 12.345 -> '+12.3%' or '12.3%'."""
    if val is None or (isinstance(val, float) and (val != val)):
        return "0.0%"
    v = float(val)
    sign = "+" if (with_sign and v > 0) else ""
    return f"{sign}{v:.1f}%"


# =============================================================================
# DPI Verification
# =============================================================================
def _verify_png_dpi(path: Path, min_dpi: int = MIN_DPI_ON_DISK) -> None:
    """Verify PNG file has correct DPI metadata."""
    with Image.open(path) as img:
        width, height = img.size
        dpi = img.info.get("dpi", (0, 0))[0]

    if width < 1200 or height < 600:
        raise ValueError(f"{path.name}: unexpectedly small image {width}x{height}px")
    if dpi < min_dpi:
        raise ValueError(f"{path.name}: DPI metadata is {dpi}, expected >= {min_dpi}")


# =============================================================================
# Chart Generation Class
# =============================================================================
class SeabornVisualizer:
    """Corporate-grade visualization engine with seaborn styling.

    Parameters
    ----------
    output_dir : Path | str
        Directory for output files.
    dpi : int, optional
        Output DPI. Default is 300.
    dark_mode : bool, optional
        Use dark theme. Default is False (light theme).
    """

    def __init__(self, output_dir: Path | str, dpi: int = DPI, dark_mode: bool = False):
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.dark_mode = dark_mode
        self._fig_count = 0  # Track figures for cleanup

    def _save_fig(self, fig: plt.Figure, filename: str) -> Path:
        """Atomically save figure at high DPI and verify."""
        target = self.output_dir / filename
        tmp = target.with_name(target.name + ".tmp")

        try:
            fig.savefig(tmp, format="png", dpi=self.dpi, bbox_inches="tight",
                       pad_inches=0.25, facecolor="white", edgecolor="none")
            os.replace(tmp, target)
            _verify_png_dpi(target)
        finally:
            plt.close(fig)
            if tmp.exists():
                tmp.unlink(missing_ok=True)

        LOG.info("Generated high-res visual: %s", target.name)
        return target

    def plot_top_categories(
        self,
        df: pd.DataFrame,
        cat_col: str = "Category",
        rev_col: str = "Total_Revenue",
        share_col: str = "Revenue_Share_Pct",
        top_n: int = 10,
        title: str = "Top Product Categories by Revenue",
        currency_symbol: str = "$",
    ) -> Path:
        """Generate horizontal bar chart of top categories.

        Features:
        - Percentage distribution annotations
        - Clean gridlines (despine)
        - Headroom padding for labels
        """
        # Handle empty or missing data gracefully
        if df.empty or rev_col not in df.columns:
            fig, ax = plt.subplots(figsize=(10.5, 4.5))
            ax.text(0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes,
                   fontsize=14, color=CHARCOAL)
            ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)
            sns.set_theme(style="whitegrid", context="notebook")
            return self._save_fig(fig, "category_revenue.png")

        data = df.sort_values(rev_col, ascending=False).head(top_n).iloc[::-1]

        # Handle case where sorted data is empty
        if data.empty:
            fig, ax = plt.subplots(figsize=(10.5, 4.5))
            ax.text(0.5, 0.5, "No data available", ha="center", va="center", transform=ax.transAxes,
                   fontsize=14, color=CHARCOAL)
            ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)
            sns.set_theme(style="whitegrid", context="notebook")
            return self._save_fig(fig, "category_revenue.png")

        fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.42 * len(data) + 1.8)))

        # Apply seaborn styling
        sns.set_theme(style="whitegrid", context="notebook")

        bars = ax.barh(data[cat_col], data[rev_col], color=SLATE_BLUE, height=0.68)

        total = float(data[rev_col].sum())
        vmax = float(data[rev_col].max()) if len(data) > 0 else 1.0

        ax.set_xlim(0, vmax * 1.30)

        # Axis formatting
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: fmt_compact(x, currency_symbol)))
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
        ax.grid(axis="x", alpha=0.3, color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)

        # Despine for cleaner look
        sns.despine(ax=ax, left=True, bottom=True)

        # Title
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)

        # Key takeaway
        if len(data) > 0:
            top_row = data.iloc[-1]
            top_name = str(top_row[cat_col])
            top_share = float(top_row.get(share_col, top_row[rev_col] / total * 100 if total > 0 else 0))
            ax.text(0, 1.02, f"Key Takeaway: {top_name} leads revenue with {top_share:.1f}% share.",
                   transform=ax.transAxes, fontsize=9.5, color=MUTED_SLATE, va="bottom")

        # Data labels on bars
        for bar, (_, row) in zip(bars, data.iterrows()):
            val = row[rev_col]
            share = float(row.get(share_col, val / total * 100 if total > 0 else 0))
            label = f" {fmt_compact(val, currency_symbol)} ({share:.1f}%)"
            ax.text(val + vmax * 0.012, bar.get_y() + bar.get_height() / 2.0,
                   label, va="center", ha="left", fontsize=9.0, fontweight="bold", color=CHARCOAL)

        return self._save_fig(fig, "category_revenue.png")

    def plot_monthly_trend(
        self,
        df: pd.DataFrame,
        date_col: str = "Month",
        rev_col: str = "Revenue",
        currency_symbol: str = "$",
        title: str = "Monthly Revenue Trend",
    ) -> Path:
        """Generate line chart of monthly revenue with peak annotation."""
        data = df.sort_values(date_col).reset_index(drop=True)
        x = list(range(len(data)))
        y = data[rev_col].to_numpy()

        fig, ax = plt.subplots(figsize=(11.0, 5.2))

        # Apply seaborn styling
        sns.set_theme(style="whitegrid", context="notebook")

        # Main line
        ax.plot(x, y, color=DEEP_TEAL, linewidth=2.5, marker="o", markersize=5.0, zorder=3)
        ax.fill_between(x, y, color=DEEP_TEAL, alpha=0.08, zorder=2)

        # Peak annotation
        if len(y) > 0:
            peak_idx = int(np.argmax(y))
            peak_val = y[peak_idx]
            peak_label = str(data.iloc[peak_idx][date_col])

            ax.scatter([peak_idx], [peak_val], color=CORAL_ACCENT, s=80, zorder=4)
            ax.annotate(
                f"Peak: {fmt_compact(peak_val, currency_symbol)}\n({peak_label})",
                xy=(peak_idx, peak_val),
                xytext=(peak_idx, peak_val * 1.12),
                arrowprops=dict(arrowstyle="->", color=CORAL_ACCENT, lw=1.5),
                fontsize=9.0, fontweight="bold", color=CHARCOAL, ha="center"
            )

        # Axis limits
        ax.set_ylim(0, float(y.max() * 1.25) if len(y) else 100)

        # X-axis labels
        step = max(1, math.ceil(len(data) / 12))
        ax.set_xticks(x[::step])
        ax.set_xticklabels(data[date_col].astype(str).tolist()[::step],
                          rotation=45, ha="right", fontsize=9, color=CHARCOAL)

        # Y-axis formatting
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda val, p: fmt_compact(val, currency_symbol)))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=6))

        ax.grid(axis="y", alpha=0.3, color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)

        # Title & subtitle
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)
        ax.text(0, 1.02, "Historical operational trajectory highlighting expansion inflection points.",
               transform=ax.transAxes, fontsize=9.5, color=MUTED_SLATE, va="bottom")

        return self._save_fig(fig, "sales_trend.png")

    def plot_regional_distribution(
        self,
        df: pd.DataFrame,
        region_col: str = "Region",
        rev_col: str = "Total_Revenue",
        share_col: str = "Revenue_Share_Pct",
        top_n: int = 10,
        title: str = "Regional Revenue Distribution",
        currency_symbol: str = "$",
    ) -> Path:
        """Generate horizontal bar chart of regional revenue."""
        data = df.sort_values(rev_col, ascending=False).head(top_n).iloc[::-1]

        fig, ax = plt.subplots(figsize=(10.0, max(4.2, 0.40 * len(data) + 1.8)))

        # Apply seaborn styling
        sns.set_theme(style="whitegrid", context="notebook")

        bars = ax.barh(data[region_col], data[rev_col], color=DEEP_TEAL, height=0.65)

        total = float(data[rev_col].sum())
        vmax = float(data[rev_col].max())
        ax.set_xlim(0, vmax * 1.30)

        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: fmt_compact(x, currency_symbol)))
        ax.grid(axis="x", alpha=0.3, color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)

        sns.despine(ax=ax, left=True, bottom=True)

        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)

        if len(data) > 0:
            top_region = str(data.iloc[-1][region_col])
            ax.text(0, 1.02, f"Geographic concentration: {top_region} anchors regional demand.",
                   transform=ax.transAxes, fontsize=9.5, color=MUTED_SLATE, va="bottom")

        # Data labels
        for bar, (_, row) in zip(bars, data.iterrows()):
            val = row[rev_col]
            share = float(row.get(share_col, val / total * 100 if total > 0 else 0))
            label = f" {fmt_compact(val, currency_symbol)} ({share:.1f}%)"
            ax.text(val + vmax * 0.012, bar.get_y() + bar.get_height() / 2.0,
                   label, va="center", ha="left", fontsize=9.0, fontweight="bold", color=CHARCOAL)

        return self._save_fig(fig, "regional_distribution.png")

    def plot_kpi_scorecards(
        self,
        kpis: Mapping[str, Any],
        title: str = "Executive KPIs",
    ) -> Path:
        """Generate KPI scorecard grid visual."""
        fig, axes = plt.subplots(1, 4, figsize=(14.0, 2.8), facecolor=LIGHT_BG)
        fig.subplots_adjust(wspace=0.25)

        cards = [
            ("TOTAL REVENUE", fmt_currency(kpis.get("total_revenue", 0)),
             f"Margin: {kpis.get('overall_margin_pct', 0):.1f}%", SLATE_BLUE),
            ("TOTAL ORDERS", f"{kpis.get('total_orders', 0):,}",
             f"{kpis.get('total_items', 0):,} items sold", DEEP_TEAL),
            ("AVERAGE ORDER VALUE", fmt_currency(kpis.get("average_order_value", 0)),
             "Per purchase checkout", CHARCOAL),
            ("CUSTOMER LTV", fmt_currency(kpis.get("customer_ltv", 0)),
             f"Repeat Rate: {kpis.get('repeat_customer_rate', 0):.1f}%", MINT_ACCENT),
        ]

        for ax, (title_text, main_val, sub_val, accent) in zip(axes, cards):
            ax.set_facecolor("white")
            for spine in ax.spines.values():
                spine.set_color(BORDER_COLOR)
                spine.set_linewidth(1.0)
            ax.set_xticks([])
            ax.set_yticks([])

            ax.text(0.5, 0.78, title_text, ha="center", va="center",
                   fontsize=8.5, fontweight="bold", color=MUTED_SLATE)
            ax.text(0.5, 0.46, main_val, ha="center", va="center",
                   fontsize=18, fontweight="bold", color=accent)
            ax.text(0.5, 0.18, sub_val, ha="center", va="center",
                   fontsize=8.0, color=MUTED_SLATE)

        return self._save_fig(fig, "kpi_scorecards.png")


# =============================================================================
# Plotly Interactive HTML Generator
# =============================================================================
class PlotlyHTMLGenerator:
    """Generate interactive Plotly HTML dashboards.

    Parameters
    ----------
    output_dir : Path | str
        Directory for output files.
    """

    def __init__(self, output_dir: Path | str):
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_dashboard(
        self,
        kpis: Mapping[str, Any],
        cat_df: pd.DataFrame,
        monthly_df: pd.DataFrame,
        reg_df: pd.DataFrame,
        corr_df: pd.DataFrame | None = None,
        title: str = "Executive Commercial Analytics Dashboard",
    ) -> Path:
        """Generate complete interactive HTML dashboard.

        Creates a single-file Plotly HTML with:
        - KPI header with GMV and status
        - Monthly revenue trend with 3M moving average
        - Category performance with Pareto curve
        - Regional breakdown (donut chart)
        - Correlation matrix heatmap
        """
        # 1. Monthly Revenue Trend
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=monthly_df["Month"],
            y=monthly_df["Revenue"],
            name="Monthly Revenue ($)",
            marker=dict(color=SLATE_BLUE, opacity=0.75),
            hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<extra></extra>"
        ))
        fig_trend.add_trace(go.Scatter(
            x=monthly_df["Month"],
            y=monthly_df.get("Moving_Avg_3M", monthly_df["Revenue"]),
            name="3-Month Moving Average",
            mode="lines+markers",
            line=dict(color=DEEP_TEAL, width=3),
            hovertemplate="<b>%{x}</b><br>3M SMA: $%{y:,.2f}<extra></extra>"
        ))
        fig_trend.update_layout(
            title="Commercial Revenue Velocity & 3-Month Moving Average Trajectory",
            xaxis_title="Month",
            yaxis_title="Revenue ($)",
            template="plotly_white",
            hovermode="x unified",
            margin=dict(l=40, r=40, t=50, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=500
        )

        # 2. Category Performance
        fig_cat = make_subplots(specs=[[{"secondary_y": True}]])
        fig_cat.add_trace(go.Bar(
            x=cat_df["Category"],
            y=cat_df["Total_Revenue"],
            name="Category Revenue ($)",
            marker=dict(color=DEEP_TEAL),
            hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.2f}<br>Share: %{customdata[0]:.1f}%<extra></extra>",
            customdata=cat_df[["Revenue_Share_Pct"]].values
        ), secondary_y=False)

        if "Pareto_Cumulative_Pct" in cat_df.columns:
            fig_cat.add_trace(go.Scatter(
                x=cat_df["Category"],
                y=cat_df["Pareto_Cumulative_Pct"],
                name="Pareto Cumulative %",
                mode="lines+markers",
                line=dict(color=CORAL_ACCENT, width=2.5, dash="dot"),
                hovertemplate="<b>%{x}</b><br>Cumulative Share: %{y:.1f}%<extra></extra>"
            ), secondary_y=True)

        fig_cat.update_layout(
            title="Category Revenue Distribution & Pareto Concentration (80/20 Rule)",
            template="plotly_white",
            margin=dict(l=40, r=40, t=50, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=500
        )
        fig_cat.update_yaxes(title_text="Revenue ($)", secondary_y=False)
        fig_cat.update_yaxes(title_text="Cumulative Share (%)", range=[0, 105], secondary_y=True)

        # 3. Regional Distribution (Donut)
        fig_reg = go.Figure(data=[go.Pie(
            labels=reg_df["Region"],
            values=reg_df["Total_Revenue"],
            hole=0.45,
            marker=dict(colors=["#1E3A8A", "#0D5C75", "#10B981", "#D97706", "#E53E3E"]),
            hovertemplate="<b>%{label}</b><br>Revenue: $%{value:,.2f}<br>Share: %{percent}<extra></extra>"
        )])
        fig_reg.update_layout(
            title="Geographic Revenue Share by Region",
            template="plotly_white",
            margin=dict(l=30, r=30, t=50, b=30),
            height=500
        )

        # 4. Correlation Heatmap
        if corr_df is not None and not corr_df.empty:
            fig_corr = go.Figure(data=go.Heatmap(
                z=corr_df.values,
                x=corr_df.columns,
                y=corr_df.index,
                colorscale="Tealrose",
                zmin=-1, zmax=1,
                text=np.round(corr_df.values, 2),
                texttemplate="%{text}",
                hovertemplate="<b>%{x} vs %{y}</b><br>Correlation: %{z:.3f}<extra></extra>"
            ))
            fig_corr.update_layout(
                title="Financial Variable Pearson Correlation Matrix",
                template="plotly_white",
                margin=dict(l=50, r=50, t=50, b=50),
                height=500
            )
        else:
            # Create placeholder correlation figure
            fig_corr = go.Figure()
            fig_corr.add_annotation(
                text="Correlation data not available",
                xref="paper", yref="paper",
                x=0.5, y=0.5,
                showarrow=False,
                font=dict(size=16)
            )
            fig_corr.update_layout(height=400)

        # Assemble HTML
        total_rev = kpis.get("total_revenue", 0)
        total_orders = kpis.get("total_orders", 0)
        aov = kpis.get("average_order_value", 0)
        margin = kpis.get("overall_margin_pct", 0)
        min_date = kpis.get("min_date", "N/A")
        max_date = kpis.get("max_date", "N/A")
        top_cat = kpis.get("top_category", "N/A")
        top_cat_rev = kpis.get("top_category_revenue", 0)
        top_cat_share = kpis.get("top_category_share", 0)

        trend_html = fig_trend.to_html(full_html=False, include_plotlyjs=False)
        cat_html = fig_cat.to_html(full_html=False, include_plotlyjs=False)
        reg_html = fig_reg.to_html(full_html=False, include_plotlyjs=False)
        corr_html = fig_corr.to_html(full_html=False, include_plotlyjs=False)

        dashboard_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-primary: #F8FAFC;
            --card-bg: #FFFFFF;
            --text-primary: #1E293B;
            --text-muted: #64748B;
            --accent-blue: {SLATE_BLUE};
            --accent-teal: {DEEP_TEAL};
            --border: #E2E8F0;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Inter', sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            padding: 24px;
        }}
        header {{
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 28px 36px;
            border-radius: 12px;
            margin-bottom: 24px;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
        }}
        .brand-badge {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.15);
            padding: 4px 10px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1px;
            text-transform: uppercase;
            margin-bottom: 8px;
        }}
        h1 {{ font-size: 26px; font-weight: 800; margin-bottom: 6px; }}
        .header-meta {{ font-size: 13px; color: #94A3B8; }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .kpi-card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.02);
        }}
        .kpi-label {{ font-size: 11px; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px; }}
        .kpi-value {{ font-size: 22px; font-weight: 800; color: var(--accent-blue); margin-bottom: 4px; }}
        .kpi-subtext {{ font-size: 12px; color: var(--text-muted); font-weight: 500; }}
        .charts-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }}
        .chart-card {{
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 16px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.02);
        }}
        @media (max-width: 900px) {{
            .charts-grid {{ grid-template-columns: 1fr; }}
        }}
    </style>
</head>
<body>
    <header>
        <span class="brand-badge">DataPilot AI Executive Analytics</span>
        <h1>{title}</h1>
        <div class="header-meta">Period: {min_date} to {max_date} | Status: Production Verified</div>
    </header>

    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Total Revenue</div>
            <div class="kpi-value">{fmt_currency(total_rev)}</div>
            <div class="kpi-subtext">Gross Margin: {margin:.1f}% (${total_rev * margin / 100:,.2f})</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Total Orders</div>
            <div class="kpi-value">{total_orders:,}</div>
            <div class="kpi-subtext">AOV: {fmt_currency(aov)}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Top Category</div>
            <div class="kpi-value">{top_cat}</div>
            <div class="kpi-subtext">{top_cat_share:.1f}% share | ${top_cat_rev:,.2f}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Customer LTV</div>
            <div class="kpi-value">{fmt_currency(kpis.get('customer_ltv', 0))}</div>
            <div class="kpi-subtext">Repeat: {kpis.get('repeat_customer_rate', 0):.1f}%</div>
        </div>
    </div>

    <div class="charts-grid">
        <div class="chart-card">
            {trend_html}
        </div>
        <div class="chart-card">
            {reg_html}
        </div>
    </div>

    <div class="charts-grid">
        <div class="chart-card">
            {cat_html}
        </div>
        <div class="chart-card">
            {corr_html}
        </div>
    </div>
</body>
</html>"""

        target = self.output_dir / "interactive_dashboard.html"
        target.write_text(dashboard_html, encoding="utf-8")
        LOG.info("Generated interactive Plotly dashboard -> %s", target.name)
        return target

    # =============================================================================
    # ERD (Entity-Relationship Diagram) Generation
    # =============================================================================
    def generate_erd_diagram(
        self,
        schema: dict[str, list[str]],
        relationships: list[tuple[str, str, str, str]],
        output_name: str = "erd_diagram.png",
        title: str = "Entity-Relationship Diagram",
    ) -> Path | None:
        """Generate an ERD diagram for the data schema.

        Args:
            schema: Dict mapping table_name -> list of column names
            relationships: List of (from_table, from_col, to_table, to_col) tuples
            output_name: Output filename
            title: Diagram title

        Returns:
            Path to generated diagram or None if failed
        """
        if GRAPHVIZ_AVAILABLE:
            return self._generate_erd_graphviz(schema, relationships, output_name, title)
        else:
            return self._generate_erd_matplotlib(schema, relationships, output_name, title)

    def _generate_erd_graphviz(
        self,
        schema: dict[str, list[str]],
        relationships: list[tuple[str, str, str, str]],
        output_name: str,
        title: str,
    ) -> Path:
        """Generate ERD using Graphviz (preferred method)."""
        dot = graphviz.Digraph(comment=title, format="png")
        dot.attr(
            rankdir="LR",
            fontsize="12",
            fontname="Inter",
            bgcolor="white",
            dpi=str(self.dpi),
            pad="0.5",
            nodesep="0.5",
            ranksep="1.0",
        )
        dot.attr("node", fontname="Inter", fontsize="10", shape="record", style="filled")
        dot.attr("edge", fontname="Inter", fontsize="9", color=BORDER_COLOR)

        # Add nodes (tables)
        for table, columns in schema.items():
            # Primary key assumption: first column or 'id' in name
            pk_cols = [c for c in columns if "id" in c.lower() or c == columns[0]]
            other_cols = [c for c in columns if c not in pk_cols]

            # Build label
            pk_label = "|".join([f"<b>{c}</b>" for c in pk_cols[:3]])
            other_label = "\\l".join([c for c in other_cols[:8]]) + "\\l" if other_cols else ""

            label = f"{{{table}|{pk_label}|{other_label}}}"

            dot.node(
                table,
                label=label,
                fillcolor=LIGHT_BG,
                color=SLATE_BLUE,
                fontcolor=CHARCOAL,
            )

        # Add relationships
        for from_table, from_col, to_table, to_col in relationships:
            if from_table in schema and to_table in schema:
                dot.edge(
                    f"{from_table}:{from_col}",
                    f"{to_table}:{to_col}",
                    label=f"  {from_col} → {to_col}",
                    color=DEEP_TEAL,
                    arrowhead="crow",
                    arrowtail="none",
                    dir="both",
                )

        # Render
        output_path = self.output_dir / output_name
        dot.render(str(output_path.with_suffix("")), cleanup=True)
        LOG.info("Generated ERD diagram (Graphviz) -> %s", output_name)
        return output_path

    def _generate_erd_matplotlib(
        self,
        schema: dict[str, list[str]],
        relationships: list[tuple[str, str, str, str]],
        output_name: str,
        title: str,
    ) -> Path:
        """Generate ERD using Matplotlib (fallback when Graphviz unavailable)."""
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")
        ax.set_title(title, fontsize=16, fontweight="bold", color=CHARCOAL, pad=20)

        # Simple layout: arrange tables in a grid
        table_names = list(schema.keys())
        n_tables = len(table_names)
        cols = min(4, n_tables)
        rows = (n_tables + cols - 1) // cols

        cell_width = 85 / max(cols, 1)
        cell_height = 80 / max(rows, 1)

        table_positions = {}

        for idx, table in enumerate(table_names):
            row = idx // cols
            col = idx % cols

            x = 5 + col * cell_width + cell_width / 2
            y = 90 - row * cell_height - cell_height / 2

            table_positions[table] = (x, y)

            # Draw table box
            columns = schema[table]
            pk_cols = [c for c in columns if "id" in c.lower() or c == columns[0]]
            other_cols = [c for c in columns if c not in pk_cols][:6]

            # Header
            header_rect = plt.Rectangle(
                (x - cell_width / 2 + 2, y + cell_height / 2 - 3),
                cell_width - 4, 4,
                facecolor=SLATE_BLUE, edgecolor=SLATE_BLUE
            )
            ax.add_patch(header_rect)
            ax.text(x, y + cell_height / 2 - 1, table, ha="center", va="center",
                   fontsize=9, fontweight="bold", color="white")

            # PK section
            if pk_cols:
                pk_text = ", ".join(pk_cols[:3])
                ax.text(x, y + cell_height / 2 - 6, f"PK: {pk_text}", ha="center", va="center",
                       fontsize=7, color=DEEP_TEAL, fontweight="bold")

            # Other columns
            if other_cols:
                cols_text = "\n".join(other_cols)
                ax.text(x, y - cell_height / 4, cols_text, ha="center", va="center",
                       fontsize=6, color=CHARCOAL)

            # Box outline
            box_rect = plt.Rectangle(
                (x - cell_width / 2 + 2, y - cell_height / 2 + 2),
                cell_width - 4, cell_height - 4,
                facecolor=LIGHT_BG, edgecolor=BORDER_COLOR, linewidth=1
            )
            ax.add_patch(box_rect)

        # Draw relationships
        for from_table, from_col, to_table, to_col in relationships:
            if from_table in table_positions and to_table in table_positions:
                x1, y1 = table_positions[from_table]
                x2, y2 = table_positions[to_table]

                # Draw arrow
                ax.annotate("",
                    xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=DEEP_TEAL,
                        lw=1.5,
                        shrinkA=8,
                        shrinkB=8,
                    )
                )

                # Label midpoint
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                ax.text(mx, my, f"{from_col}→{to_col}", ha="center", va="center",
                       fontsize=6, color=DEEP_TEAL, fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8))

        target = self.output_dir / output_name
        fig.savefig(target, dpi=self.dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
        plt.close(fig)
        LOG.info("Generated ERD diagram (Matplotlib) -> %s", output_name)
        return target

    # =============================================================================
    # Data Lineage Diagram Generation
    # =============================================================================
    def generate_data_lineage_diagram(
        self,
        stages: list[dict[str, Any]],
        output_name: str = "data_lineage.png",
        title: str = "Data Lineage & Transformation Pipeline",
    ) -> Path:
        """Generate a data lineage diagram showing the flow from source to analytics.

        Args:
            stages: List of stage dicts with keys: name, description, inputs, outputs, transformations
            output_name: Output filename
            title: Diagram title

        Returns:
            Path to generated diagram
        """
        fig, ax = plt.subplots(figsize=(18, 10))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")
        ax.set_title(title, fontsize=16, fontweight="bold", color=CHARCOAL, pad=20)

        n_stages = len(stages)
        stage_width = 85 / max(n_stages, 1)
        center_y = 50

        stage_centers = []

        for idx, stage in enumerate(stages):
            x = 7 + idx * stage_width + stage_width / 2
            stage_centers.append((x, center_y))

            # Stage box
            box_height = 18
            box = plt.Rectangle(
                (x - stage_width / 2 + 3, center_y - box_height / 2),
                stage_width - 6, box_height,
                facecolor=LIGHT_BG, edgecolor=SLATE_BLUE, linewidth=2,
                boxstyle="round,pad=0.5"
            )
            ax.add_patch(box)

            # Stage name
            ax.text(x, center_y + 4, stage.get("name", f"Stage {idx+1}"),
                   ha="center", va="center", fontsize=11, fontweight="bold", color=SLATE_BLUE)

            # Description
            desc = stage.get("description", "")
            if desc:
                ax.text(x, center_y, desc, ha="center", va="center",
                       fontsize=8, color=CHARCOAL, wrap=True)

            # Transformations
            transforms = stage.get("transformations", [])
            if transforms:
                trans_text = " • ".join(transforms[:3])
                ax.text(x, center_y - 4, trans_text, ha="center", va="center",
                       fontsize=7, color=MUTED_SLATE, style="italic")

            # Arrow to next stage
            if idx < n_stages - 1:
                next_x = stage_centers[idx + 1][0]
                ax.annotate("",
                    xy=(next_x - stage_width / 2 + 3, center_y),
                    xytext=(x + stage_width / 2 - 3, center_y),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=DEEP_TEAL,
                        lw=2.5,
                        shrinkA=0,
                        shrinkB=0,
                    )
                )

                # Arrow label
                mid_x = (x + next_x) / 2
                ax.text(mid_x, center_y + 12, "ETL / Transform",
                       ha="center", va="center", fontsize=7, color=DEEP_TEAL,
                       fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9))

        # Add source and sink labels
        if stage_centers:
            first_x = stage_centers[0][0]
            last_x = stage_centers[-1][0]

            # Source
            ax.text(first_x, center_y - 18, "📥 SOURCE DATA", ha="center", va="center",
                   fontsize=9, fontweight="bold", color=MINT_ACCENT,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="#ECFDF5", edgecolor=MINT_ACCENT))

            # Sink
            ax.text(last_x, center_y - 18, "📊 ANALYTICS OUTPUT", ha="center", va="center",
                   fontsize=9, fontweight="bold", color=SLATE_BLUE,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor=SLATE_BLUE))

        target = self.output_dir / output_name
        fig.savefig(target, dpi=self.dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
        plt.close(fig)
        LOG.info("Generated Data Lineage diagram -> %s", output_name)
        return target

    # =============================================================================
    # Cohort Retention Heatmap
    # =============================================================================
    def plot_cohort_retention_heatmap(
        self,
        cohort_matrix: pd.DataFrame,
        output_name: str = "cohort_retention_heatmap.png",
        title: str = "Customer Cohort Retention Heatmap",
    ) -> Path:
        """Generate a cohort retention heatmap visualization.

        Args:
            cohort_matrix: DataFrame with cohort periods as index and retention periods as columns
            output_name: Output filename
            title: Chart title

        Returns:
            Path to generated chart
        """
        fig, ax = plt.subplots(figsize=(14, 8))

        # Prepare data - convert period strings to readable format
        data = cohort_matrix.copy()
        if "cohort_period" in data.columns:
            data = data.set_index("cohort_period")

        # Keep only retention columns
        ret_cols = [c for c in data.columns if "Period_" in str(c) and "Revenue" not in str(c)]
        if not ret_cols:
            ret_cols = [c for c in data.columns if c != "cohort_period"]
        heatmap_data = data[ret_cols].astype(float)

        # Plot heatmap
        im = ax.imshow(heatmap_data.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)

        # Set ticks
        ax.set_xticks(range(len(heatmap_data.columns)))
        ax.set_xticklabels([c.replace("Period_", "P") for c in heatmap_data.columns],
                          rotation=0, ha="center", fontsize=9, color=CHARCOAL)
        ax.set_yticks(range(len(heatmap_data.index)))
        ax.set_yticklabels([str(i) for i in heatmap_data.index], fontsize=9, color=CHARCOAL)

        # Add value annotations
        for i in range(heatmap_data.shape[0]):
            for j in range(heatmap_data.shape[1]):
                val = heatmap_data.iloc[i, j]
                if val > 0:
                    color = "white" if val > 0.5 else CHARCOAL
                    ax.text(j, i, f"{val:.0%}", ha="center", va="center",
                           fontsize=8, fontweight="bold", color=color)

        # Colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
        cbar.set_label("Retention Rate", fontsize=9, color=CHARCOAL)
        cbar.ax.tick_params(labelsize=8)

        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=20)
        ax.set_xlabel("Periods Since First Purchase", fontsize=10, color=CHARCOAL, labelpad=10)
        ax.set_ylabel("Cohort (First Purchase Period)", fontsize=10, color=CHARCOAL, labelpad=10)

        # Key takeaway
        if len(heatmap_data) > 0 and len(heatmap_data.columns) > 1:
            p1_retention = heatmap_data.iloc[:, 1].mean() if 1 < len(heatmap_data.columns) else 0
            ax.text(0, 1.02, f"Key Takeaway: Average Period-1 retention is {p1_retention:.1%}. "
                   f"Focus retention efforts on cohorts dropping below {p1_retention*0.8:.0%}.",
                   transform=ax.transAxes, fontsize=9.5, color=MUTED_SLATE, va="bottom")

        target = self.output_dir / output_name
        fig.savefig(target, dpi=self.dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
        plt.close(fig)
        LOG.info("Generated Cohort Retention Heatmap -> %s", output_name)
        return target

    # =============================================================================
    # Churn Probability Distribution
    # =============================================================================
    def plot_churn_distribution(
        self,
        churn_df: pd.DataFrame,
        prob_col: str = "churn_probability",
        risk_col: str = "churn_risk_level",
        output_name: str = "churn_distribution.png",
        title: str = "Customer Churn Probability Distribution",
    ) -> Path:
        """Generate churn probability distribution visualization.

        Args:
            churn_df: DataFrame with churn probability and risk level columns
            prob_col: Column name for churn probability
            risk_col: Column name for risk level
            output_name: Output filename
            title: Chart title

        Returns:
            Path to generated chart
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: Histogram of churn probabilities
        ax1 = axes[0]
        probability_values = churn_df[prob_col].dropna()
        histogram_values = probability_values
        sampled_histogram = len(histogram_values) > MAX_POINT_VISUAL_ROWS
        if sampled_histogram:
            histogram_values = histogram_values.sample(n=MAX_POINT_VISUAL_ROWS, random_state=42)
        ax1.hist(histogram_values, bins=30, color=SLATE_BLUE, alpha=0.7, edgecolor="white", linewidth=0.5)
        exact_mean = probability_values.mean()
        ax1.axvline(exact_mean, color=CORAL_ACCENT, linestyle="--", linewidth=2,
                   label=f"Mean: {exact_mean:.2f}")
        ax1.set_xlabel("Churn Probability", fontsize=10, color=CHARCOAL)
        ax1.set_ylabel("Number of Customers", fontsize=10, color=CHARCOAL)
        sample_note = f" (deterministic sample, n={len(histogram_values):,})" if sampled_histogram else ""
        ax1.set_title(f"Churn Probability Distribution{sample_note}", fontsize=11, fontweight="bold", color=CHARCOAL)
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.3, color=GRID_COLOR)

        # Right: Risk level breakdown
        ax2 = axes[1]
        risk_counts = churn_df[risk_col].value_counts()
        risk_order = ["Low", "Medium", "High"]
        risk_colors = {"Low": MINT_ACCENT, "Medium": AMBER_ACCENT, "High": CORAL_ACCENT}

        for i, risk in enumerate(risk_order):
            if risk in risk_counts.index:
                count = risk_counts[risk]
                ax2.barh(risk, count, color=risk_colors[risk], height=0.6, edgecolor="none")
                ax2.text(count + max(risk_counts) * 0.02, i, f" {count:,} ({count/len(churn_df)*100:.1f}%)",
                        va="center", ha="left", fontsize=9, fontweight="bold", color=CHARCOAL)

        ax2.set_xlabel("Customer Count", fontsize=10, color=CHARCOAL)
        ax2.set_title("Churn Risk Segmentation", fontsize=11, fontweight="bold", color=CHARCOAL)
        ax2.grid(axis="x", alpha=0.3, color=GRID_COLOR)
        ax2.set_xlim(0, max(risk_counts) * 1.3)

        # Overall title
        fig.suptitle(title, fontsize=13, fontweight="bold", color=CHARCOAL, y=1.02)

        # Key takeaway
        high_risk_pct = (churn_df[risk_col] == "High").mean() * 100
        fig.text(0.5, -0.02,
                f"Key Takeaway: {high_risk_pct:.1f}% of customers ({int((churn_df[risk_col] == 'High').sum()):,} customers) "
                f"are at high churn risk. Prioritize retention campaigns for this segment.",
                ha="center", fontsize=9.5, color=MUTED_SLATE)

        plt.tight_layout()
        target = self.output_dir / output_name
        fig.savefig(target, dpi=self.dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
        plt.close(fig)
        LOG.info("Generated Churn Distribution chart -> %s", output_name)
        return target
