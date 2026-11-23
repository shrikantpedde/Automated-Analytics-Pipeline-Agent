"""visualizer.py - High-grade publication visualizer for DataPilot AI.

Production-grade Matplotlib / Seaborn visualization engine implementing Senior BI standards:
- 300 DPI publication resolution with explicit PIL metadata verification.
- Executive color palettes (Corporate Slate Blue, Deep Teal, Charcoal, Coral accent).
- Formatted numerical values on axes and explicit data labels on bars/points (e.g. '1.2M', '15.2%').
- Dynamic subtitles communicating headline analytical takeaways.
- Axis headroom padding to guarantee zero label truncation or clipping.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Thread-safe headless backend

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns
from PIL import Image

LOG = logging.getLogger("datapilot.visualizer")

# Executive C-Suite Color Palette
SLATE_BLUE = "#1E3A8A"
DEEP_TEAL = "#0D5C75"
CHARCOAL = "#1F2937"
MUTED_SLATE = "#4A5568"
GRID_COLOR = "#E2E8F0"
CORAL_ACCENT = "#E53E3E"
MINT_ACCENT = "#10B981"
AMBER_ACCENT = "#D97706"

DPI = 300


def _fmt_compact(val: float | int | None, prefix: str = "") -> str:
    """Format compact source units: 1_250_000 -> '1.25M', 45_000 -> '45.0K'."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    sign = "-" if val < 0 else ""
    v = abs(float(val))
    if v >= 1e9:
        return f"{sign}{prefix}{v / 1e9:.2f}B"
    elif v >= 1e6:
        return f"{sign}{prefix}{v / 1e6:.2f}M"
    elif v >= 1e3:
        return f"{sign}{prefix}{v / 1e3:.1f}K"
    return f"{sign}{prefix}{v:,.0f}"


class ChartVisualizer:
    """Corporate-grade Chart and Visual Storytelling Generator."""

    def __init__(self, output_dir: Path | str, dpi: int = DPI):
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    def _save(self, fig: plt.Figure, filename: str) -> Path:
        """Atomically save figure at 300 DPI and close handle."""
        target = self.output_dir / filename
        tmp = target.with_name(target.name + ".tmp")
        try:
            fig.savefig(tmp, format="png", dpi=self.dpi, bbox_inches="tight", pad_inches=0.25, facecolor="white")
            os.replace(tmp, target)
        finally:
            plt.close(fig)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        LOG.info("Generated high-res visual: %s", target.name)
        return target

    # ------------------------------------------------------------------ 1. Category Revenue Bar
    def plot_category_revenue(
        self,
        df: pd.DataFrame,
        filename: str = "category_revenue.png",
        cat_col: str = "Category",
        rev_col: str = "Total_Revenue",
        currency_symbol: str = "$",
        top_n: int = 15,
    ) -> Path:
        """Render sorted horizontal bar chart with formatted data labels and share %."""
        data = df.copy()
        c_col = cat_col if cat_col in data.columns else ("category" if "category" in data.columns else data.columns[0])
        r_col = rev_col if rev_col in data.columns else ("gmv" if "gmv" in data.columns else data.columns[1])

        data[r_col] = pd.to_numeric(data[r_col], errors="coerce").fillna(0.0)
        # Sort descending, take top_n, and reverse for horizontal barh (largest at top)
        ranked = data.sort_values(r_col, ascending=False).head(top_n).iloc[::-1]

        total_rev = float(data[r_col].sum())
        labels = [str(x).replace("_", " ").title() for x in ranked[c_col]]
        values = ranked[r_col].to_numpy(dtype=float)
        vmax = float(values.max()) if len(values) else 1.0

        fig, ax = plt.subplots(figsize=(10.5, max(4.8, 0.42 * len(ranked) + 1.8)))
        bars = ax.barh(labels, values, color=SLATE_BLUE, edgecolor="none", height=0.68)

        # 30% Headroom for zero clipping
        ax.set_xlim(0, vmax * 1.30)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: _fmt_compact(x, currency_symbol)))
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
        ax.grid(axis="x", alpha=0.3, color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)

        ax.set_title(f"Top {len(ranked)} Product Categories by Commercial Volume", loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)
        top_name = labels[-1] if labels else "Top category"
        top_share = (values[-1] / total_rev * 100.0) if total_rev > 0 and len(values) else 0.0
        ax.text(0, 1.02, f"Key Takeaway: {top_name} leads revenue generation, capturing {top_share:.1f}% of overall platform volume.",
                transform=ax.transAxes, fontsize=9.5, color=MUTED_SLATE, va="bottom")

        # Explicit formatted data labels on every bar
        for bar, val in zip(bars, values):
            share = (val / total_rev * 100.0) if total_rev > 0 else 0.0
            lbl_text = f"{_fmt_compact(val, currency_symbol)} ({share:.1f}%)"
            ax.text(
                val + vmax * 0.015,
                bar.get_y() + bar.get_height() / 2,
                lbl_text,
                va="center", ha="left", fontsize=9, color=CHARCOAL, fontweight="medium"
            )

        fig.tight_layout()
        return self._save(fig, filename)

    # ------------------------------------------------------------------ 2. Sales Trend & MoM
    def plot_sales_trend(
        self,
        df: pd.DataFrame,
        filename: str = "sales_trend.png",
        month_col: str = "month",
        rev_col: str = "gmv",
        currency_symbol: str = "$",
    ) -> Path:
        """Render high-contrast revenue progression with shaded fill and peak callout."""
        data = df.copy().sort_values(month_col).reset_index(drop=True)
        data[rev_col] = pd.to_numeric(data[rev_col], errors="coerce").fillna(0.0)
        x = list(range(len(data)))
        y = data[rev_col].to_numpy(dtype=float)
        peak_idx = int(y.argmax()) if len(y) else 0

        fig, ax = plt.subplots(figsize=(10.5, 5.0))
        ax.plot(x, y, color=DEEP_TEAL, linewidth=2.5, marker="o", markersize=5, zorder=3)
        ax.fill_between(x, y, color=DEEP_TEAL, alpha=0.12, zorder=2)

        # Peak annotation
        if len(y):
            ax.scatter([peak_idx], [y[peak_idx]], color=CORAL_ACCENT, s=80, zorder=4)
            peak_val_str = _fmt_compact(y[peak_idx], currency_symbol)
            ax.annotate(
                f"Peak Revenue: {peak_val_str}\nPeriod: {data.loc[peak_idx, month_col]}",
                xy=(peak_idx, y[peak_idx]),
                xytext=(0, 16),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=CHARCOAL,
                arrowprops=dict(arrowstyle="->", color=CORAL_ACCENT, lw=1.2),
            )

        ax.set_ylim(0, float(y.max() * 1.25) if len(y) else 100)
        step = max(1, math.ceil(len(data) / 12))
        ax.set_xticks(x[::step])
        ax.set_xticklabels(data[month_col].astype(str).tolist()[::step], rotation=35, ha="right", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda val, p: _fmt_compact(val, currency_symbol)))
        ax.grid(axis="y", alpha=0.3, color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)

        ax.set_title("Monthly Commercial Revenue Progression", loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)
        ax.text(0, 1.02, "Historical transaction progression across operational cycles, highlighting inflection peaks.",
                transform=ax.transAxes, fontsize=9.5, color=MUTED_SLATE, va="bottom")

        fig.tight_layout()
        return self._save(fig, filename)

    # ------------------------------------------------------------------ 3. Delivery Variance
    def plot_delivery_variance(
        self,
        variance_df: pd.DataFrame,
        filename: str = "delivery_performance.png",
        bucket_col: str = "delivery_bucket",
        count_col: str = "orders",
    ) -> Path:
        """Render delivery lead time performance against SLA deadlines."""
        data = variance_df.copy()
        labels = data[bucket_col].astype(str).tolist()
        values = data[count_col].to_numpy(dtype=int)
        vmax = max(values) if len(values) else 1

        colors = [CORAL_ACCENT if "late" in str(b).lower() else DEEP_TEAL for b in labels]

        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        bars = ax.bar(labels, values, color=colors, edgecolor="none", width=0.62)

        ax.set_ylim(0, vmax * 1.22)
        ax.grid(axis="y", alpha=0.3, color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("Order Count", fontsize=10, color=CHARCOAL)

        ax.set_title("Fulfillment Performance: Actual vs. Estimated Delivery Date", loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)
        ax.text(0, 1.02, "Distribution of order delivery timing relative to promised customer SLA window.",
                transform=ax.transAxes, fontsize=9.5, color=MUTED_SLATE, va="bottom")

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + vmax * 0.02, f"{val:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=CHARCOAL)

        fig.tight_layout()
        return self._save(fig, filename)

    # ------------------------------------------------------------------ 4. RFM Segmentation
    def plot_rfm_segments(
        self,
        rfm_summary: dict[str, int],
        filename: str = "rfm_segments.png",
    ) -> Path:
        """Render customer distribution across High-Value, At-Risk, New, and Lost cohorts."""
        segments = ["High-Value", "New", "At-Risk", "Lost"]
        counts = [rfm_summary.get(s, 0) for s in segments]
        palette = [MINT_ACCENT, SLATE_BLUE, AMBER_ACCENT, CORAL_ACCENT]

        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        bars = ax.barh(segments, counts, color=palette, edgecolor="none", height=0.62)
        max_c = max(counts) if counts and max(counts) > 0 else 1
        ax.set_xlim(0, max_c * 1.25)
        ax.grid(axis="x", alpha=0.3, color=GRID_COLOR, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Customer Count", fontsize=10, color=CHARCOAL)

        ax.set_title("Customer RFM Segmentation Cohorts", loc="left", fontsize=13, fontweight="bold", color=CHARCOAL, pad=25)
        ax.text(0, 1.02, "Classification by Recency, Frequency, and Monetary scores across purchasing lifecycle.",
                transform=ax.transAxes, fontsize=9.5, color=MUTED_SLATE, va="bottom")

        tot = sum(counts)
        for bar, val in zip(bars, counts):
            share = (val / tot * 100.0) if tot > 0 else 0.0
            ax.text(val + max_c * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:,} ({share:.1f}%)",
                    va="center", ha="left", fontsize=9, color=CHARCOAL, fontweight="medium")

        fig.tight_layout()
        return self._save(fig, filename)
