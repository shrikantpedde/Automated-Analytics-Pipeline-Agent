"""Visualization utilities for data marts and analytics outputs."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Enterprise color palette (aligned with C-Suite theme)
NAVY = "#1B365D"
SLATE = "#4A5568"
ACCENT_CORAL = "#E53E3E"
ACCENT_EMERALD = "#2F855A"
BLUE = "#3182CE"
GREEN = "#38A169"
ORANGE = "#DD6B20"

# Import auto chart generator for advanced visualizations
try:
    from src.visualization.auto_chart_selector import (
        AutoChartGenerator,
        generate_auto_charts,
        get_chart_recommendations,
        ChartType,
        infer_column_type,
    )
    AUTO_CHARTS_AVAILABLE = True
except ImportError:
    AUTO_CHARTS_AVAILABLE = False


def _fmt_currency_compact(v: float) -> str:
    abs_v = abs(v)
    sign = "-" if v < 0 else ""
    if abs_v >= 1e9:
        return f"{sign}${abs_v / 1e9:.1f}B"
    elif abs_v >= 1e6:
        return f"{sign}${abs_v / 1e6:.1f}M"
    elif abs_v >= 1e3:
        return f"{sign}${abs_v / 1e3:.1f}K"
    return f"{sign}${abs_v:,.0f}"


def save_category_revenue_chart(
    category_df: pd.DataFrame,
    output_dir: Path,
) -> Path | None:
    """Save ranked category revenue horizontal bar chart with formatted data labels (LAW 2)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        df = category_df.copy()
        cat_col = "Category" if "Category" in df.columns else ("category" if "category" in df.columns else df.columns[0])
        rev_col = "Total_Revenue" if "Total_Revenue" in df.columns else ("total_revenue" if "total_revenue" in df.columns else ("gmv" if "gmv" in df.columns else df.columns[1]))

        df[rev_col] = pd.to_numeric(df[rev_col], errors="coerce").fillna(0.0)
        # LAW 2: MANDATORY VALUE SORTING (Ranked Charts) - Descending order
        # For barh, ascending order puts the largest bar at the top
        df_sorted = df.sort_values(by=rev_col, ascending=True).tail(15)

        categories = [str(c).replace("_", " ").title() for c in df_sorted[cat_col]]
        revenues = df_sorted[rev_col].tolist()
        max_rev = max(revenues) if revenues else 1.0

        fig, ax = plt.subplots(figsize=(10.5, max(5.0, 0.38 * len(categories) + 1.5)))
        bars = ax.barh(categories, revenues, color=BLUE, edgecolor="none", height=0.68)

        # Headroom to prevent label clipping
        ax.set_xlim(0, max_rev * 1.25)
        ax.set_xlabel("Revenue ($)", color=NAVY, fontsize=11)
        ax.set_title("Revenue by Product Category (Ranked)", color=NAVY, fontsize=14, fontweight="bold", pad=15)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: _fmt_currency_compact(x)))

        # LAW 2: Clean titles, labeled axes, light gridlines (alpha=0.3)
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)

        # LAW 2: MANDATORY DATA LABELS with clean formatting
        for bar, val in zip(bars, revenues):
            ax.text(
                val + max_rev * 0.015,
                bar.get_y() + bar.get_height() / 2,
                _fmt_currency_compact(val),
                va="center", ha="left", fontsize=9, color=NAVY, fontweight="medium"
            )

        plt.tight_layout()

        output_path = output_dir / "category_revenue.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return output_path
    except Exception as e:
        logger.warning(f"Could not generate category revenue chart: {e}")
        return None


def save_proportion_chart(
    data: pd.DataFrame,
    labels: list[str],
    values: pd.Series,
    output_dir: Path,
    filename: str,
    title: str,
) -> Path | None:
    """Save a pie or proportion chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 8))
        colors = plt.cm.Set3(range(len(labels)))

        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            colors=colors,
            startangle=90,
        )

        ax.set_title(title)
        plt.tight_layout()

        output_path = output_dir / filename
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return output_path
    except Exception as e:
        logger.warning(f"Could not generate chart: {e}")
        return None


def save_time_series_chart(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    output_dir: Path,
    title: str,
) -> Path | None:
    """Save a time series line chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(df[date_col], df[value_col], marker="o", linewidth=2, color=NAVY)
        ax.set_xlabel("Period")
        ax.set_ylabel(value_col.replace("_", " ").title())
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()

        output_path = output_dir / f"{value_col}_trend.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return output_path
    except Exception as e:
        logger.warning(f"Could not generate time series chart: {e}")
        return None


def generate_mart_charts(
    marts: dict[str, pd.DataFrame],
    output_dir: Path,
) -> list[str]:
    """
    Generate visualization charts for data marts.

    Args:
        marts: Dict mapping mart name to DataFrame
        output_dir: Output directory for charts

    Returns:
        List of generated chart paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # Category Revenue chart
    if "dim_category_revenue" in marts:
        cat_df = marts["dim_category_revenue"]
        path = save_category_revenue_chart(cat_df, output_dir)
        if path:
            paths.append(str(path))

    # Generate auto charts for each mart if available
    if AUTO_CHARTS_AVAILABLE:
        for mart_name, mart_df in marts.items():
            if mart_name == "dim_category_revenue":
                continue  # Already handled
            try:
                auto_paths = generate_auto_charts(mart_df, output_dir / mart_name, max_charts=5)
                paths.extend(auto_paths)
            except Exception as e:
                logger.warning(f"Could not generate auto charts for {mart_name}: {e}")

    return paths


def generate_comprehensive_charts(
    df: pd.DataFrame,
    output_dir: Path,
    max_charts: int = 15,
) -> list[str]:
    """
    Generate comprehensive charts for any DataFrame using auto chart selection.

    Creates:
    - Distribution plots (Histograms/KDE) for continuous variables
    - Time-series trend lines for metrics over temporal dimensions
    - Bar/column charts for categorical metrics ranking
    - Correlation heatmaps for continuous feature relationships

    Args:
        df: DataFrame to visualize
        output_dir: Output directory for charts
        max_charts: Maximum number of charts to generate

    Returns:
        List of generated chart paths
    """
    if not AUTO_CHARTS_AVAILABLE:
        logger.warning("Auto chart generator not available")
        return []

    return generate_auto_charts(df, output_dir, max_charts)


def create_kpi_card(
    metric_name: str,
    value: float | str,
    change: float | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Create a KPI card data structure for reporting.

    Args:
        metric_name: Name of the metric
        value: Current value
        change: Optional change value (for trend indicator)
        output_dir: Optional output directory

    Returns:
        Dict with KPI card data
    """
    from datetime import datetime

    return {
        "label": metric_name,
        "value": value,
        "change": change,
        "timestamp": datetime.utcnow().isoformat(),
    }


def get_visualization_summary(df: pd.DataFrame) -> dict[str, Any]:
    """
    Get a summary of recommended visualizations for a DataFrame.

    Args:
        df: DataFrame to analyze

    Returns:
        Dict with column types and chart recommendations
    """
    if not AUTO_CHARTS_AVAILABLE:
        return {"available": False}

    col_types = {col: infer_column_type(df[col]) for col in df.columns}
    recommendations = get_chart_recommendations(df)

    return {
        "available": True,
        "column_types": col_types,
        "recommendations": recommendations,
        "numeric_columns": [c for c, t in col_types.items() if t == 'numeric'],
        "categorical_columns": [c for c, t in col_types.items() if t == 'categorical'],
        "datetime_columns": [c for c, t in col_types.items() if t == 'datetime'],
    }