"""Automatic Chart Type Selection for Data Visualization."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

MAX_POINT_VISUAL_ROWS = 25_000


def _sample_visual_rows(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Return a deterministic bounded sample for point-level chart rendering."""
    data = df if columns is None else df[columns]
    if len(data) <= MAX_POINT_VISUAL_ROWS:
        return data
    return data.sample(n=MAX_POINT_VISUAL_ROWS, random_state=42)


class ChartType:
    """Chart type constants."""
    HISTOGRAM = "histogram"
    KDE = "kde"
    BAR = "bar"
    BAR_HORIZONTAL = "barh"
    LINE = "line"
    SCATTER = "scatter"
    HEATMAP = "heatmap"
    BOX = "box"
    VIOLIN = "violin"
    PIE = "pie"
    AREA = "area"


def infer_column_type(series: pd.Series) -> str:
    """
    Infer the semantic type of a column.

    Returns:
        One of: 'numeric', 'datetime', 'categorical', 'boolean', 'text', 'id'
    """
    if series.isna().all():
        return 'empty'

    # Check dtype
    if pd.api.types.is_numeric_dtype(series):
        # Check if it's likely an ID (high cardinality, integer)
        if pd.api.types.is_integer_dtype(series):
            unique_ratio = series.nunique() / len(series)
            if unique_ratio > 0.95:
                return 'id'
        return 'numeric'

    if pd.api.types.is_datetime64_any_dtype(series):
        return 'datetime'

    if pd.api.types.is_bool_dtype(series):
        return 'boolean'

    if series.dtype == object:
        # Check cardinality
        unique_ratio = series.nunique() / len(series.dropna())

        if unique_ratio > 0.95:
            return 'id'
        elif unique_ratio > 0.5:
            return 'text'
        else:
            return 'categorical'

    if pd.api.types.is_categorical_dtype(series):
        return 'categorical'

    return 'unknown'


def select_chart_type(
    x_col: pd.Series,
    y_col: Optional[pd.Series] = None,
    chart_hint: Optional[str] = None
) -> str:
    """
    Automatically select the best chart type based on column types.

    Args:
        x_col: X-axis column (or single column for univariate)
        y_col: Y-axis column (optional, for bivariate)
        chart_hint: Optional hint ('distribution', 'comparison', 'trend', 'relationship', 'composition')

    Returns:
        Chart type string
    """
    x_type = infer_column_type(x_col)

    # Univariate analysis
    if y_col is None:
        if x_type == 'numeric':
            return ChartType.HISTOGRAM
        elif x_type == 'categorical':
            return ChartType.BAR_HORIZONTAL
        elif x_type == 'datetime':
            return ChartType.LINE
        elif x_type == 'boolean':
            return ChartType.BAR
        else:
            return ChartType.BAR_HORIZONTAL

    # Bivariate analysis
    y_type = infer_column_type(y_col)

    # Numeric vs Numeric -> Scatter or Heatmap (if many points)
    if x_type == 'numeric' and y_type == 'numeric':
        if len(x_col) > 1000:
            return ChartType.HEATMAP  # 2D histogram/hexbin
        return ChartType.SCATTER

    # Categorical vs Numeric -> Bar/Box/Violin
    if x_type == 'categorical' and y_type == 'numeric':
        if chart_hint == 'distribution':
            return ChartType.BOX
        elif chart_hint == 'comparison':
            return ChartType.BAR
        return ChartType.BAR

    # Numeric vs Categorical -> Horizontal bar
    if x_type == 'numeric' and y_type == 'categorical':
        return ChartType.BAR_HORIZONTAL

    # Datetime vs Numeric -> Line (time series)
    if x_type == 'datetime' and y_type == 'numeric':
        return ChartType.LINE

    # Datetime vs Categorical -> Area or Line
    if x_type == 'datetime' and y_type == 'categorical':
        return ChartType.AREA

    # Categorical vs Categorical -> Heatmap (contingency)
    if x_type == 'categorical' and y_type == 'categorical':
        return ChartType.HEATMAP

    # Boolean combinations
    if x_type == 'boolean' and y_type == 'numeric':
        return ChartType.BOX
    if x_type == 'numeric' and y_type == 'boolean':
        return ChartType.BOX

    # Default fallback
    return ChartType.BAR


def get_chart_recommendations(df: pd.DataFrame, max_charts: int = 10) -> list[dict[str, Any]]:
    """
    Get recommended charts for a DataFrame.

    Args:
        df: DataFrame to analyze
        max_charts: Maximum number of recommendations

    Returns:
        List of chart recommendation dicts
    """
    recommendations = []

    # Get column types
    col_types = {col: infer_column_type(df[col]) for col in df.columns}

    numeric_cols = [c for c, t in col_types.items() if t == 'numeric']
    categorical_cols = [c for c, t in col_types.items() if t == 'categorical']
    datetime_cols = [c for c, t in col_types.items() if t == 'datetime']
    id_cols = [c for c, t in col_types.items() if t == 'id']

    # 1. Distribution charts for numeric columns
    for col in numeric_cols[:3]:
        recommendations.append({
            'type': ChartType.HISTOGRAM,
            'title': f'Distribution of {col}',
            'x': col,
            'y': None,
            'priority': 1
        })

    # 2. Bar charts for categorical columns
    for col in categorical_cols[:3]:
        recommendations.append({
            'type': ChartType.BAR_HORIZONTAL,
            'title': f'Count by {col}',
            'x': col,
            'y': None,
            'priority': 2
        })

    # 3. Time series charts
    for dt_col in datetime_cols[:2]:
        for num_col in numeric_cols[:2]:
            recommendations.append({
                'type': ChartType.LINE,
                'title': f'{num_col} over {dt_col}',
                'x': dt_col,
                'y': num_col,
                'priority': 1
            })

    # 4. Categorical vs Numeric comparisons
    for cat_col in categorical_cols[:2]:
        for num_col in numeric_cols[:2]:
            recommendations.append({
                'type': ChartType.BAR,
                'title': f'{num_col} by {cat_col}',
                'x': cat_col,
                'y': num_col,
                'priority': 2
            })

    # 5. Correlation heatmap for numeric columns
    if len(numeric_cols) >= 3:
        recommendations.append({
            'type': ChartType.HEATMAP,
            'title': 'Correlation Heatmap',
            'x': numeric_cols,
            'y': numeric_cols,
            'priority': 1
        })

    # 6. Scatter plots for numeric pairs
    for i, x_col in enumerate(numeric_cols[:2]):
        for y_col in numeric_cols[i+1:3]:
            recommendations.append({
                'type': ChartType.SCATTER,
                'title': f'{y_col} vs {x_col}',
                'x': x_col,
                'y': y_col,
                'priority': 3
            })

    # Sort by priority and limit
    recommendations.sort(key=lambda x: x['priority'])
    return recommendations[:max_charts]


class AutoChartGenerator:
    """
    Automatically generate appropriate charts for a DataFrame.

    Uses matplotlib/seaborn to create publication-quality charts
    with the enterprise color palette.
    """

    # Enterprise color palette
    NAVY = "#1B365D"
    SLATE = "#4A5568"
    ACCENT_CORAL = "#E53E3E"
    ACCENT_EMERALD = "#2F855A"
    BLUE = "#3182CE"
    GREEN = "#38A169"
    ORANGE = "#DD6B20"

    def __init__(self, output_dir: Path | str, dpi: int = 300):
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set matplotlib style
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        import seaborn as sns

        self.Figure = Figure
        self.FigureCanvasAgg = FigureCanvasAgg
        self.sns = sns

        # Configure style
        sns.set_theme(style="whitegrid")
        matplotlib.rcParams.update({
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": SLATE,
            "axes.labelcolor": NAVY,
            "axes.titlecolor": NAVY,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "text.color": NAVY,
            "grid.color": SLATE,
            "grid.alpha": 0.3,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans", "Segoe UI"],
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        })

    def _new_figure(self, figsize):
        """Create a standalone Agg figure without pyplot's shared manager state."""
        fig = self.Figure(figsize=figsize, facecolor="white")
        self.FigureCanvasAgg(fig)
        return fig, fig.subplots()

    def _save_figure(self, fig, filename: str) -> Path:
        """Save figure with consistent settings."""
        path = self.output_dir / filename
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight", facecolor="white")
        fig.clear()
        logger.info(f"Saved chart: {path}")
        return path

    def create_histogram(self, df: pd.DataFrame, col: str, bins: int = 30, kde: bool = True) -> Path:
        """Create histogram with optional KDE overlay."""
        fig, ax = self._new_figure((10, 6))

        data = _sample_visual_rows(df, [col])[col].dropna()
        ax.hist(data, bins=bins, density=True, alpha=0.7, color=self.BLUE, edgecolor='white', linewidth=0.5)

        if kde and len(data) > 1:
            from scipy import stats
            kde_func = stats.gaussian_kde(data)
            x_range = np.linspace(data.min(), data.max(), 200)
            ax.plot(x_range, kde_func(x_range), color=self.ACCENT_CORAL, linewidth=2, label='KDE')
            ax.legend()

        ax.set_xlabel(col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        ax.set_ylabel('Density', color=self.NAVY, fontsize=12)
        sample_note = f" (deterministic sample n={len(data):,})" if len(df) > MAX_POINT_VISUAL_ROWS else ""
        ax.set_title(f'Distribution of {col.replace("_", " ").title()}{sample_note}', color=self.NAVY, fontsize=14, fontweight='bold')

        for spine in ax.spines.values():
            spine.set_color(self.SLATE)

        return self._save_figure(fig, f"hist_{col}.png")

    def create_kde_plot(self, df: pd.DataFrame, col: str) -> Path:
        """Create KDE plot."""
        fig, ax = self._new_figure((10, 6))

        data = _sample_visual_rows(df, [col])[col].dropna()
        self.sns.kdeplot(data=data, ax=ax, color=self.ACCENT_CORAL, fill=True, alpha=0.3, linewidth=2)

        ax.set_xlabel(col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        ax.set_ylabel('Density', color=self.NAVY, fontsize=12)
        sample_note = f" (deterministic sample n={len(data):,})" if len(df) > MAX_POINT_VISUAL_ROWS else ""
        ax.set_title(f'Density Distribution of {col.replace("_", " ").title()}{sample_note}', color=self.NAVY, fontsize=14, fontweight='bold')

        for spine in ax.spines.values():
            spine.set_color(self.SLATE)

        return self._save_figure(fig, f"kde_{col}.png")

    def create_bar_chart(self, df: pd.DataFrame, cat_col: str, val_col: Optional[str] = None, horizontal: bool = True) -> Path:
        """Create bar chart for categorical data."""
        if val_col:
            # Aggregate numeric by category
            agg_df = df.groupby(cat_col)[val_col].mean().sort_values(ascending=True)
            title = f'Average {val_col.replace("_", " ").title()} by {cat_col.replace("_", " ").title()}'
            filename = f"bar_{val_col}_by_{cat_col}.png"
        else:
            # Count categories
            agg_df = df[cat_col].value_counts().sort_values(ascending=True)
            title = f'Count by {cat_col.replace("_", " ").title()}'
            filename = f"bar_count_{cat_col}.png"

        # Limit to top 20
        if len(agg_df) > 20:
            agg_df = agg_df.tail(20)

        fig, ax = self._new_figure((10, max(6, 0.35 * len(agg_df))))

        if horizontal:
            bars = ax.barh(range(len(agg_df)), agg_df.values, color=self.BLUE, edgecolor='white', height=0.7)
            ax.set_yticks(range(len(agg_df)))
            ax.set_yticklabels([str(idx) for idx in agg_df.index], fontsize=10)
            ax.set_xlabel(val_col.replace('_', ' ').title() if val_col else 'Count', color=self.NAVY, fontsize=12)
            ax.set_ylabel(cat_col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        else:
            bars = ax.bar(range(len(agg_df)), agg_df.values, color=self.BLUE, edgecolor='white', width=0.7)
            ax.set_xticks(range(len(agg_df)))
            ax.set_xticklabels([str(idx) for idx in agg_df.index], rotation=45, ha='right', fontsize=10)
            ax.set_xlabel(cat_col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
            ax.set_ylabel(val_col.replace('_', ' ').title() if val_col else 'Count', color=self.NAVY, fontsize=12)

        ax.set_title(title, color=self.NAVY, fontsize=14, fontweight='bold')

        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, agg_df.values)):
            if horizontal:
                ax.text(bar.get_width() + max(agg_df.values) * 0.01, bar.get_y() + bar.get_height()/2,
                       f'{val:,.1f}' if isinstance(val, float) else f'{val:,}',
                       va='center', fontsize=9, color=self.NAVY)
            else:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(agg_df.values) * 0.01,
                       f'{val:,.1f}' if isinstance(val, float) else f'{val:,}',
                       ha='center', fontsize=9, color=self.NAVY)

        for spine in ax.spines.values():
            spine.set_color(self.SLATE)

        return self._save_figure(fig, filename)

    def create_line_chart(self, df: pd.DataFrame, date_col: str, val_col: str) -> Path:
        """Create time series line chart."""
        fig, ax = self._new_figure((12, 6))

        # Sort by date
        plot_df = df[[date_col, val_col]].dropna().sort_values(date_col)

        ax.plot(plot_df[date_col], plot_df[val_col],
                color=self.NAVY, linewidth=2, marker='o', markersize=4, markerfacecolor=self.ACCENT_CORAL)

        ax.set_xlabel(date_col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        ax.set_ylabel(val_col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        ax.set_title(f'{val_col.replace("_", " ").title()} Over Time', color=self.NAVY, fontsize=14, fontweight='bold')

        ax.tick_params(axis='x', rotation=45)

        for spine in ax.spines.values():
            spine.set_color(self.SLATE)

        fig.tight_layout()
        return self._save_figure(fig, f"line_{val_col}_over_{date_col}.png")

    def create_scatter_plot(self, df: pd.DataFrame, x_col: str, y_col: str) -> Path:
        """Create scatter plot for two numeric variables."""
        fig, ax = self._new_figure((10, 8))

        data = _sample_visual_rows(df, [x_col, y_col]).dropna()

        # Use hexbin for large datasets
        if len(data) > 1000:
            hb = ax.hexbin(data[x_col], data[y_col], gridsize=30, cmap='Blues', mincnt=1)
            fig.colorbar(hb, ax=ax, label='Count')
        else:
            ax.scatter(data[x_col], data[y_col], alpha=0.6, color=self.BLUE, edgecolor='white', s=50)

        ax.set_xlabel(x_col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        ax.set_ylabel(y_col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        sample_note = f" (deterministic sample n={len(data):,})" if len(df) > MAX_POINT_VISUAL_ROWS else ""
        ax.set_title(f'{y_col.replace("_", " ").title()} vs {x_col.replace("_", " ").title()}{sample_note}',
                    color=self.NAVY, fontsize=14, fontweight='bold')

        for spine in ax.spines.values():
            spine.set_color(self.SLATE)

        return self._save_figure(fig, f"scatter_{y_col}_vs_{x_col}.png")

    def create_correlation_heatmap(self, df: pd.DataFrame, cols: Optional[list[str]] = None) -> Path:
        """Create correlation heatmap for numeric columns."""
        if cols is None:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()

        if len(cols) < 2:
            logger.warning("Need at least 2 numeric columns for correlation heatmap")
            return None

        sampled = len(df) > MAX_POINT_VISUAL_ROWS
        corr = _sample_visual_rows(df, cols).corr(method='pearson')

        fig, ax = self._new_figure((10, 8))

        # Custom diverging colormap: Navy -> White -> Coral
        import matplotlib.colors as mcolors
        cmap = mcolors.LinearSegmentedColormap.from_list(
            'enterprise_diverging',
            [self.NAVY, "#FFFFFF", self.ACCENT_CORAL],
            N=256
        )

        im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect='auto')

        # Labels
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        ax.set_xticklabels([c.replace('_', ' ').title() for c in cols], rotation=45, ha='right', fontsize=10)
        ax.set_yticklabels([c.replace('_', ' ').title() for c in cols], fontsize=10)

        # Add correlation values
        for i in range(len(cols)):
            for j in range(len(cols)):
                val = corr.iloc[i, j]
                color = 'white' if abs(val) > 0.5 else self.NAVY
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=9, color=color)

        sample_note = f"; deterministic sample n={MAX_POINT_VISUAL_ROWS:,}" if sampled else ""
        ax.set_title(f'Correlation Heatmap (Pearson{sample_note})', color=self.NAVY, fontsize=14, fontweight='bold', pad=20)

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Correlation Coefficient', color=self.NAVY)
        cbar.ax.tick_params(colors=self.SLATE)

        return self._save_figure(fig, "correlation_heatmap.png")

    def create_box_plot(self, df: pd.DataFrame, cat_col: str, val_col: str) -> Path:
        """Create box plot for numeric distribution across categories."""
        fig, ax = self._new_figure((10, 6))

        # Prepare data
        data_sample = _sample_visual_rows(df, [cat_col, val_col])
        categories = data_sample[cat_col].dropna().unique()
        categories = sorted(categories)[:15]  # Limit categories
        data = [data_sample.loc[data_sample[cat_col] == cat, val_col].dropna().values for cat in categories]
        data = [d for d in data if len(d) > 0]
        categories = [cat for cat, d in zip(categories, data) if len(d) > 0]

        bp = ax.boxplot(data, labels=[str(c) for c in categories], patch_artist=True)

        # Style boxes
        for patch in bp['boxes']:
            patch.set_facecolor(self.BLUE)
            patch.set_alpha(0.7)
        for median in bp['medians']:
            median.set_color(self.ACCENT_CORAL)
            median.set_linewidth(2)

        ax.set_xlabel(cat_col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        ax.set_ylabel(val_col.replace('_', ' ').title(), color=self.NAVY, fontsize=12)
        ax.set_title(f'Distribution of {val_col.replace("_", " ").title()} by {cat_col.replace("_", " ").title()}',
                    color=self.NAVY, fontsize=14, fontweight='bold')

        ax.tick_params(axis='x', rotation=45)

        for spine in ax.spines.values():
            spine.set_color(self.SLATE)

        return self._save_figure(fig, f"box_{val_col}_by_{cat_col}.png")

    def generate_all_charts(self, df: pd.DataFrame, max_charts: int = 15) -> list[Path]:
        """
        Generate recommended charts for a DataFrame.

        Args:
            df: DataFrame to visualize
            max_charts: Maximum number of charts to generate

        Returns:
            List of saved chart file paths
        """
        recommendations = get_chart_recommendations(df, max_charts)
        saved_paths: list[Path] = []

        def generate(rec: dict[str, Any]) -> Path | None:
            chart_type = rec['type']
            x = rec['x']
            y = rec['y']
            if chart_type == ChartType.HISTOGRAM:
                return self.create_histogram(df, x)
            if chart_type == ChartType.KDE:
                return self.create_kde_plot(df, x)
            if chart_type in (ChartType.BAR, ChartType.BAR_HORIZONTAL):
                return self.create_bar_chart(df, x, y, horizontal=(chart_type == ChartType.BAR_HORIZONTAL))
            if chart_type == ChartType.LINE:
                return self.create_line_chart(df, x, y)
            if chart_type == ChartType.SCATTER:
                return self.create_scatter_plot(df, x, y)
            if chart_type == ChartType.HEATMAP:
                return self.create_correlation_heatmap(df, x if isinstance(x, list) else None)
            if chart_type == ChartType.BOX:
                return self.create_box_plot(df, x, y)
            return None

        if recommendations:
            with ThreadPoolExecutor(max_workers=min(4, len(recommendations))) as pool:
                futures = [pool.submit(generate, rec) for rec in recommendations]
                # Resolve in recommendation order for deterministic filenames/results.
                for rec, future in zip(recommendations, futures):
                    try:
                        path = future.result()
                        if path is not None:
                            saved_paths.append(path)
                    except Exception as exc:
                        logger.warning("Failed to generate chart %s: %s", rec, exc)

        logger.info(f"Generated {len(saved_paths)} charts in {self.output_dir}")
        return saved_paths


def generate_auto_charts(df: pd.DataFrame, output_dir: Path | str, max_charts: int = 15) -> list[str]:
    """
    Convenience function to auto-generate charts for a DataFrame.

    Args:
        df: DataFrame to visualize
        output_dir: Output directory for charts
        max_charts: Maximum number of charts

    Returns:
        List of chart file paths as strings
    """
    generator = AutoChartGenerator(output_dir)
    paths = generator.generate_all_charts(df, max_charts)
    return [str(p) for p in paths]


if __name__ == "__main__":
    # Quick test
    import tempfile
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create test data
        np.random.seed(42)
        dates = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(100)]

        df = pd.DataFrame({
            'order_id': range(100),
            'order_date': dates,
            'category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home'], 100),
            'region': np.random.choice(['US', 'EU', 'APAC'], 100),
            'amount': np.random.normal(100, 30, 100).clip(10),
            'quantity': np.random.poisson(3, 100) + 1,
            'customer_segment': np.random.choice(['Premium', 'Standard', 'Basic'], 100)
        })

        print("Testing Auto Chart Generator...")

        # Test column type inference
        for col in df.columns:
            print(f"  {col}: {infer_column_type(df[col])}")

        # Test recommendations
        recs = get_chart_recommendations(df)
        print(f"\nRecommendations: {len(recs)}")
        for r in recs[:5]:
            print(f"  {r['type']}: {r['title']} (x={r['x']}, y={r['y']})")

        # Generate charts
        paths = generate_auto_charts(df, tmpdir / "charts", max_charts=8)
        print(f"\nGenerated {len(paths)} charts:")
        for p in paths:
            print(f"  {p}")

        print("Test passed!")
