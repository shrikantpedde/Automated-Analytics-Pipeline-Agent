"""Visualization package for DataPilot AI."""
from .charts import generate_comprehensive_charts, get_visualization_summary, save_category_revenue_chart, save_time_series_chart, save_proportion_chart, create_kpi_card
from .auto_chart_selector import (
    infer_column_type,
    select_chart_type,
    get_chart_recommendations,
    ChartType,
    AutoChartGenerator,
    generate_auto_charts,
)

# Import save_diagnostic_charts from the sibling visualization.py module at src level
import importlib.util
from pathlib import Path

_root_viz_path = Path(__file__).resolve().parents[1] / "visualization.py"
if _root_viz_path.exists():
    spec = importlib.util.spec_from_file_location("visualization_root", _root_viz_path)
    viz_root = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viz_root)
    save_diagnostic_charts = viz_root.save_diagnostic_charts
else:
    save_diagnostic_charts = None