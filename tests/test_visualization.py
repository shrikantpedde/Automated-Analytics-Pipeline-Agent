from __future__ import annotations
import pandas as pd
from pathlib import Path
import sys
sys.path.append('.')
from src.visualization import save_diagnostic_charts

def test_save_diagnostic_charts(tmp_path: Path):
    # Create sample data with at least 2 numeric columns for correlation heatmap
    data = {
        "gmv": [100.0, 200.0, 150.0],
        "freight_value": [10.0, 20.0, 15.0],
        "item_count": [1, 2, 1],
        "delivery_days": [2, 4, 3],
        "category": ["A", "B", "A"]
    }
    df = pd.DataFrame(data)

    analysis = {
        "feature_importance": [
            {"feature": "gmv", "mean_roc_auc_drop": 0.05},
            {"feature": "freight_value", "mean_roc_auc_drop": 0.03}
        ]
    }

    paths = save_diagnostic_charts(df, analysis, tmp_path)

    # Check if files were created
    assert len(paths) == 2
    assert (tmp_path / "correlation_heatmap.png").exists()
    assert (tmp_path / "delivery_feature_importance.png").exists()
