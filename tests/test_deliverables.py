from __future__ import annotations
from pathlib import Path
import pandas as pd
import pytest

from agent.metadata import generate_data_dictionary
from agent.data_quality import DataQualityAuditor
from agent.performance import PerformanceLogger

def test_data_dictionary_generation(tmp_path: Path):
    df = pd.DataFrame({"id": [1, 2], "category": ["A", "B"], "value": [10.5, 20.0]})
    res = generate_data_dictionary(df, "test_table", tmp_path)
    assert Path(res["csv"]).exists()
    assert Path(res["markdown"]).exists()
    assert "test_table" in Path(res["markdown"]).read_text(encoding="utf-8")


def test_pipeline_data_dictionary_uses_active_profile_definitions(tmp_path: Path):
    from agent.multi_pipeline import write_data_dictionary

    path = tmp_path / "data_dictionary.md"
    write_data_dictionary(
        path,
        {"orders": {"rows": 2, "columns": [{"name": "sales_amount", "type": "DOUBLE"}]}},
        [],
        semantic_profiles={"orders": {
            "primary_metric": "sales_amount",
            "metric_aggregation": "sum",
            "available_measures": ["sales_amount"],
            "entity_id": "account_ref",
        }},
        quality={"orders": {
            "metric_definition": {
                "status": "proposed",
                "metric_name": "net_sales",
                "exact_expression": "sales_amount - discount_amount",
            },
            "business_rule_quarantine_rules": [{"rule": "Exclude records marked invalid", "rows": 2}],
        }},
    )

    dictionary = path.read_text(encoding="utf-8")
    assert "## Profiled metric definitions" in dictionary
    assert "`sales_amount` (primary profiled measure; aggregation: sum)." in dictionary
    assert "`account_ref`" in dictionary
    assert "`net_sales = sales_amount - discount_amount`" in dictionary
    assert "Exclude records marked invalid (2 rows)." in dictionary
    assert "Olist" not in dictionary


def test_data_quality_audit(tmp_path: Path):
    df = pd.DataFrame({"id": [1, 2, 2], "value": [10.5, None, 20.0]})
    auditor = DataQualityAuditor(tmp_path)
    report = auditor.run_checks(df, "test_table")
    assert report["total_records_ingested"] == 3
    assert (tmp_path / "data_quality_report.json").exists()
    assert (tmp_path / "data_quality_report.html").exists()

def test_performance_logger(tmp_path: Path):
    logger = PerformanceLogger(tmp_path)
    logger.start_step("test_step")
    logger.end_step("test_step", 100)
    logger.finalize()
    assert (tmp_path / "pipeline_sla_metrics.json").exists()
