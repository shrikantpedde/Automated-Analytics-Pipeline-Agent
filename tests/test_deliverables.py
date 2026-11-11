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
