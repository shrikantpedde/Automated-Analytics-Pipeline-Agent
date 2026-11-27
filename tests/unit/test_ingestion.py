"""Unit tests for ingestion module."""
import pytest
import pandas as pd
from pathlib import Path


def test_ingestion_module_imports():
    from src.etl.ingestion import ingest_files
    assert callable(ingest_files)


def test_ingest_csv_files(tmp_path):
    from src.etl.ingestion import ingest_files
    # Create test CSV files
    df1 = pd.DataFrame({"id": [1, 2], "value": [10, 20]})
    df2 = pd.DataFrame({"id": [1, 2], "name": ["a", "b"]})
    df1.to_csv(tmp_path / "table1.csv", index=False)
    df2.to_csv(tmp_path / "table2.csv", index=False)

    result = ingest_files(tmp_path, {})
    assert "table1" in result
    assert "table2" in result
    assert len(result["table1"]) == 2
    assert len(result["table2"]) == 2


def test_ingest_semicolon_delimited(tmp_path):
    from src.etl.ingestion import ingest_files
    content = "id;value\n1;10\n2;20"
    (tmp_path / "euro.csv").write_text(content, encoding="utf-8")

    result = ingest_files(tmp_path, {})
    assert "euro" in result
    assert list(result["euro"].columns) == ["id", "value"]


def test_ingest_mixed_encoding(tmp_path):
    from src.etl.ingestion import ingest_files
    content = "id,value\n1,café"
    (tmp_path / "latin1.csv").write_bytes(content.encode("latin-1"))

    result = ingest_files(tmp_path, {})
    assert "latin1" in result
    assert "café" in result["latin1"]["value"].values


def test_ingest_large_file_uses_duckdb(tmp_path):
    from src.etl.ingestion import ingest_files
    import pandas as pd
    # Create 70k row file to trigger large file mode
    df = pd.DataFrame({"id": range(70000), "value": [10] * 70000})
    df.to_csv(tmp_path / "large.csv", index=False)

    # Mock config to lower threshold
    config = {"large_file_threshold_mb": 1}
    result = ingest_files(tmp_path, config)
    assert "large" in result
    assert len(result["large"]) == 70000


def test_excel_dataset_uses_content_addressed_parquet_cache(tmp_path, monkeypatch):
    from agent import ingest

    source = tmp_path / "source.xlsx"
    expected = pd.DataFrame({"event_id": [1, 2, 3], "amount": [12.5, 7.25, 9.0]})
    expected.to_excel(source, index=False)
    monkeypatch.setenv("DATAPILOT_EXCEL_CACHE_DIR", str(tmp_path / "cache"))

    first = ingest.load_dataset(source)
    pd.testing.assert_frame_equal(first.frame, expected)

    original_read_excel = ingest.pd.read_excel

    def fail_if_reparsed(*args, **kwargs):
        raise AssertionError("Excel workbook was reparsed instead of using its Parquet cache")

    monkeypatch.setattr(ingest.pd, "read_excel", fail_if_reparsed)
    second = ingest.load_dataset(source)
    pd.testing.assert_frame_equal(second.frame, first.frame)

    monkeypatch.setattr(ingest.pd, "read_excel", original_read_excel)
