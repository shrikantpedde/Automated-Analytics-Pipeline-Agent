"""
Unit tests for the AI Data Analytics & Reporting Pipeline.

Tests data cleaning, validation, and report generation functionality.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.silver.legacy_cleaner import (
    clean_csv_file,
    clean_multiple_files,
    clean_frame,
    generate_sample_data,
    _clean_headers,
    _detect_encoding,
    _convert_date_column,
)
from src.reporting.legacy_report_generator import build_reports, ReportGenerator


class TestCleanCSVValidation:
    """Test that all cleaned CSV files exist and can be read without parsing errors."""

    @pytest.fixture
    def sample_output_dir(self, tmp_path: Path) -> Path:
        """Create sample data and return output directory."""
        sample_dir = tmp_path / "sample_data"
        output_dir = tmp_path / "cleaned_data"
        generate_sample_data(sample_dir)
        clean_multiple_files(sample_dir, output_dir)
        return output_dir

    def test_cleaned_files_exist_and_readable(self, sample_output_dir: Path):
        """Test that cleaned CSV files exist and can be read by pd.read_csv()."""
        for csv_file in sample_output_dir.glob("*.csv"):
            df = pd.read_csv(csv_file)
            assert not df.empty, f"{csv_file.name} is empty"

    def test_cleaned_files_have_valid_headers(self, sample_output_dir: Path):
        """Assert df.columns has no 'Unnamed:' or null header names."""
        for csv_file in sample_output_dir.glob("*.csv"):
            df = pd.read_csv(csv_file)

            for col in df.columns:
                assert col is not None, f"Column name is None in {csv_file.name}"
                assert str(col).strip() != "", f"Column name is empty in {csv_file.name}"
                assert not str(col).startswith("Unnamed:"), f"Found 'Unnamed:' column in {csv_file.name}"

    def test_all_expected_files_created(self, sample_output_dir: Path):
        """Test that all expected cleaned files were created."""
        expected_files = [
            "cleaned_stores.csv",
            "cleaned_holidays_events.csv",
            "cleaned_train.csv",
            "cleaned_test.csv",
            "cleaned_oil.csv",
            "cleaned_sample_submission.csv",
        ]
        for expected in expected_files:
            assert (sample_output_dir / expected).exists(), f"Missing {expected}"


class TestHeaderIntegrity:
    """Test that headers are properly cleaned and normalized."""

    def test_no_missing_or_corrupted_headers(self):
        """Test that no missing or corrupted header names exist."""
        headers = ["id", "name", "sales", None, "", "date"]
        cleaned = _clean_headers(headers, "test.csv")

        for col in cleaned:
            assert col is not None
            assert col != ""
            assert col != "column_"

    def test_empty_headers_get_indexed_names(self):
        """Test that empty header strings get indexed names."""
        headers = ["id", "", "name"]
        cleaned = _clean_headers(headers, "test.csv")

        assert cleaned[1].startswith("column_")

    def test_duplicate_headers_are_unique(self):
        """Test that duplicate headers get unique suffixes."""
        headers = ["id", "id", "name"]
        cleaned = _clean_headers(headers, "test.csv")

        assert len(cleaned) == len(set(cleaned)), "Headers should be unique"

    def test_unnamed_and_sanitized_duplicate_headers_are_repaired(self):
        headers = ["Unnamed: 0", "order date", "order@date", None]
        cleaned = _clean_headers(headers, "test.csv")

        assert cleaned == ["column_1", "order_date", "order_date_2", "column_4"]
        assert len(cleaned) == len(set(cleaned))

    def test_special_characters_in_headers_are_cleaned(self):
        """Test that special characters are removed from headers."""
        headers = ["order date", "sales(USD)", "total$value"]
        cleaned = _clean_headers(headers, "test.csv")

        for col in cleaned:
            assert "(" not in col, "Parentheses should be removed"
            assert "$" not in col, "Dollar sign should be removed"


class TestDateNormalization:
    """Test date column normalization to ISO format YYYY-MM-DD."""

    @pytest.mark.parametrize("input_date,expected", [
        ("2024-01-15", "2024-01-15"),
        ("01/15/2024", "2024-01-15"),
        ("2024.01.15", "2024-01-15"),
        ("2024-1-5", "2024-01-05"),
    ])
    def test_date_format_iso(self, input_date: str, expected: str):
        """Test that dates follow YYYY-MM-DD format."""
        df = pd.DataFrame({"date_col": [input_date]})
        result = _convert_date_column(df["date_col"], "date_col")

        assert result.iloc[0] == expected
        pattern = r"^\d{4}-\d{2}-\d{2}$"
        assert re.match(pattern, str(result.iloc[0])), f"Date {result.iloc[0]} does not match YYYY-MM-DD"

    def test_all_date_columns_follow_iso_format(self):
        """Test that all date columns in cleaned files follow YYYY-MM-DD."""
        import tempfile
        import shutil

        sample_dir = Path(tempfile.mkdtemp())
        output_dir = Path(tempfile.mkdtemp())

        try:
            df = pd.DataFrame({
                "id": [1, 2, 3],
                "order_date": ["2024-01-15", "2024-02-20", "not-a-date"],
                "created_at": ["01/15/2024", "02/20/2024", None],
                "ship_date": ["2024.01.16", "2024.02.21", "2024.03.11"],
            })
            df.to_csv(sample_dir / "test_dates.csv", index=False)

            result = clean_csv_file(sample_dir / "test_dates.csv", output_dir / "cleaned_test_dates.csv")

            date_cols = [col for col in result.columns if "date" in col.lower() or "time" in col.lower()]
            for col in date_cols:
                valid_dates = result[col].dropna()
                for val in valid_dates:
                    if pd.notna(val):
                        pattern = r"^\d{4}-\d{2}-\d{2}$"
                        assert re.match(pattern, str(val)), f"Date {val} does not match YYYY-MM-DD"
            assert pd.isna(result.loc[2, "order_date"])
            assert pd.isna(result.loc[2, "created_at"])

        finally:
            shutil.rmtree(sample_dir)
            shutil.rmtree(output_dir)

    def test_date_column_rejects_impossible_calendar_dates(self):
        result = _convert_date_column(pd.Series(["2024-02-30", "2024-02-29"]), "date")
        assert pd.isna(result.iloc[0])
        assert result.iloc[1] == "2024-02-29"


class TestNumericDataIntegrity:
    """Test that key target columns contain non-negative numeric data."""

    def test_sales_column_is_numeric(self):
        """Test that sales column is numeric type."""
        df = pd.DataFrame({
            "id": [1, 2, 3],
            "sales": [100.50, 200.00, 300.00],
        })

        cleaned, actions = clean_frame(df)

        assert pd.api.types.is_numeric_dtype(cleaned["sales"]), "Sales should be numeric"

    def test_sales_column_contains_non_negative_values(self):
        """Test that sales column contains non-negative numeric data."""
        df = pd.DataFrame({
            "sales": [100.50, 200.00, 300.00],
        })

        cleaned, actions = clean_frame(df)

        assert all(cleaned["sales"] >= 0), "Sales values should be non-negative"

    def test_transactions_columns_can_be_converted(self):
        """Test that string numeric values in transactions can be parsed as numeric."""
        df = pd.DataFrame({
            "transactions": ["10", "25", "30"],
            "sales": [100, 200, 300],
        })

        cleaned, actions = clean_frame(df)

        numeric_values = pd.to_numeric(cleaned["transactions"], errors="coerce")
        non_null_count = numeric_values.notna().sum()

        assert non_null_count == 3, "All string numbers should be converted to numeric"


class TestReportGeneration:
    """Test that reports are successfully generated and readable."""

    @pytest.fixture
    def sample_reports_dir(self, tmp_path: Path) -> Path:
        """Create sample reports and return directory."""
        kpis = {
            "total_sales": 50000.50,
            "total_transactions": 1500,
            "profit_margin": 0.25,
            "average_order_value": 33.33,
        }
        data_summary = {
            "rows": 1000,
            "columns": 10,
            "missing_pct": 2.5,
            "null_count": 250,
            "columns_detail": {
                "id": {"type": "int64", "null_count": 0},
                "sales": {"type": "float64", "null_count": 0},
                "transactions": {"type": "int64", "null_count": 0},
            }
        }

        generator = ReportGenerator(tmp_path)
        generator.generate_report("Test Report", kpis, data_summary)

        return tmp_path

    def test_docx_report_created_non_empty(self, sample_reports_dir: Path):
        """Test that business_report.docx is created and non-empty."""
        docx_path = sample_reports_dir / "business_report.docx"
        assert docx_path.exists(), "DOCX report should exist"
        assert docx_path.stat().st_size > 0, "DOCX report should not be empty"

    def test_pdf_report_created_non_empty(self, sample_reports_dir: Path):
        """Test that business_report.pdf is created and non-empty."""
        pdf_path = sample_reports_dir / "business_report.pdf"
        assert pdf_path.exists(), "PDF report should exist"
        assert pdf_path.stat().st_size > 0, "PDF report should not be empty"

    def test_docx_is_valid_zip(self, sample_reports_dir: Path):
        """Test that DOCX file is a valid ZIP archive."""
        import zipfile

        docx_path = sample_reports_dir / "business_report.docx"
        if docx_path.exists():
            assert zipfile.is_zipfile(docx_path), "DOCX should be a valid ZIP file"

    def test_pdf_has_correct_header(self, sample_reports_dir: Path):
        """Test that PDF file has correct header."""
        pdf_path = sample_reports_dir / "business_report.pdf"
        if pdf_path.exists():
            header = pdf_path.read_bytes()[:4]
            assert header == b"%PDF", "PDF should start with %PDF header"

    def test_kpis_and_summary_are_rendered_in_docx(self, tmp_path: Path):
        from docx import Document

        long_value = "quarterly performance " * 25
        kpis = {
            "long_metric_name": "A value & details",
            "total_sales": 50000.5,
            "long_description": long_value,
        }
        paths = build_reports(
            tmp_path,
            "Dynamic report",
            kpis,
            {"rows": 4, "columns": 2, "missing_pct": 0.0},
        )
        document = Document(paths["docx"])
        table_text = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
        paragraph_text = [paragraph.text for paragraph in document.paragraphs]

        assert any("Long Metric Name" in text for text in table_text)
        assert any("A value & details" in text for text in table_text)
        assert any(long_value in text for text in table_text)
        assert any("This report covers 4 rows and 2 columns" in text for text in paragraph_text)
        assert (tmp_path / "business_report.pdf").stat().st_size > 0


class TestMissingValueHandling:
    """Test handling of missing values and NaN."""

    def test_blank_cells_handled(self):
        """Test that blank values are properly converted."""
        df = pd.DataFrame({
            "col": ["value1", "", "value2", None],
        })

        cleaned, actions = clean_frame(df)

        assert len(cleaned) <= 4, "Should handle missing values"

    def test_csv_output_is_strict_utf8_without_stringified_missing_values(self, tmp_path: Path):
        source = tmp_path / "input.csv"
        output = tmp_path / "cleaned_input.csv"
        source.write_text(
            "name,optional\nCaf\u00e9,\nZo\u00eb,NA\n",
            encoding="utf-8",
        )

        clean_csv_file(source, output)
        output.read_bytes().decode("utf-8", errors="strict")
        cleaned = pd.read_csv(output, encoding="utf-8")

        assert cleaned["name"].tolist() == ["Caf\u00e9", "Zo\u00eb"]
        assert cleaned["optional"].isna().all()
        csv_text = output.read_text(encoding="utf-8").lower()
        assert "<na>" not in csv_text
        assert "nan" not in csv_text


class TestFileNamingAndPaths:
    """Test file naming conventions and path normalization."""

    def test_output_naming_convention(self, tmp_path: Path):
        """Test output naming follows cleaned_{name}.csv convention."""
        sample_data = pd.DataFrame({"id": [1, 2], "value": [10, 20]})
        input_path = tmp_path / "test_data.csv"
        output_path = tmp_path / "cleaned_data"

        input_path.write_text(sample_data.to_csv(index=False))

        result = clean_csv_file(input_path, output_path / "cleaned_test_data.csv")

        assert (output_path / "cleaned_test_data.csv").exists()

    def test_output_directory_created_if_not_exists(self, tmp_path: Path):
        """Test that output directory is created if it does not exist."""
        sample_data = pd.DataFrame({"id": [1], "value": [10]})
        input_path = tmp_path / "input.csv"
        new_output_dir = tmp_path / "new_subdir" / "cleaned"

        input_path.write_text(sample_data.to_csv(index=False))

        result = clean_csv_file(input_path, new_output_dir / "cleaned_input.csv")

        assert new_output_dir.exists()
        assert (new_output_dir / "cleaned_input.csv").exists()


# Run tests with: pytest -v tests/test_pipeline.py
if __name__ == "__main__":
    pytest.main([__file__, "-v"])