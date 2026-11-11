"""Tests for custom exception hierarchy."""
from __future__ import annotations

import pytest

from agent.exceptions import (
    DataPilotException,
    SecurityException,
    SQLInjectionException,
    PathTraversalException,
    InvalidDatasetException,
    EmptyDatasetException,
    MalformedCSVException,
    UnsupportedFormatException,
    FileSizeException,
    PipelineExecutionException,
    CleaningException,
    ValidationException,
    SchemaValidationException,
    QualityGateException,
    LLMResponseException,
    LLMTimeoutException,
    LLMRateLimitException,
    MissingCredentialsException,
    ReportGenerationException,
    HTTP_STATUS_MAP,
    exception_to_http_status,
    raise_if_invalid,
)


class TestDataPilotException:
    """Test base exception functionality."""

    def test_base_exception_stores_message(self):
        exc = DataPilotException("Something went wrong")
        assert str(exc) == "Something went wrong"

    def test_base_exception_stores_details(self):
        exc = DataPilotException("Error", details={"code": 500, "component": "test"})
        assert exc.details == {"code": 500, "component": "test"}

    def test_to_dict_returns_correct_format(self):
        exc = DataPilotException("Test error", details={"key": "value"})
        result = exc.to_dict()
        assert result["error"] == "DataPilotException"
        assert result["message"] == "Test error"
        assert result["details"] == {"key": "value"}


class TestSecurityException:
    """Test security exception types."""

    def test_sql_injection_exception_format(self):
        exc = SQLInjectionException("DROP TABLE users;--")
        assert "DROP TABLE users;--" in str(exc)
        assert exc.details["identifier"] == "DROP TABLE users;--"

    def test_path_traversal_exception_format(self):
        exc = PathTraversalException("../../../etc/passwd")
        assert "../../../etc/passwd" in str(exc)
        assert exc.details["path"] == "../../../etc/passwd"


class TestInvalidDatasetException:
    """Test dataset validation exceptions."""

    def test_empty_dataset_exception_message(self):
        exc = EmptyDatasetException()
        assert "no data rows" in str(exc)
        assert exc.details["reason"] == "empty_dataset"

    def test_malformed_csv_exception_stores_path(self):
        exc = MalformedCSVException("/path/to/file.csv", "Invalid encoding")
        assert "/path/to/file.csv" in str(exc)
        assert exc.file_path == "/path/to/file.csv"

    def test_unsupported_format_exception_message(self):
        exc = UnsupportedFormatException(".xyz", [".csv", ".xlsx"])
        assert ".xyz" in str(exc)
        assert exc.extension == ".xyz"


class TestFileSizeException:
    """Test file size exception."""

    def test_file_size_exception_formats_message(self):
        exc = FileSizeException(250.5, 200.0)
        assert "250.5 MB" in str(exc)
        assert "200.0 MB" in str(exc)
        assert exc.size_mb == 250.5
        assert exc.limit_mb == 200.0


class TestPipelineExceptions:
    """Test pipeline execution exceptions."""

    def test_cleaning_exception_format(self):
        exc = CleaningException("customers", "Column 'name' has 50% nulls")
        assert "customers" in str(exc)
        assert exc.table == "customers"

    def test_quality_gate_exception_format(self):
        exc = QualityGateException(0.65, 0.95, "orders")
        assert "65.0%" in str(exc)
        assert "95.0%" in str(exc)
        assert exc.retention == 0.65
        assert exc.threshold == 0.95
        assert exc.table == "orders"


class TestLLMExceptions:
    """Test LLM-specific exceptions."""

    def test_llm_timeout_exception_message(self):
        exc = LLMTimeoutException("openai", 30)
        assert "openai" in str(exc)
        assert "timeout" in exc.details.get("error_code", "")

    def test_llm_rate_limit_exception_message(self):
        exc = LLMRateLimitException("anthropic", retry_after=60)
        assert "anthropic" in str(exc)
        assert exc.retry_after == 60


class TestMissingCredentialsException:
    """Test credentials exception."""

    def test_missing_credentials_message(self):
        exc = MissingCredentialsException("OPENAI_API_KEY")
        assert "OPENAI_API_KEY" in str(exc)
        assert exc.key_name == "OPENAI_API_KEY"


class TestReportGenerationException:
    """Test report generation exception."""

    def test_report_generation_message(self):
        exc = ReportGenerationException("pdf", "LaTeX not installed")
        assert "pdf" in str(exc)
        assert exc.report_type == "pdf"


class TestHTTPStatusMap:
    """Test HTTP status code mapping."""

    def test_sql_injection_maps_to_403(self):
        from agent.exceptions import SecurityException
        assert HTTP_STATUS_MAP.get(SecurityException) == 403

    def test_file_size_maps_to_413(self):
        assert HTTP_STATUS_MAP.get(FileSizeException) == 413

    def test_invalid_dataset_maps_to_400(self):
        assert HTTP_STATUS_MAP.get(InvalidDatasetException) == 400

    def test_validation_maps_to_422(self):
        assert HTTP_STATUS_MAP.get(ValidationException) == 422

    def test_pipeline_error_maps_to_500(self):
        assert HTTP_STATUS_MAP.get(PipelineExecutionException) == 500

    def test_unmapped_exception_returns_500(self):
        exc = ValueError("unknown")
        assert exception_to_http_status(exc) == 500


class TestRaiseIfInvalid:
    """Test raise_if_invalid helper."""

    def test_valid_condition_does_not_raise(self):
        raise_if_invalid(True, ValueError, "message")  # Should not raise

    def test_invalid_condition_raises(self):
        with pytest.raises(ValueError, match="message"):
            raise_if_invalid(False, ValueError, "message")