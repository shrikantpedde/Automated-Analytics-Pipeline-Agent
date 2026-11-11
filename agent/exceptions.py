"""Custom exception hierarchy for DataPilot AI pipeline."""
from __future__ import annotations

from typing import Any, Optional


class DataPilotException(Exception):
    """Base exception for all DataPilot AI errors."""

    def __init__(self, message: str = "", details: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Convert exception to dict for API responses."""
        result = {"error": self.__class__.__name__, "message": str(self)}
        if self.details:
            result["details"] = self.details
        return result


class SecurityException(DataPilotException):
    """Raised when a security violation is detected."""

    def __init__(
        self,
        message: str = "Security violation detected",
        details: Optional[dict[str, Any]] = None,
    ):
        super().__init__(message, details)


class SQLInjectionException(SecurityException):
    """Raised when potential SQL injection is detected."""

    def __init__(self, identifier: str):
        super().__init__(
            f"Invalid SQL identifier: {identifier!r}. Identifiers must contain only letters, numbers, and underscores.",
            {"identifier": identifier},
        )


class PathTraversalException(SecurityException):
    """Raised when a path traversal attempt is detected."""

    def __init__(self, path: str):
        super().__init__(
            f"Path traversal detected: {path!r} is not a safe path.",
            {"path": path},
        )


class InvalidDatasetException(DataPilotException):
    """Raised when dataset validation fails."""

    def __init__(self, message: str = "Dataset validation failed", reason: str = ""):
        super().__init__(message, {"reason": reason} if reason else None)


class EmptyDatasetException(InvalidDatasetException):
    """Raised when a dataset has no data rows."""

    def __init__(self):
        super().__init__("Dataset has no data rows or columns", "empty_dataset")


class MalformedCSVException(InvalidDatasetException):
    """Raised when a CSV file cannot be parsed."""

    def __init__(self, file_path: str, reason: str = ""):
        super().__init__(
            f"Could not parse CSV file: {file_path}",
            reason,
        )
        self.file_path = file_path


class UnsupportedFormatException(InvalidDatasetException):
    """Raised when a file format is not supported."""

    def __init__(self, extension: str, supported: list[str] | None = None):
        message = f"Unsupported file format: {extension}"
        super().__init__(message, {"extension": extension, "supported": supported})
        self.extension = extension


class FileSizeException(InvalidDatasetException):
    """Raised when a file exceeds the size limit."""

    def __init__(self, size_mb: float, limit_mb: float):
        super().__init__(
            f"File size {size_mb:.1f} MB exceeds limit of {limit_mb:.1f} MB",
            {"size_mb": size_mb, "limit_mb": limit_mb},
        )
        self.size_mb = size_mb
        self.limit_mb = limit_mb


class PipelineExecutionException(DataPilotException):
    """Raised when pipeline execution fails."""

    def __init__(self, message: str = "Pipeline execution failed", phase: str = ""):
        super().__init__(message, {"phase": phase} if phase else None)


class CleaningException(PipelineExecutionException):
    """Raised when data cleaning fails."""

    def __init__(self, table: str, reason: str = ""):
        super().__init__(f"Failed to clean table: {table}", reason)
        self.table = table


class ValidationException(DataPilotException):
    """Raised when validation fails."""

    def __init__(self, message: str = "Validation failed", errors: list[str] | None = None):
        super().__init__(message, {"errors": errors} if errors else None)


class SchemaValidationException(ValidationException):
    """Raised when schema validation fails."""

    def __init__(self, errors: list[str]):
        super().__init__("Schema validation failed", errors)
        self.errors = errors


class QualityGateException(PipelineExecutionException):
    """Raised when data quality gate fails."""

    def __init__(self, retention: float, threshold: float, table: str):
        super().__init__(
            f"Retention {retention:.1%} below threshold {threshold:.1%} for table: {table}",
            {"retention": retention, "threshold": threshold, "table": table},
        )
        self.retention = retention
        self.threshold = threshold
        self.table = table


class LLMResponseException(DataPilotException):
    """Raised when LLM response is invalid or unavailable."""

    def __init__(self, message: str = "LLM response error", provider: str = "", error_code: str = ""):
        super().__init__(message, {"provider": provider, "error_code": error_code})


class LLMTimeoutException(LLMResponseException):
    """Raised when an LLM API call times out."""

    def __init__(self, provider: str, timeout_seconds: int):
        super().__init__(
            f"LLM request to {provider} timed out after {timeout_seconds}s",
            provider,
            "timeout",
        )


class LLMRateLimitException(LLMResponseException):
    """Raised when LLM API rate limit is hit."""

    def __init__(self, provider: str, retry_after: int | None = None):
        super().__init__(
            f"LLM rate limit exceeded for {provider}",
            provider,
            "rate_limit_exceeded",
        )
        self.retry_after = retry_after


class MissingCredentialsException(DataPilotException):
    """Raised when required API credentials are missing."""

    def __init__(self, key_name: str):
        super().__init__(f"Required credential not configured: {key_name}", {"key_name": key_name})
        self.key_name = key_name


class ReportGenerationException(DataPilotException):
    """Raised when report generation fails."""

    def __init__(self, report_type: str, reason: str = ""):
        super().__init__(f"Failed to generate {report_type} report", {"report_type": report_type, "reason": reason})
        self.report_type = report_type


# Exception mapping for HTTP status codes
HTTP_STATUS_MAP: dict[type[Exception], int] = {
    SecurityException: 403,
    InvalidDatasetException: 400,
    FileSizeException: 413,
    UnsupportedFormatException: 415,
    ValidationException: 422,
    QualityGateException: 422,
    PipelineExecutionException: 500,
    LLMResponseException: 502,
    MissingCredentialsException: 500,
    ReportGenerationException: 500,
}


def exception_to_http_status(exc: Exception) -> int:
    """Map an exception to an appropriate HTTP status code."""
    for exc_type, status in HTTP_STATUS_MAP.items():
        if isinstance(exc, exc_type):
            return status
    return 500


def raise_if_invalid(condition: bool, exc_class: type[DataPilotException], *args, **kwargs) -> None:
    """Helper to raise exceptions based on condition."""
    if not condition:
        raise exc_class(*args, **kwargs)